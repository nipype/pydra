"""A pool's store as a plain-JSON description: its class from a fixed allow-list, its root and its
constructor arguments (RFC 0005 section 5.2)."""

import json
import pickle
from pathlib import Path

import pytest

from pydra.engine.lease import LeaseSettings
from pydra.engine.portable.identity import PydraIdentityV1
from pydra.engine.portable.store import PortableStore
from pydra.engine.portable.trust import Root
from pydra.engine.store import ExactReuse, PickleStore
from pydra.utils.digest import jcs
from pydra.workers.pool.codec import PayloadMismatch, read_payload, write_payload
from pydra.workers.pool.store_description import (
    StoreDescription,
    StoreDescriptionError,
    StoreNotDescribable,
    build_store,
    describe_store,
)

LEASE = LeaseSettings(
    stale_after=4.0, renew_fraction=0.4, attribute_delay=0.0, timeout=10.0, max_wait=5.0
)


def _plain(value) -> bool:
    """Whether ``value`` is JSON data: it survives a JSON round trip unchanged."""
    return json.loads(json.dumps(value)) == value


def _portable(tmp_path: Path, name: str = "store", **kwargs) -> PortableStore:
    root = tmp_path / name
    root.mkdir(mode=0o700, exist_ok=True)
    return PortableStore(root, trust="private", **kwargs)


def test_a_portable_store_is_described_as_plain_data_and_rebuilt(tmp_path):
    """The description of a `PortableStore` is JSON data naming ``portable``, the store's absolute
    root and its arguments; the store built from it has the same root, trust, lease settings,
    identity, policy and roots."""
    (tmp_path / "ro").mkdir()
    store = _portable(
        tmp_path,
        pickle=True,
        identity=PydraIdentityV1(recorded_only={"pool"}),
        readonly=[Root(tmp_path / "ro", trust="private")],
        lease_settings=LEASE,
        reuse="exact",
    )
    description = describe_store(store)
    assert _plain(description)
    assert description["class"] == "portable"
    assert description["root"] == store.path
    built = build_store(json.loads(json.dumps(description)))
    assert type(built) is PortableStore
    assert built.path == store.path and built.trust == "private"
    assert built.lease_settings == store.lease_settings
    assert built.lease_settings.max_wait == 5.0
    assert built.identity == store.identity
    assert built.policy == store.policy
    assert built._args["readonly"] == (Root(str(tmp_path / "ro"), trust="private"),)
    assert describe_store(built) == description


def test_a_pickle_store_is_described_and_rebuilt(tmp_path):
    store = PickleStore(
        tmp_path / "cache", [tmp_path / "ro"], reuse="exact", lease_settings=LEASE
    )
    description = describe_store(store)
    assert _plain(description) and description["class"] == "pickle"
    built = build_store(description)
    assert type(built) is PickleStore
    assert built.cache_root == (tmp_path / "cache").absolute()
    assert built.readonly_caches == [tmp_path / "ro"]
    assert type(built.reuse) is ExactReuse
    assert built.lease_settings == LEASE and built.lease_settings.max_wait == 5.0


def test_a_store_with_code_in_its_arguments_is_not_describable(tmp_path):
    """A hook, a callable or a value of a type outside the allow-list has no plain-data form."""
    with pytest.raises(StoreNotDescribable, match="on_commit"):
        describe_store(_portable(tmp_path, on_commit=lambda *a: None))

    class Identity(PydraIdentityV1):
        pass

    with pytest.raises(StoreNotDescribable, match="identity"):
        describe_store(_portable(tmp_path, "other", identity=Identity()))
    with pytest.raises(StoreNotDescribable, match="object"):
        describe_store(object())


def test_an_unknown_or_malformed_description_is_refused(tmp_path):
    """The class is named from the allow-list, never a module path; a description that is not one
    `describe_store` gives is `StoreDescriptionError`."""
    description = describe_store(_portable(tmp_path))
    for bad in (
        {**description, "class": "os:system"},
        {**description, "class": "pydra.engine.portable.store:PortableStore"},
        {k: v for k, v in description.items() if k != "root"},
        {**description, "root": 3},
        {**description, "args": {**description["args"], "no_such_argument": 1}},
        {**description, "args": {"identity": {"$value": "os:system", "fields": {}}}},
        {**description, "args": {"trust": "everyone"}},
        {**description, "extra": 1},
        [],
    ):
        with pytest.raises(StoreDescriptionError):
            build_store(bad)


def test_the_store_payload_is_read_without_unpickling(tmp_path, monkeypatch):
    """The description travels as a private payload file, read after the ownership walk and the
    digest check, and built with no pickle."""
    store = _portable(tmp_path)
    payload = write_payload(StoreDescription(), store, tmp_path / "private")
    assert json.loads(Path(payload["path"]).read_bytes()) == describe_store(store)

    def refuse(*args, **kwargs):
        raise AssertionError("the store path unpickled")

    monkeypatch.setattr(pickle, "loads", refuse)
    monkeypatch.setattr(pickle, "load", refuse)
    built = read_payload(StoreDescription(), payload, None)
    assert type(built) is PortableStore and built.path == store.path


def test_a_tampered_store_payload_is_refused(tmp_path):
    """A description whose root or class was changed after it was written fails the digest check,
    as a job payload does; one written with an unknown class is refused when built."""
    store = _portable(tmp_path)
    payload = write_payload(StoreDescription(), store, tmp_path / "private")
    path = Path(payload["path"])
    elsewhere = jcs({**describe_store(store), "root": str(tmp_path / "elsewhere")})
    path.chmod(0o600)
    path.write_bytes(elsewhere)
    with pytest.raises(PayloadMismatch):
        read_payload(StoreDescription(), payload, None)

    class Unknown(StoreDescription):
        def encode(self, store):
            return jcs({**describe_store(store), "class": "os:system"}), self.media_type

    forged = write_payload(Unknown(), store, tmp_path / "forged")
    with pytest.raises(StoreDescriptionError, match="os:system"):
        read_payload(StoreDescription(), forged, None)
