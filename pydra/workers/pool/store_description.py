"""A pool's store as plain JSON (RFC 0005 section 5.2).

A description is ``{"class", "root", "args"}``: the store's class named from `STORE_CLASSES`, its
absolute root, and its other constructor arguments. An argument is JSON data or a value of one of
the `VALUE_TYPES`, written ``{"$value": <name>, "fields": {...}}``; a store with any other argument
(a hook, a callable, an identity of its own) has no description. No class is ever named by module.
"""

from __future__ import annotations

import json
import os
import typing as ty

import attrs

from pydra.engine.lease import LeaseSettings
from pydra.engine.portable.entry import PydraEntryV1
from pydra.engine.portable.identity import PydraIdentityV1, PydraIdentityV2
from pydra.engine.portable.store import PortableStore
from pydra.engine.portable.trust import Root
from pydra.engine.store import REUSE_POLICIES, PickleStore
from pydra.utils.digest import jcs
from pydra.utils.storagedir import StoreAges, StorePolicy

__all__ = [
    "STORE_CLASSES",
    "StoreDescription",
    "StoreDescriptionError",
    "StoreNotDescribable",
    "VALUE_TYPES",
    "build_store",
    "describe_store",
]

VALUE = "$value"


class StoreNotDescribable(TypeError):
    """A store of a class outside `STORE_CLASSES`, or with an argument that is not plain data."""


class StoreDescriptionError(ValueError):
    """A description `describe_store` does not give: an unknown class or value type, or a
    malformed or refused argument."""


def _portable_args(store: PortableStore) -> dict[str, ty.Any]:
    args = dict(store._args)
    del args["root"]
    return args


def _pickle_args(store: PickleStore) -> dict[str, ty.Any]:
    names = [n for n, kind in REUSE_POLICIES.items() if type(store.reuse) is kind]
    return {
        "readonly_caches": [os.path.abspath(p) for p in store.readonly_caches],
        "reuse": names[0] if names else store.reuse,
        "lease_settings": store.lease_settings,
    }


@attrs.frozen
class _Kind:
    cls: type
    root: str
    """The constructor argument naming the root."""
    path: ty.Callable[[ty.Any], str]
    args: ty.Callable[[ty.Any], dict[str, ty.Any]]


STORE_CLASSES: dict[str, _Kind] = {
    "portable": _Kind(PortableStore, "root", lambda s: s.path, _portable_args),
    "pickle": _Kind(
        PickleStore,
        "cache_root",
        lambda s: os.path.abspath(s.cache_root),
        _pickle_args,
    ),
}
"""The store classes a description names, by name."""

VALUE_TYPES: dict[str, type] = {
    "lease-settings": LeaseSettings,
    "store-policy": StorePolicy,
    "store-ages": StoreAges,
    "root": Root,
    "pydra-identity@1": PydraIdentityV1,
    "pydra-identity@2": PydraIdentityV2,
    "pydra-entry@1": PydraEntryV1,
}
"""The attrs value types an argument may hold, by name; each is made from its init fields."""

_VALUE_NAMES = {kind: name for name, kind in VALUE_TYPES.items()}


def describe_store(store: ty.Any) -> dict[str, ty.Any]:
    """The plain-JSON description of ``store``, which `build_store` makes it from again.

    Raises
    ------
    StoreNotDescribable
        The store's class is not in `STORE_CLASSES`, or an argument is not plain data.
    """
    for name, kind in STORE_CLASSES.items():
        if type(store) is kind.cls:
            break
    else:
        raise StoreNotDescribable(
            f"a {type(store).__name__} is not a store class a pool describes: "
            f"{sorted(STORE_CLASSES)}"
        )
    args = {}
    for arg, value in kind.args(store).items():
        try:
            args[arg] = _encode(value)
        except StoreNotDescribable as err:
            raise StoreNotDescribable(f"the store's {arg} is not plain data: {err}")
    return {"class": name, "root": kind.path(store), "args": args}


def build_store(description: ty.Any) -> ty.Any:
    """The store ``description`` (`describe_store`) describes.

    Raises
    ------
    StoreDescriptionError
        An unknown class or value type, or a malformed or refused argument.
    """
    if not (
        isinstance(description, dict)
        and set(description) == {"class", "root", "args"}
        and isinstance(description["root"], str)
        and isinstance(description["args"], dict)
    ):
        raise StoreDescriptionError(f"not a store description: {description!r}")
    kind = STORE_CLASSES.get(description["class"])
    if kind is None:
        raise StoreDescriptionError(
            f"{description['class']!r} is not a store class a pool describes"
        )
    args = {arg: _decode(value) for arg, value in description["args"].items()}
    try:
        return kind.cls(**{kind.root: description["root"]}, **args)
    except (TypeError, ValueError) as err:
        raise StoreDescriptionError(f"the store description is refused: {err}") from err


def _encode(value: ty.Any) -> ty.Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_encode(v) for v in value)
    if isinstance(value, dict) and VALUE not in value:
        if not all(isinstance(k, str) for k in value):
            raise StoreNotDescribable("a mapping with keys that are not strings")
        return {k: _encode(v) for k, v in value.items()}
    name = _VALUE_NAMES.get(type(value))
    if name is None:
        raise StoreNotDescribable(f"a {type(value).__name__}")
    return {
        VALUE: name,
        "fields": {
            f.alias: _encode(getattr(value, f.name))
            for f in attrs.fields(type(value))
            if f.init
        },
    }


def _decode(value: ty.Any) -> ty.Any:
    if isinstance(value, list):
        return [_decode(v) for v in value]
    if not isinstance(value, dict):
        return value
    if VALUE not in value:
        return {k: _decode(v) for k, v in value.items()}
    kind = VALUE_TYPES.get(value[VALUE])
    if kind is None or set(value) != {VALUE, "fields"}:
        raise StoreDescriptionError(f"not a value a store description holds: {value!r}")
    try:
        return kind(**{k: _decode(v) for k, v in value["fields"].items()})
    except (TypeError, ValueError) as err:
        raise StoreDescriptionError(f"the value {value!r} is refused: {err}") from err


@attrs.frozen
class StoreDescription:
    """The payload codec of a pool's store: its description (`describe_store`) as JCS bytes,
    written as a private payload file and read with no pickle."""

    name: ty.ClassVar[str] = "pydra-store@1"
    media_type: ty.ClassVar[str] = "application/vnd.pydra.store+json"

    def encode(self, store: ty.Any) -> tuple[bytes, str]:
        return jcs(describe_store(store)), self.media_type

    def decode(self, data: bytes, _store: ty.Any) -> ty.Any:
        try:
            description = json.loads(data)
        except ValueError as err:
            raise StoreDescriptionError(f"not JSON: {err}") from err
        return build_store(description)
