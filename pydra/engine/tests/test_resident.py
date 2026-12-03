"""Resident keys, providers and the ResidentSet (RFC 0005 section 3.1)"""

import hashlib
import json
import os
import sys
import typing as ty
import cloudpickle as cp
import pytest
from pydra.compose import python
from pydra.engine.submitter import Submitter
from pydra.engine import resident
from pydra.engine.resident import (
    Device,
    Footprint,
    MeasureFailed,
    Provided,
    ProvidedBy,
    provided_fields,
    ResidentKey,
    ResidentSet,
    UnregisteredProvider,
    residency_digest,
)
from pydra.engine.job import Job
from pydra.utils.digest import digest
from pydra.utils.hash import hash_object
from pydra.utils.identity import task_record

# the test module is not importable by name in a worker process: send it by value
cp.register_pickle_by_value(sys.modules[__name__])

LOADS: list[str] = []
CLOSES: list[str] = []


class ToyModel:
    def __init__(self, spec):
        self.spec = spec
        self.pid = os.getpid()
        self.token = os.urandom(8).hex()


class ToyProvider:
    name = "toy"

    def load(self, spec, device):
        LOADS.append(spec["id"])
        return ToyModel(spec)

    def close(self, obj):
        CLOSES.append(obj.spec["id"])

    def footprint(self, spec):
        return Footprint(host=spec.get("bytes", 1))

    def measure(self, obj):
        return None

    def version(self):
        return "1"


@python.define
def Embed(x: int, model: Provided[dict, "toy"]) -> tuple[int, str, int]:
    return x, model.token, model.pid


@python.define
def Plain(x: int) -> int:
    return x + 1


@pytest.fixture(autouse=True)
def _reset():
    LOADS.clear()
    CLOSES.clear()


def test_provided_spec_keyed_object_not(tmp_path):
    spec = {"id": "m1"}
    task = Embed(x=1, model=spec)
    before = task._checksum
    tokens = set()
    for n in range(2):
        with Submitter(cache_root=tmp_path / str(n), providers=[ToyProvider()]) as sub:
            res = sub(Embed(x=1, model=spec))
        tokens.add(res.outputs.out[1])
    assert len(tokens) == 2  # two different loaded objects...
    assert Embed(x=1, model=spec)._checksum == before  # ...one identity
    other = Embed(x=1, model={"id": "m2"})
    assert other._checksum != before  # the spec is what is hashed
    assert provided_fields(task) == [("model", "toy")]


def test_residency_and_identity_share_one_digest():
    spec = {"id": "m1", "n": 3}
    key = ResidentKey("provider", "toy", digest(spec))
    assert key.spec == digest(spec)
    canonical = json.dumps(
        {"kind": "provider", "name": "toy", "spec": digest(spec)},
        sort_keys=True,
        separators=(",", ":"),
    )
    assert key.digest() == hashlib.sha256(canonical.encode()).hexdigest()
    task = Embed(x=1, model=spec)
    job = Job(task, submitter=Submitter(providers=[ToyProvider()]), name="e")
    expected = hashlib.sha256(
        json.dumps([key.digest()], separators=(",", ":")).encode()
    ).hexdigest()
    assert residency_digest(job) == expected


def test_no_residency_without_provided_fields():
    job = Job(Plain(x=1), submitter=Submitter(), name="p")
    assert residency_digest(job) is None


def test_plain_task_creates_no_resident_set(tmp_path):
    with Submitter(cache_root=tmp_path) as sub:
        sub(Plain(x=1))
        assert sub._resident_set is None


def _key(n):
    return ResidentKey("provider", "toy", f"json@1:{n}")


def test_eviction_order_lru():
    closed = []
    rs = ResidentSet(host_budget=2, device_budget=None)

    def load(n):
        return lambda: n

    kw = dict(footprint=Footprint(host=1))
    for n in "abc":
        rs.get(_key(n), load(n), close=closed.append, **kw)
        rs.release(_key(n))
        if n == "b":
            rs.get(_key("a"), load("a"), close=closed.append, **kw)  # touch a
            rs.release(_key("a"))
    assert closed == ["b"]  # a was touched after b, so b is least recent
    assert rs.keys() == [_key("a"), _key("c")]


def test_busy_resident_survives_tighter_budget():
    closed = []
    rs = ResidentSet(host_budget=1, device_budget=None)
    kw = dict(footprint=Footprint(host=1), close=closed.append)
    rs.get(_key("a"), lambda: "a", **kw)  # busy: not released
    rs.get(_key("b"), lambda: "b", **kw)
    assert closed == []  # over budget, nothing evictable
    assert set(rs.keys()) == {_key("a"), _key("b")}
    rs.release(_key("a"))
    rs.release(_key("b"))
    rs.get(_key("c"), lambda: "c", **kw)
    assert sorted(closed) == ["a", "b"]  # idle ones go once room is needed


def test_device_budget_evicts():
    closed = []
    rs = ResidentSet(host_budget=None, device_budget=10)
    for n, size in (("a", 6), ("b", 6)):
        rs.get(
            _key(n),
            lambda n=n: n,
            footprint=Footprint(device=size),
            close=closed.append,
        )
        rs.release(_key(n))
    assert closed == ["a"]


def test_debug_loads_once_across_two_calls(tmp_path):
    spec = {"id": "m1"}
    with Submitter(cache_root=tmp_path, providers=[ToyProvider()]) as sub:
        r1 = sub(Embed(x=1, model=spec))
        r2 = sub(Embed(x=2, model=spec))
        assert sub._resident_set is not None
    assert LOADS == ["m1"]
    assert r1.outputs.out[1] == r2.outputs.out[1]


def test_submitter_resident_budget_evicts_least_recent(tmp_path):
    with Submitter(
        cache_root=tmp_path,
        providers=[ToyProvider()],
        resident_budget=Footprint(host=1),
    ) as sub:
        sub(Embed(x=1, model={"id": "m1"}))
        sub(Embed(x=2, model={"id": "m2"}))
        assert sub.resident_set().host_budget == 1
        assert sub.resident_set().device_budget is None
        assert CLOSES == ["m1"]
    assert LOADS == ["m1", "m2"]


@pytest.mark.parametrize("worker", ["cf", "debug+cf"])
def test_submitter_resident_budget_refused_out_of_process(worker, tmp_path):
    workers = {"other": "cf"} if worker == "debug+cf" else None
    with pytest.raises(ValueError, match="'cf'"):
        Submitter(
            cache_root=tmp_path,
            worker=worker.split("+")[0],
            workers=workers,
            resident_budget=Footprint(host=1),
        )


def test_submitter_resident_budget_accepted_in_process(tmp_path):
    from pydra.engine.executor import InlineExecutor
    from pydra.workers.debug import DebugWorker

    for worker in ("debug", InlineExecutor(DebugWorker())):
        with Submitter(
            cache_root=tmp_path, worker=worker, resident_budget=Footprint(host=1)
        ) as sub:
            assert sub.resident_set().host_budget == 1


def test_submitter_resident_budget_is_a_footprint(tmp_path):
    with pytest.raises(TypeError, match="Footprint"):
        Submitter(cache_root=tmp_path, resident_budget=1)


@pytest.fixture
def process_budget():
    """Restore the process's resident budget and close its set after a test."""
    yield
    resident.set_process_budget(None)
    resident.close_process_set()


def test_process_budget_survives_close(process_budget):
    resident.close_process_set()
    resident.set_process_budget(Footprint(host=2, device=3))
    assert resident.process_budget() == Footprint(host=2, device=3)
    first = resident.process_set()
    assert (first.host_budget, first.device_budget) == (2, 3)
    resident.close_process_set()
    second = resident.process_set()
    assert second is not first
    assert (second.host_budget, second.device_budget) == (2, 3)
    resident.set_process_budget(None)
    resident.close_process_set()
    assert resident.process_budget() == Footprint()
    third = resident.process_set()
    assert (third.host_budget, third.device_budget) == (None, None)


def test_process_budget_applies_to_the_open_set(process_budget):
    resident.close_process_set()
    rs = resident.process_set()
    closed = []
    for n in "abc":
        rs.get(_key(n), lambda n=n: n, close=closed.append, footprint=Footprint(host=1))
    rs.release(_key("a"))
    rs.release(_key("c"))
    resident.set_process_budget(Footprint(host=2))
    assert rs.host_budget == 2
    assert closed == ["a"]  # the least recent idle entry; b is busy
    assert rs.keys() == [_key("b"), _key("c")]


def test_process_budget_is_a_footprint(process_budget):
    with pytest.raises(TypeError, match="Footprint"):
        resident.set_process_budget(10)


def test_unregistered_provider_is_wiring_error(tmp_path):
    with Submitter(cache_root=tmp_path) as sub:
        with pytest.raises(UnregisteredProvider):
            sub(Embed(x=1, model={"id": "m1"}))
    assert not list(tmp_path.rglob("_error.pklz"))  # raised before anything ran


def test_provided_on_any_worker(any_worker, tmp_path):
    with Submitter(
        cache_root=tmp_path, worker=any_worker, providers=[ToyProvider()]
    ) as sub:
        res = sub(Embed(x=5, model={"id": "m9"}))
    x, token, pid = res.outputs.out
    assert x == 5 and token
    if any_worker == "debug":
        assert pid == os.getpid()
    else:
        assert pid != os.getpid()


def test_field_provided_spelling():
    f = python.arg(provided="toy")
    assert f.provided == "toy"
    assert python.arg().provided is None


def test_provided_is_hashed_when_set():
    def make(tp):
        def embed(x: int, model: tp) -> str:
            return repr(model)

        return python.define(embed)(x=1, model={"id": "m"})._checksum

    sums = {make(dict), make(Provided[dict, "toy"]), make(Provided[dict, "other"])}
    assert len(sums) == 3


def _embed_task(provider: ty.Any):
    def embed(x: int, model: provider) -> tuple[int, str, int]:
        return x, model.token, model.pid

    return python.define(embed)


def test_unkeyed_provider_name_is_not_in_the_record():
    """A field whose ``ProvidedBy`` is ``keyed=False`` is recorded as provided, but not by
    whom: one checksum whatever the provider's name, never a plain field's, and the spec
    stays keyed"""
    unkeyed = _embed_task(ty.Annotated[dict, ProvidedBy("toy", keyed=False)])
    renamed = _embed_task(ty.Annotated[dict, ProvidedBy("other", keyed=False)])
    plain = _embed_task(dict)
    keyed = _embed_task(Provided[dict, "toy"])
    record = task_record(unkeyed(x=1, model={"id": "m"}))
    assert "provided" in record["task"]
    assert "model" in record["inputs"]
    checksum = unkeyed(x=1, model={"id": "m"})._checksum
    assert checksum == renamed(x=1, model={"id": "m"})._checksum
    assert checksum != plain(x=1, model={"id": "m"})._checksum
    assert checksum != keyed(x=1, model={"id": "m"})._checksum
    assert checksum != unkeyed(x=1, model={"id": "n"})._checksum
    assert python.arg(provided="toy", provider_keyed=False).provider_keyed is False


def _kind(model: ty.Any) -> str:
    return type(model).__name__


def test_unkeyed_provided_field_never_shares_a_plain_fields_result(tmp_path):
    """A task whose field becomes provided by an unkeyed provider receives the loaded state,
    not the result its plain version stored for the spec"""
    plain = python.define(_kind)
    provided = python.define(
        _kind,
        inputs={"model": python.arg(provided="toy", provider_keyed=False)},
    )
    spec = {"id": "m1"}
    with Submitter(cache_root=tmp_path, providers=[ToyProvider()]) as sub:
        assert sub(plain(model=spec)).outputs.out == "dict"
        assert sub(provided(model=spec)).outputs.out == "ToyModel"


def test_keyed_provided_default_unchanged():
    """A provider is keyed by default: ``task.provided``, the marker and the field hash as
    they did before ``keyed`` existed"""
    task = _embed_task(Provided[dict, "toy"])(x=1, model={"id": "m"})
    assert task_record(task)["task"]["provided"] == (
        "py@1:0a973bbcf1b923157b31d18c92c5ac27"
    )
    assert ProvidedBy("toy").keyed is True
    assert hash_object(ProvidedBy("toy")).hex() == "2348d2232843e50ac8c3ffc224de1452"
    assert hash_object(python.arg(provided="toy")).hex() == (
        "598abe41e447443d9e41ed2064900838"
    )


def test_unkeyed_provider_still_loads_and_is_resident(tmp_path):
    """An unkeyed provider loads the state as a keyed one does, once per spec, and the
    job's residency names it"""
    Embed = _embed_task(ty.Annotated[dict, ProvidedBy("toy", keyed=False)])
    task = Embed(x=1, model={"id": "m1"})
    assert provided_fields(task) == [("model", "toy")]
    job = Job(task, submitter=Submitter(providers=[ToyProvider()]), name="e")
    assert residency_digest(job) is not None
    with Submitter(cache_root=tmp_path, providers=[ToyProvider()]) as sub:
        r1 = sub(Embed(x=1, model={"id": "m1"}))
        r2 = sub(Embed(x=2, model={"id": "m1"}))
    assert LOADS == ["m1"]
    assert r1.outputs.out[1] == r2.outputs.out[1]


class ExplodingProvider(ToyProvider):
    name = "boom"

    def close(self, obj):
        CLOSES.append(obj.spec["id"])
        raise RuntimeError("close failed")


def test_close_closes_every_entry_even_if_some_raise():
    closed = []
    rs = ResidentSet()

    def closer(o):
        closed.append(o)
        if o == "a":
            raise RuntimeError("a")

    for n in "abc":
        rs.get(_key(n), lambda n=n: n, close=closer)
        rs.release(_key(n))
    with pytest.raises(ExceptionGroup):
        rs.close()
    assert sorted(closed) == ["a", "b", "c"]
    assert rs.keys() == []


def test_failing_close_on_evict_does_not_fail_get(caplog):
    rs = ResidentSet(host_budget=1)

    def bad(o):
        raise RuntimeError("nope")

    kw = dict(footprint=Footprint(host=1))
    rs.get(_key("x"), lambda: "x", close=bad, **kw)
    rs.release(_key("x"))
    assert rs.get(_key("y"), lambda: "y", close=bad, **kw) == "y"
    rs.release(_key("y"))
    assert rs.keys() == [_key("y")]


def test_close_runs_outside_the_lock():
    rs = ResidentSet(host_budget=1)
    seen = []

    def closer(o):
        seen.append(rs._lock._is_owned())

    kw = dict(footprint=Footprint(host=1), close=closer)
    rs.get(_key("x"), lambda: "x", **kw)
    rs.release(_key("x"))
    rs.get(_key("y"), lambda: "y", **kw)
    assert seen == [False]


@python.define
def Marked(x: int, model: Provided[dict, "marker"]) -> tuple[int, str]:
    return x, model.token


class MarkerProvider(ToyProvider):
    name = "marker"

    def load(self, spec, device):
        m = super().load(spec, device)
        with open(os.path.join(spec["dir"], f"load-{m.token}"), "w"):
            pass
        return m

    def close(self, obj):
        with open(os.path.join(obj.spec["dir"], f"close-{obj.token}"), "w"):
            pass


def test_cf_worker_process_reuses_state_and_closes_at_exit(tmp_path):
    marks = tmp_path / "marks"
    marks.mkdir()
    with Submitter(
        cache_root=tmp_path / "c", worker="cf", n_procs=1, providers=[MarkerProvider()]
    ) as sub:
        res = sub(Marked(model={"id": "m", "dir": str(marks)}).split(x=[1, 2, 3, 4]))
    tokens = {o[1] for o in res.outputs.out}
    assert len(tokens) == 1
    assert len(list(marks.glob("load-*"))) == 1
    assert len(list(marks.glob("close-*"))) == 1


def _variant(tp):
    def embed(x: int, model: tp) -> str:
        return repr(model)

    return python.define(embed)


def test_provided_is_hashed_for_split_and_workflow():
    from pydra.compose import workflow
    from pydra.utils.hash import hash_function

    def split_sum(tp):
        return hash_function(_variant(tp)(model={"id": "m"}).split(x=[1, 2]))

    def wf_sum(tp):
        node = _variant(tp)

        @workflow.define
        def Wf(x: int) -> str:
            return workflow.add(node(x=x, model={"id": "m"})).out

        return Wf(x=1)._checksum

    for fn in (split_sum, wf_sum):
        assert (
            len({fn(dict), fn(Provided[dict, "toy"]), fn(Provided[dict, "other"])}) == 3
        )


@python.define
def EmbedList(x: int, model: Provided[dict, "absent"]) -> int:
    return x


@pytest.mark.parametrize("worker", ["debug", "cf"])
def test_unregistered_provider_in_split_is_wiring_error(worker, tmp_path):
    with Submitter(cache_root=tmp_path, worker=worker) as sub:
        with pytest.raises(UnregisteredProvider):
            sub(EmbedList(model={"id": "m"}).split(x=[1, 2]))
    assert not list(tmp_path.rglob("_error.pklz"))


def test_unregistered_provider_in_workflow_is_wiring_error(tmp_path):
    from pydra.compose import workflow

    @workflow.define
    def Wf(x: int) -> int:
        return workflow.add(EmbedList(x=x, model={"id": "m"})).out

    with Submitter(cache_root=tmp_path) as sub:
        with pytest.raises(UnregisteredProvider):
            sub(Wf(x=1))


def test_release_never_evicts():
    rs = ResidentSet(host_budget=1)
    closed = []

    def bad(o):
        closed.append(o)
        raise RuntimeError("nope")

    kw = dict(footprint=Footprint(host=1), close=bad)
    rs.get(_key("x"), lambda: "x", **kw)
    rs.get(_key("y"), lambda: "y", **kw)  # over budget while both are busy
    rs.release(_key("x"))
    rs.release(_key("y"))
    assert closed == [] and rs.keys() == [_key("x"), _key("y")]
    rs.get(
        _key("z"), lambda: "z", **kw
    )  # the next miss evicts; a failing close is logged
    assert closed == ["x", "y"] and rs.keys() == [_key("z")]


@python.define
def ProvidedNamed(Provided: int, model: Provided[dict, "toy"]) -> int:
    return Provided


def test_an_input_named_like_the_provided_digest_is_keyed():
    from pydra.utils.identity import task_record

    one, two = ProvidedNamed(Provided=1, model={}), ProvidedNamed(Provided=2, model={})
    assert one._checksum != two._checksum
    assert "Provided" in task_record(one)["inputs"]


def test_unkeyed_provided_recorded_in_the_clear():
    """A task with an unkeyed provider records ``task.provided`` as the mapping of its
    provided fields to their keyed providers' names, an unkeyed one as ""; a task whose
    providers are all keyed records the digest as before"""
    unkeyed = _embed_task(ty.Annotated[dict, ProvidedBy("toy", keyed=False)])
    record = task_record(unkeyed(x=1, model={"id": "m"}))
    assert record["task"]["provided"] == {"model": ""}

    def mixed(x: int, model: dict, other: dict) -> int:
        return x

    both = python.define(
        mixed,
        inputs={
            "model": python.arg(provided="toy", provider_keyed=False),
            "other": python.arg(provided="toy"),
        },
    )
    record = task_record(both(x=1, model={"id": "m"}, other={"id": "o"}))
    assert record["task"]["provided"] == {"model": "", "other": "toy"}
    keyed = task_record(_embed_task(Provided[dict, "toy"])(x=1, model={"id": "m"}))
    assert keyed["task"]["provided"].startswith("py@1:")


def test_an_empty_provider_name_is_refused():
    """A provider is named: an empty name is refused when the field is declared, in each
    spelling"""
    from pydra.engine.resident import EmptyProviderName

    with pytest.raises(EmptyProviderName):
        ProvidedBy("")
    with pytest.raises(EmptyProviderName):
        ProvidedBy("", keyed=False)
    with pytest.raises(EmptyProviderName):
        Provided[dict, ""]
    with pytest.raises(EmptyProviderName):
        python.arg(provided="")
    with pytest.raises(TypeError):
        Provided[dict, 1]


@pytest.mark.parametrize("name", ["toy", "other", "x"])
def test_a_keyed_provider_never_records_the_clear_form(name):
    """Whatever its name, a task whose providers are all keyed records the digest"""
    record = task_record(_embed_task(Provided[dict, name])(x=1, model={"id": "m"}))
    assert record["task"]["provided"].startswith("py@1:")


def _sized(events, sizes):
    """A loader, close and measure that record their calls in ``events``; ``sizes`` maps a
    name to the measured `Footprint`"""

    def loader(n):
        return lambda: events.append(f"load {n}") or n

    def close(n):
        events.append(f"close {n}")

    def measure(n):
        events.append(f"measure {n}")
        return sizes.get(n)

    return loader, close, measure


def test_measured_footprint_is_charged_after_the_load():
    events = []
    loader, close, measure = _sized(
        events, {"a": Footprint(host=6), "b": Footprint(host=6)}
    )
    rs = ResidentSet(host_budget=10)
    for n in "ab":
        rs.get(_key(n), loader(n), close=close, measure=measure)
        rs.release(_key(n))
    assert events == ["load a", "measure a", "load b", "measure b", "close a"]
    assert rs.keys() == [_key("b")]


def test_measured_footprint_never_evicts_the_entry_just_loaded():
    events = []
    loader, close, measure = _sized(
        events, {"a": Footprint(host=6), "b": Footprint(host=6)}
    )
    rs = ResidentSet(host_budget=5)
    rs.get(_key("a"), loader("a"), close=close, measure=measure)
    rs.release(_key("a"))
    assert rs.keys() == [_key("a")]  # over budget alone, and still resident
    rs.get(_key("b"), loader("b"), close=close, measure=measure)
    rs.release(_key("b"))
    # the set is over budget before b loads, so a goes first
    assert events == ["load a", "measure a", "close a", "load b", "measure b"]
    assert rs.keys() == [_key("b")]


def test_declared_footprint_is_only_the_admission_estimate():
    events = []
    sizes = {n: Footprint(host=6) for n in "abc"}
    loader, close, measure = _sized(events, sizes)
    rs = ResidentSet(host_budget=10)
    rs.get(
        _key("a"),
        loader("a"),
        close=close,
        measure=measure,
        footprint=Footprint(host=1),
    )
    rs.release(_key("a"))
    # a is charged its measured 6, not the declared 1: b's load evicts it after the fact
    rs.get(
        _key("b"),
        loader("b"),
        close=close,
        measure=measure,
        footprint=Footprint(host=1),
    )
    rs.release(_key("b"))
    assert events[-3:] == ["load b", "measure b", "close a"]
    # a declared 10 evicts b before c loads
    rs.get(
        _key("c"),
        loader("c"),
        close=close,
        measure=measure,
        footprint=Footprint(host=10),
    )
    assert events[-3:] == ["close b", "load c", "measure c"]


def test_unmeasured_field_falls_back_to_the_declared_one():
    events = []
    sizes = {n: Footprint(host=1, device=None) for n in "ab"}
    loader, close, measure = _sized(events, sizes)
    rs = ResidentSet(device_budget=10)
    for n in "ab":
        rs.get(
            _key(n),
            loader(n),
            close=close,
            measure=measure,
            footprint=Footprint(device=6),
        )
        rs.release(_key(n))
    assert events == [
        "load a",
        "measure a",
        "close a",
        "load b",
        "measure b",
    ]  # b's declared device bytes make room before its load


def _raises(obj):
    raise RuntimeError("cannot read")


@pytest.mark.parametrize(
    "measure,named",
    [(_raises, "cannot read"), (lambda obj: 6, "returned 6")],
    ids=["raises", "not-a-footprint"],
)
def test_failed_measure_closes_the_state_and_raises(measure, named):
    rs = ResidentSet(host_budget=10)
    closed = []
    with pytest.raises(MeasureFailed, match=named):
        rs.get(_key("a"), lambda: "a", close=closed.append, measure=measure)
    assert closed == ["a"]
    assert rs.keys() == []


class MeasuredProvider(ToyProvider):
    name = "measured"

    def footprint(self, spec):
        return None

    def measure(self, obj):
        return Footprint(host=obj.spec["bytes"])


@python.define
def EmbedMeasured(x: int, model: Provided[dict, "measured"]) -> int:
    return x


def test_bound_charges_the_providers_measure(tmp_path):
    with Submitter(
        cache_root=tmp_path,
        providers=[MeasuredProvider()],
        resident_budget=Footprint(host=10),
    ) as sub:
        sub(EmbedMeasured(x=1, model={"id": "m1", "bytes": 6}))
        sub(EmbedMeasured(x=2, model={"id": "m2", "bytes": 6}))
        assert CLOSES == ["m1"]
    assert LOADS == ["m1", "m2"]
