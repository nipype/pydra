"""Gates and ``select(n)`` (RFC 0002 section 2.3(b)(c), R10b): ``Workflow.add(...,
when=, unless=)``, the precedence gate -> absence -> store -> sharing -> dispatch, and the
merge of routes keyed on the gates
"""

import typing as ty

import attrs
import pytest

from pydra.compose import python, workflow
from pydra.compose import select
from pydra.engine.absent import Absent
from pydra.engine.result import Result
from pydra.engine.runner import GraphRunner
from pydra.engine.store import PickleStore
from pydra.engine.submitter import Submitter
from pydra.engine.workflow import Workflow

# -- tasks -------------------------------------------------------------------------------------------


@python.define
def Check(x: int) -> bool:
    return x > 0


@python.define
def IsNeg(x: int) -> bool:
    return x < 0


@python.define
def MaybeCheck(x: int) -> bool:
    """Whether ``x`` is positive, or an ``Absent`` when it is zero"""
    if x == 0:
        return Absent(cause="unknown", source="MaybeCheck")
    return x > 0


@python.define
def Count(x: int) -> int:
    return x


@python.define
def Download(url: str) -> str:
    return url.upper()


@python.define
def Maybe(x: int) -> int:
    if x < 0:
        return Absent(cause="negative", source="Maybe")
    return x


@python.define
def Inc(a: int) -> int:
    return a + 1


@python.define
def Bad(x: int) -> ty.Any:
    """A payload of the wrong type, as a probe step gives when it fails"""
    return "not-an-int"


@python.define
def Dec(a: int) -> int:
    return a - 1


# -- workflows ---------------------------------------------------------------------------------------


@workflow.define
def Gated(x: int, url: str) -> str:
    c = workflow.add(Check(x=x), name="C")
    d = workflow.add(Download(url=url), name="D", when=c.out)
    return d.out


@workflow.define
def GatedUnless(x: int, url: str) -> str:
    c = workflow.add(Check(x=x), name="C")
    d = workflow.add(Download(url=url), name="D", unless=c.out)
    return d.out


@workflow.define
def Fanout(xs: list[int]) -> list[str]:
    c = workflow.add(Check().split(x=xs), name="C")
    d = workflow.add(Download(url="x"), name="D", when=c.out)
    return d.out


@workflow.define
def AbsentGate(x: int) -> str:
    c = workflow.add(MaybeCheck(x=x), name="C")
    d = workflow.add(Download(url="u"), name="D", when=c.out)
    return d.out


@workflow.define
def GatedOverAbsentData(x: int) -> int:
    c = workflow.add(Check(x=x), name="C")
    m = workflow.add(Maybe(x=x), name="M")
    d = workflow.add(Inc(a=m.out), name="D", when=c.out)
    return d.out


@workflow.define
def Route(x: int) -> ty.Any:
    pos = workflow.add(Check(x=x), name="pos")
    neg = workflow.add(IsNeg(x=x), name="neg")
    up = workflow.add(Inc(a=x), name="up", when=pos.out)
    down = workflow.add(Dec(a=x), name="down", when=neg.out)
    merged = workflow.add(
        select(2)(when_0=pos.out, value_0=up.out, when_1=neg.out, value_1=down.out),
        name="merge",
    )
    return merged.out


@workflow.define
def RouteContent(x: int) -> ty.Any:
    on = workflow.add(Check(x=1), name="on")
    branch = workflow.add(Maybe(x=x), name="branch", when=on.out)
    merged = workflow.add(
        select(1)(when_0=on.out, value_0=branch.out),
        name="merge",
    )
    return merged.out


# -- helpers -----------------------------------------------------------------------------------------


class CountingStore(PickleStore):
    """A PickleStore that records the checksum of every lookup, record read and commit"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls: list[tuple[str, str]] = []

    def lookup(self, checksum, context, *args, **kwargs):
        self.calls.append(("lookup", checksum))
        return super().lookup(checksum, context, *args, **kwargs)

    def read_succeeded(self, checksum, *args, **kwargs):
        self.calls.append(("read_succeeded", checksum))
        return super().read_succeeded(checksum, *args, **kwargs)

    def commit(self, lease, result, job=None):
        self.calls.append(("commit", job.checksum if job is not None else None))
        return super().commit(lease, result, job=job)


def run_inline(job) -> Result:
    """The outcome of a python job, computed by the test without the store"""
    task = job.task
    inputs = {
        f.name: getattr(task, f.name)
        for f in type(task).__attrs_attrs__
        if f.name != "function" and not f.name.startswith("_")
    }
    out = task.function(**inputs)
    names = [f.name for f in attrs.fields(task.Outputs) if not f.name.startswith("_")]
    values = dict(zip(names, out)) if len(names) > 1 else {names[0]: out}
    return Result(cache_dir=job.cache_dir, outputs=task.Outputs(**values), task=task)


def drive(runner, complete=run_inline):
    """Drive a runner by hand to the end, returning every round"""
    rounds = []
    for _ in range(100):
        if runner.done:
            return rounds
        rnd = runner.ready()
        rounds.append(rnd)
        for job in rnd.dispatch:
            runner.complete(job, complete(job))
        if not (rnd.dispatch or rnd.settled or rnd.unrunnable or rnd.absent_nodes):
            raise AssertionError(runner.stuck())
    raise AssertionError("the run did not finish")


def runner_for(sub, task, store=None):
    return GraphRunner(
        task,
        store if store is not None else sub.store,
        submitter=sub,
        on_error="raise_at_end",
        lookup_before_dispatch=True,
    )


def settled(rounds, name):
    return [s for r in rounds for s in r.settled if s.job.name == name]


def dispatched(rounds, name=None):
    return [j for r in rounds for j in r.dispatch if name is None or j.name == name]


@pytest.fixture
def submitter(tmp_path):
    with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
        yield sub


# -- the gate ----------------------------------------------------------------------------------------


def test_gated_off_completes_absent_not_routed(submitter):
    runner = runner_for(submitter, Gated(x=-1, url="u"))
    rounds = drive(runner)
    assert [j.name for j in dispatched(rounds)] == ["C"]
    (d,) = settled(rounds, "D")
    assert d.how == "gated"
    assert d.result.outputs.out == Absent(cause="not-routed", source="D")
    # through the submitter, both senses of the gate
    assert submitter(Gated(x=1, url="u")).outputs.out == "U"
    assert submitter(Gated(x=-1, url="u")).outputs.out.cause == "not-routed"
    assert submitter(GatedUnless(x=-1, url="u")).outputs.out == "U"
    assert submitter(GatedUnless(x=1, url="u")).outputs.out.cause == "not-routed"


def test_gate_precedes_absence(submitter):
    """Step 1 before step 2: a gated-off element whose data input is ``Absent`` is gated"""
    rounds = drive(runner_for(submitter, GatedOverAbsentData(x=-1)))
    (d,) = settled(rounds, "D")
    assert d.how == "gated"
    assert d.result.outputs.out.cause == "not-routed"


@workflow.define
def GatedOverMistypedData(x: int) -> int:
    c = workflow.add(Check(x=x), name="C")
    b = workflow.add(Bad(x=x), name="B")
    d = workflow.add(Inc(a=b.out), name="D", when=c.out)
    return d.out


def test_gated_off_data_never_coerced(submitter):
    """A gated-off element waits for its data upstreams but never resolves their values"""
    runner = runner_for(submitter, GatedOverMistypedData(x=-1))
    rnd = runner.ready()
    for job in rnd.dispatch:  # C and B
        runner.complete(job, run_inline(job))
    rnd = runner.ready()
    assert not runner.errors  # D's data is not resolved, so it cannot fail coercion
    assert [(s.job.name, s.how) for s in rnd.settled] == [("D", "gated")]
    assert rnd.settled[0].result.outputs.out.cause == "not-routed"
    result = submitter(GatedOverMistypedData(x=-1))
    assert result.outputs.out.cause == "not-routed"


@python.define
def Names(n: int) -> list[str]:
    return [f"u{i}" for i in range(n)]


@python.define
def Tagged(url: str, tag: str) -> str:
    return url.upper() + tag


@workflow.define
def GatedUpstreamSplit(xs: list[int], n: int) -> list[str]:
    c = workflow.add(Check().split(x=xs), name="C")
    names = workflow.add(Names(n=n), name="N")
    d = workflow.add(
        Tagged(tag="!").split(["_C", "url"], url=names.out), name="D", when=c.out
    )
    return d.out


@workflow.define
def GatedStaticSplit(xs: list[int]) -> list[str]:
    c = workflow.add(Check().split(x=xs), name="C")
    d = workflow.add(
        Tagged(tag="!").split(["_C", "url"], url=["u0", "u1"]), name="D", when=c.out
    )
    return d.out


def test_gated_off_split_elements_keep_their_split_values(submitter):
    """A gated-off element of a split node gets its own split value: a static one as it
    is, one split from an upstream output as the Absent it completes with"""
    out = submitter(GatedUpstreamSplit(xs=[1, -1], n=3)).outputs.out
    assert out[:3] == ["U0!", "U1!", "U2!"]
    assert [o.cause for o in out[3:]] == ["not-routed"] * 3
    rounds = drive(runner_for(submitter, GatedUpstreamSplit(xs=[1, -1], n=3)))
    gated = [s for s in settled(rounds, "D") if s.how == "gated"]
    assert len(gated) == 3
    assert all(s.job.task.url.cause == "not-routed" for s in gated)
    assert all(s.job.task.tag == "!" for s in gated)

    out = submitter(GatedStaticSplit(xs=[1, -1])).outputs.out
    assert out[:2] == ["U0!", "U1!"]
    assert [o.cause for o in out[2:]] == ["not-routed"] * 2
    rounds = drive(runner_for(submitter, GatedStaticSplit(xs=[1, -1])))
    gated = [s for s in settled(rounds, "D") if s.how == "gated"]
    assert sorted(s.job.task.url for s in gated) == ["u0", "u1"]


def test_gated_off_never_looked_up(tmp_path):
    store = CountingStore(tmp_path / "cache")
    with Submitter(worker="debug", store=store) as sub:
        runner = runner_for(sub, Gated(x=-1, url="u"), store=store)
        rounds = drive(runner)
    (d,) = settled(rounds, "D")
    twin = Download(url="u")._checksum
    touched = {checksum for _, checksum in store.calls}
    assert d.job.checksum not in touched
    assert twin not in touched
    assert not dispatched(rounds, "D")
    # its absence is never committed: a submitted run commits C and the workflow only,
    # and an ungated twin afterwards runs rather than being served the absence
    with Submitter(worker="debug", store=store) as sub:
        store.calls.clear()
        assert sub(Gated(x=-1, url="u")).outputs.out.cause == "not-routed"
        commits = [checksum for kind, checksum in store.calls if kind == "commit"]
        assert len(commits) == 2 and twin not in commits
        assert sub(Download(url="u")).outputs.out == "U"


def test_gated_off_never_served_stored_twin(tmp_path):
    store = CountingStore(tmp_path / "cache")
    with Submitter(worker="debug", store=store) as sub:
        stored = sub(Download(url="u"))  # the gated-on result is committed
        assert stored.outputs.out == "U"
        store.calls.clear()
        runner = runner_for(sub, Gated(x=-1, url="u"), store=store)
        rounds = drive(runner)
    (d,) = settled(rounds, "D")
    assert d.how == "gated"
    assert d.result.outputs.out.cause == "not-routed"
    twin = Download(url="u")._checksum
    assert twin not in {checksum for _, checksum in store.calls}


def test_gated_on_twin_runs_once(submitter):
    runner = runner_for(submitter, Fanout(xs=[1, -1, 2]))
    rounds = drive(runner)
    ds = dispatched(rounds, "D")
    assert len(ds) == 1  # three elements, one checksum among the gated-on ones
    hows = sorted(s.how for s in settled(rounds, "D"))
    assert hows == ["gated", "shared"]
    gated = [s for s in settled(rounds, "D") if s.how == "gated"]
    assert gated[0].job.state_index == 1
    assert gated[0].job.checksum != ds[0].checksum  # never in the sharing table
    out = submitter(Fanout(xs=[1, -1, 2])).outputs.out
    assert out[0] == "X" and out[2] == "X"
    assert out[1].cause == "not-routed"


@workflow.define
def InputGate(flag: bool, x: int) -> int:
    d = workflow.add(Inc(a=x), name="D", when=flag)
    return d.out


def test_workflow_input_gate(submitter):
    """A workflow input is a bool when the workflow is constructed: a constant gate"""
    assert submitter(InputGate(flag=True, x=1)).outputs.out == 2
    assert submitter(InputGate(flag=False, x=1)).outputs.out.cause == "not-routed"


def test_gate_absent_propagates(submitter):
    rounds = drive(runner_for(submitter, AbsentGate(x=0)))
    (d,) = settled(rounds, "D")
    assert d.how == "absent"
    assert d.result.outputs.out.cause == "unknown"
    assert not dispatched(rounds, "D")


# -- one ordered rule: the ``unless`` gates in order, then ``when``; the first that does
# not pass decides ---------------------------------------------------------------------------------


@python.define
def Tri(v: int) -> bool:
    """``True`` for 1, ``False`` for -1, an ``Absent`` for 0"""
    if v == 0:
        return Absent(cause="unknown", source="Tri")
    return v > 0


@workflow.define
def Ordered(a: int, b: int, w: int) -> str:
    ga = workflow.add(Tri(v=a), name="GA")
    gb = workflow.add(Tri(v=b), name="GB")
    gw = workflow.add(Tri(v=w), name="GW")
    d = workflow.add(Download(url="u"), name="D", unless=[ga.out, gb.out], when=gw.out)
    return d.out


@workflow.define
def OrderedConst(a: int, flag: bool) -> str:
    ga = workflow.add(Tri(v=a), name="GA")
    d = workflow.add(Download(url="u"), name="D", unless=[ga.out, flag])
    return d.out


@workflow.define
def OneUnless(u: int, w: int) -> str:
    gu = workflow.add(Tri(v=u), name="GU")
    gw = workflow.add(Tri(v=w), name="GW")
    d = workflow.add(Download(url="u"), name="D", unless=gu.out, when=gw.out)
    return d.out


@workflow.define
def OneUnlessListed(u: int, w: int) -> str:
    gu = workflow.add(Tri(v=u), name="GU")
    gw = workflow.add(Tri(v=w), name="GW")
    d = workflow.add(Download(url="u"), name="D", unless=[gu.out], when=gw.out)
    return d.out


def outcome(submitter, task) -> tuple[str, str | None]:
    """How ``D`` settled and its cause, or ``("ran", None)``"""
    rounds = drive(runner_for(submitter, task))
    if dispatched(rounds, "D"):
        return "ran", None
    (d,) = settled(rounds, "D")
    return d.how, d.result.outputs.out.cause


@pytest.mark.parametrize(
    "a, b, w, expected",
    [
        (0, 1, 1, ("absent", "unknown")),  # an Absent unless before a true one
        (1, 0, 1, ("gated", "not-routed")),  # a true unless before an Absent one
        (-1, 0, 1, ("absent", "unknown")),
        (-1, -1, 1, ("ran", None)),
        (-1, -1, -1, ("gated", "not-routed")),
        (-1, -1, 0, ("absent", "unknown")),
        (-1, 1, 0, ("gated", "not-routed")),  # own gate Absent, earlier unless true
        (1, 1, 0, ("gated", "not-routed")),
    ],
)
def test_list_unless_first_gate_not_passing_decides(submitter, a, b, w, expected):
    assert outcome(submitter, Ordered(a=a, b=b, w=w)) == expected


def test_list_unless_order_beats_constant_gates(submitter):
    """A constant gate is consulted in its declared place, not before the lazy ones"""
    assert outcome(submitter, OrderedConst(a=0, flag=True)) == ("absent", "unknown")
    assert outcome(submitter, OrderedConst(a=-1, flag=True)) == ("gated", "not-routed")
    assert outcome(submitter, OrderedConst(a=-1, flag=False)) == ("ran", None)


@pytest.mark.parametrize(
    "u, w, expected",
    [
        (1, 0, ("gated", "not-routed")),  # own gate Absent, the unless true
        (0, 1, ("absent", "unknown")),
        (0, -1, ("absent", "unknown")),
        (-1, 1, ("ran", None)),
        (-1, -1, ("gated", "not-routed")),
        (1, 1, ("gated", "not-routed")),
    ],
)
def test_single_unless_precedes_when(submitter, u, w, expected):
    assert outcome(submitter, OneUnless(u=u, w=w)) == expected


@pytest.mark.parametrize("u, w", [(1, 0), (0, 1), (-1, 1), (-1, -1)])
def test_one_element_unless_list_is_the_single_unless(submitter, u, w):
    """``unless=[g]`` is ``unless=g``: the same outcome and the same job identities"""

    def identities(task):
        rounds = drive(runner_for(submitter, task))
        return sorted(
            [j.checksum for j in dispatched(rounds)]
            + [
                f"{s.job.name}:{s.how}:{s.job.checksum}"
                for r in rounds
                for s in r.settled
            ]
        )

    assert identities(OneUnlessListed(u=u, w=w)) == identities(OneUnless(u=u, w=w))


def test_unless_list_element_wrong_type_is_wiring_error():
    @workflow.define
    def BadList(x: int) -> int:
        c = workflow.add(Check(x=x), name="C")
        d = workflow.add(Inc(a=x), name="D", unless=[c.out, "yes"])
        return d.out

    with pytest.raises(TypeError, match=r"gate 'unless' of node 'D'.*bool"):
        Workflow.construct(BadList(x=1))

    @workflow.define
    def NoneInList(x: int) -> int:
        c = workflow.add(Check(x=x), name="C")
        d = workflow.add(Inc(a=x), name="D", unless=[c.out, None])
        return d.out

    with pytest.raises(TypeError, match=r"gate 'unless' of node 'D'.*None"):
        Workflow.construct(NoneInList(x=1))


def test_gate_wrong_type_is_wiring_error():
    @workflow.define
    def IntGate(x: int) -> int:
        n = workflow.add(Count(x=x), name="N")
        d = workflow.add(Inc(a=x), name="D", when=n.out)
        return d.out

    with pytest.raises(TypeError, match=r"gate 'when' of node 'D'.*bool"):
        Workflow.construct(IntGate(x=1))

    @workflow.define
    def CombinedGate(xs: list[int]) -> int:
        c = workflow.add(Check().split(x=xs).combine("x"), name="C")
        d = workflow.add(Inc(a=1), name="D", unless=c.out)
        return d.out

    with pytest.raises(TypeError, match=r"gate 'unless' of node 'D'.*bool"):
        Workflow.construct(CombinedGate(xs=[1, 2]))

    @workflow.define
    def StaticGate(x: int) -> int:
        d = workflow.add(Inc(a=x), name="D", when="yes")
        return d.out

    with pytest.raises(TypeError, match=r"gate 'when' of node 'D'.*bool"):
        Workflow.construct(StaticGate(x=1))


# -- select(n) ---------------------------------------------------------------------------------------


def test_select_first_true_and_none(submitter):
    sel = select(2)
    assert select(2) is sel  # one class per arity
    assert (
        submitter(sel(when_0=False, value_0=1, when_1=True, value_1=2)).outputs.out == 2
    )
    assert (
        submitter(sel(when_0=True, value_0=1, when_1=True, value_1=2)).outputs.out == 1
    )
    none = submitter(sel(when_0=False, value_0=1, when_1=False, value_1=2)).outputs.out
    assert isinstance(none, Absent) and none.cause == "not-routed"
    # a route: gated branches merged on their gates
    assert submitter(Route(x=3)).outputs.out == 4
    assert submitter(Route(x=-3)).outputs.out == -4
    assert submitter(Route(x=0)).outputs.out.cause == "not-routed"


def test_select_absent_gate_before_true_is_the_result(submitter):
    """The first gate that is not ``False`` decides: an ``Absent`` one is the result"""
    gate = Absent(cause="unknown", source="G")
    out = submitter(
        select(2)(when_0=gate, value_0=1, when_1=True, value_1=2)
    ).outputs.out
    assert out == gate and out.source == "G"
    out = submitter(
        select(3)(
            when_0=False, value_0=1, when_1=gate, value_1=2, when_2=True, value_2=3
        )
    ).outputs.out
    assert out == gate and out.source == "G"
    # a true gate before the Absent one runs its case
    out = submitter(
        select(2)(when_0=True, value_0=1, when_1=gate, value_1=2)
    ).outputs.out
    assert out == 1


def test_select_all_false_is_not_routed(submitter):
    out = submitter(
        select(3)(
            when_0=False, value_0=1, when_1=False, value_1=2, when_2=False, value_2=3
        )
    ).outputs.out
    assert isinstance(out, Absent) and out.cause == "not-routed"


@workflow.define
def RouteAbsentGate(x: int) -> ty.Any:
    first = workflow.add(MaybeCheck(x=x), name="first")
    second = workflow.add(Check(x=1), name="second")
    a = workflow.add(Inc(a=x), name="a", when=first.out)
    b = workflow.add(Dec(a=x), name="b", when=second.out, unless=[first.out])
    merged = workflow.add(
        select(2)(when_0=first.out, value_0=a.out, when_1=second.out, value_1=b.out),
        name="merge",
    )
    return merged.out


def test_route_absent_first_gate_propagates(submitter):
    """Gate step and ``select`` follow one rule: no case runs, the gate's Absent is out"""
    rounds = drive(runner_for(submitter, RouteAbsentGate(x=0)))
    assert not dispatched(rounds, "a") and not dispatched(rounds, "b")
    assert {s.job.name: s.how for r in rounds for s in r.settled} == {
        "a": "absent",
        "b": "absent",
    }
    out = submitter(RouteAbsentGate(x=0)).outputs.out
    assert out.cause == "unknown" and out.source == "MaybeCheck"
    assert submitter(RouteAbsentGate(x=-2)).outputs.out == -3


def test_select_pickles_and_reloads():
    """The callable module pickles by reference and survives a reload"""
    import importlib

    import cloudpickle as cp

    import pydra.compose.select as module

    assert cp.loads(cp.dumps(select)) is module
    assert cp.loads(cp.dumps(select(2))) is select(2)
    reloaded = importlib.reload(module)
    assert (
        cp.loads(cp.dumps(reloaded)) is reloaded
    )  # still callable, still by reference
    fields = set(attrs.fields_dict(reloaded(2)))
    assert {"when_0", "when_1", "value_0", "value_1"} <= fields


def test_select_passes_content_absent(submitter):
    sel = select(2)
    content = Absent(cause="empty", source="branch")
    out = submitter(
        sel(when_0=True, value_0=content, when_1=True, value_1=2)
    ).outputs.out
    assert out == content
    # a routed branch that returns a content Absent reaches the reader with its cause
    assert submitter(RouteContent(x=-1)).outputs.out.cause == "negative"
    assert submitter(RouteContent(x=5)).outputs.out == 5


# -- plan() ------------------------------------------------------------------------------------------


def test_plan_counts_gated_from_predicate(tmp_path):
    store = CountingStore(tmp_path / "cache")
    with Submitter(worker="debug", store=store) as sub:
        runner = runner_for(sub, Fanout(xs=[1, -1, -2]), store=store)
        rnd = runner.ready()
        assert [j.name for j in rnd.dispatch] == ["C", "C", "C"]
        for job in rnd.dispatch:
            runner.complete(job, run_inline(job))
        store.calls.clear()
        (d,) = [n for n in runner.plan().nodes if n.path == "D"]
        assert d.elements == 3
        assert d.gated == 2  # read from the predicate's results, not from D's slots
        assert d.absent == 0
        # only the gated-on element is looked up
        assert len([c for c in store.calls if c[0] == "lookup"]) == 1
        drive(runner)


# -- an external driver passing references --------------------------------------------


@attrs.frozen
class Ref:
    """A reference to an output held by the driver"""

    key: str


@python.define
def Pred(x: int) -> bool:
    raise AssertionError("the driver runs the jobs")


@python.define
def PredAny(x: int) -> ty.Any:
    raise AssertionError("the driver runs the jobs")


@python.define
def Step(a: ty.Any, b: ty.Any) -> ty.Any:
    raise AssertionError("the driver runs the jobs")


@workflow.define
def RefGated(x: int) -> ty.Any:
    p = workflow.add(Pred(x=x), name="P")
    a = workflow.add(Step(a=x, b=0), name="A")
    d = workflow.add(Step(a=a.out, b=1), name="D", when=p.out)
    e = workflow.add(Step(a=d.out, b=2), name="E")
    return e.out


@workflow.define
def RefInPredicate(x: int) -> ty.Any:
    p = workflow.add(PredAny(x=x), name="P")
    d = workflow.add(Step(a=x, b=1), name="D", when=p.out)
    return d.out


def complete_with_refs(job) -> Result:
    """Every output an opaque reference, except a predicate's real ``bool``"""
    if job.name == "P" and isinstance(job.task, Pred):
        out = job.task.x > 0
    else:
        out = Ref(job.name)
    return Result(
        cache_dir=job.cache_dir, outputs=job.task.Outputs(out=out), task=job.task
    )


def test_external_driver_real_bool_predicate_gates(submitter):
    on = drive(runner_for(submitter, RefGated(x=1)), complete=complete_with_refs)
    assert [j.name for j in dispatched(on)] == ["A", "P", "D", "E"]
    (d,) = dispatched(on, "D")
    assert d.task.a == Ref("A")  # the reference, as the driver gave it

    off_runner = runner_for(submitter, RefGated(x=-1))
    off = drive(off_runner, complete=complete_with_refs)
    assert [j.name for j in dispatched(off)] == ["A", "P"]
    assert [s.how for s in settled(off, "D")] == ["gated"]
    (e,) = settled(off, "E")
    assert e.how == "absent"
    assert e.result.outputs.out.cause == "not-routed"


def test_reference_in_predicate_position_is_wiring_error(submitter):
    runner = runner_for(submitter, RefInPredicate(x=1))
    (p,) = runner.ready().dispatch
    runner.complete(p, complete_with_refs(p))  # a reference, not a bool
    with pytest.raises(TypeError, match=r"gate 'when' of node 'D'.*Ref.*bool"):
        runner.ready()


def test_plan_places_only_gated_on_elements(tmp_path):
    from pydra.engine.tests.test_absent import AnyWorker, Placer

    store = CountingStore(tmp_path / "cache")
    with Submitter(worker="debug", store=store) as sub:
        runner = runner_for(sub, Fanout(xs=[1, -1, -2]), store=store)
        for job in runner.ready().dispatch:
            runner.complete(job, run_inline(job))
        placer = Placer()
        (d,) = [n for n in runner.plan(AnyWorker(placer)).nodes if n.path == "D"]
        drive(runner)
    assert d.gated == 2 and d.absent == 0
    ((shown,),) = placer.shown
    assert not shown._gated and shown._propagated_absent is None


# -- routes over a split: one element per record ----------------------------------------------------


@python.define(outputs=["g0", "g1"])
def Gates(code: int):
    """The two gates of a record coded in base 3: 0 False, 1 True, 2 Absent"""
    value = {0: False, 1: True, 2: Absent(cause="unknown", source="Gates")}
    return value[code % 3], value[code // 3 % 3]


@python.define(outputs=["g0", "g1", "g2"])
def Fan(x: int):
    return x, x + 1, x + 2


@python.define
def Sum3(a: int, b: int, c: int) -> int:
    return a + b + c


@workflow.define
def SplitDiamond(xs: list[int]) -> list[int]:
    g = workflow.add(Fan().split(x=xs), name="G")
    c0 = workflow.add(Inc(a=g.g0), name="C0")
    c1 = workflow.add(Inc(a=g.g1), name="C1")
    m = workflow.add(Sum3(a=g.g2, b=c0.out, c=c1.out), name="M")
    return m.out


def test_split_diamond_one_element_per_record(submitter):
    """A diamond over one split node keeps the split: no outer product"""
    rounds = drive(runner_for(submitter, SplitDiamond(xs=[1, 2, 3])))
    assert len(dispatched(rounds, "M")) == 3
    assert submitter(SplitDiamond(xs=[1, 2, 3])).outputs.out == [8, 11, 14]


@workflow.define
def SplitRoute(codes: list[int]) -> list:
    g = workflow.add(Gates().split(code=codes), name="G")
    c0 = workflow.add(Inc(a=1), name="C0", when=g.g0)
    c1 = workflow.add(Dec(a=1), name="C1", when=g.g1, unless=[g.g0])
    m = workflow.add(
        select(2)(when_0=g.g0, value_0=c0.out, when_1=g.g1, value_1=c1.out),
        name="merge",
    )
    return m.out


def test_split_route_one_element_per_record(submitter):
    """A 2-case route per record of a split gate node: every node has one element per
    record, and each record follows the ordered rule"""
    codes = list(range(9)) * 3  # every (g0, g1) pair, 27 records
    rounds = drive(runner_for(submitter, SplitRoute(codes=codes)))
    for name in ("C0", "C1", "merge"):
        elements = [s.job.state_index for s in settled(rounds, name)]
        elements += [j.state_index for j in dispatched(rounds, name)]
        assert sorted(elements) == list(range(len(codes)))
    out = submitter(SplitRoute(codes=codes)).outputs.out
    assert len(out) == len(codes)
    expected = {
        (True, None): 2,  # case 0 runs
        (False, True): 0,  # case 1 runs
        (False, False): "not-routed",
        ("A", None): "unknown",  # an Absent first gate decides
        (False, "A"): "unknown",
    }
    for code, value in zip(codes, out):
        g0, g1 = code % 3, code // 3 % 3
        key = (
            {0: False, 1: True, 2: "A"}[g0],
            None if g0 in (1, 2) else {0: False, 1: True, 2: "A"}[g1],
        )
        want = expected[key]
        assert (value.cause if isinstance(value, Absent) else value) == want


@python.define
def Add2(a: int, b: int) -> int:
    return a + b


@workflow.define
def ZipDiamond(xs: list[int], ys: list[int]) -> list[int]:
    a = workflow.add(Count().split(x=xs), name="A")
    b = workflow.add(Count().split(x=ys), name="B")
    p = workflow.add(Add2(a=a.out, b=b.out).split(("_A", "_B")), name="P")
    c0 = workflow.add(Inc(a=p.out), name="C0")
    c1 = workflow.add(Inc(a=p.out), name="C1")
    m = workflow.add(Sum3(a=p.out, b=c0.out, c=c1.out), name="M")
    return m.out


@workflow.define
def ZipSplitDiamond(xs: list[int], ys: list[int], zs: list[int]) -> list[int]:
    a = workflow.add(Count().split(x=xs), name="A")
    b = workflow.add(Count().split(x=ys), name="B")
    s = workflow.add(Count().split(x=zs), name="S")
    p = workflow.add(
        Sum3(a=a.out, b=b.out, c=s.out).split([("_A", "_B"), "_S"]), name="P"
    )
    c0 = workflow.add(Inc(a=p.out), name="C0")
    c1 = workflow.add(Inc(a=p.out), name="C1")
    m = workflow.add(Sum3(a=p.out, b=c0.out, c=c1.out), name="M")
    return m.out


def elements(rounds, name) -> list:
    """The state indices of a node's elements, dispatched or settled"""
    found = [s.job.state_index for s in settled(rounds, name)]
    return sorted(found + [j.state_index for j in dispatched(rounds, name)])


@pytest.mark.parametrize(
    "task, expected",
    [
        (ZipDiamond(xs=[1, 2, 3], ys=[10, 20, 30]), [35, 68, 101]),
        (
            ZipSplitDiamond(xs=[1, 2], ys=[10, 20], zs=[100, 200, 300]),
            [
                3 * (a + b + z) + 2
                for a, b in ((1, 10), (2, 20))
                for z in (100, 200, 300)
            ],
        ),
    ],
    ids=["zip", "zip-outer-split"],
)
def test_diamond_over_zipped_split_one_element_per_record(submitter, task, expected):
    """A diamond over a node with a zipped or outer upstream state keeps that state"""
    rounds = drive(runner_for(submitter, task))
    assert elements(rounds, "M") == list(range(len(expected)))
    assert submitter(task).outputs.out == expected


@workflow.define
def ZipRoute(xs: list[int], ys: list[int]) -> list:
    a = workflow.add(Count().split(x=xs), name="A")
    b = workflow.add(Count().split(x=ys), name="B")
    code = workflow.add(Add2(a=a.out, b=b.out).split(("_A", "_B")), name="code")
    g = workflow.add(Gates(code=code.out), name="G")
    c0 = workflow.add(Inc(a=1), name="C0", when=g.g0)
    c1 = workflow.add(Dec(a=1), name="C1", when=g.g1, unless=[g.g0])
    m = workflow.add(
        select(2)(when_0=g.g0, value_0=c0.out, when_1=g.g1, value_1=c1.out),
        name="merge",
    )
    return m.out


def test_route_over_zipped_pair_one_element_per_record(submitter):
    """A 2-case route whose gate node reads a scalar-zipped pair: one element per
    record in every node, and each record follows the ordered rule"""
    codes = list(range(9)) + [1, 3, 5]  # 12 records, every (g0, g1) pair
    xs, ys = [c % 3 for c in codes], [c - c % 3 for c in codes]
    rounds = drive(runner_for(submitter, ZipRoute(xs=xs, ys=ys)))
    for name in ("G", "C0", "C1", "merge"):
        assert elements(rounds, name) == list(range(len(codes)))
    out = submitter(ZipRoute(xs=xs, ys=ys)).outputs.out
    gate = {0: False, 1: True, 2: "A"}
    for code, value in zip(codes, out):
        g0, g1 = gate[code % 3], gate[code // 3 % 3]
        want = (
            2
            if g0 is True
            else (
                "unknown"
                if g0 == "A"
                else (0 if g1 is True else "unknown" if g1 == "A" else "not-routed")
            )
        )
        assert (value.cause if isinstance(value, Absent) else value) == want


# -- a node reading an upstream directly and through a descendant whose state holds it: the
# upstream is read at the projection of the descendant's element ---------------------------------


@python.define
def Tup(p: int, q: int, r: int = 0) -> list:
    return [p, q, r]


@workflow.define
def ReadPA(xs: list[int], ys: list[int], zip_: bool = False) -> list:
    a = workflow.add(Count().split(x=xs), name="A")
    b = workflow.add(Count().split(x=ys), name="B")
    pair = Add2(a=a.out, b=b.out).split(("_A", "_B") if zip_ else ["_A", "_B"])
    p = workflow.add(pair, name="P")
    m = workflow.add(Tup(p=p.out, q=a.out), name="M")
    return m.out


@workflow.define
def ReadPAB(xs: list[int], ys: list[int], explicit: bool = False) -> list:
    a = workflow.add(Count().split(x=xs), name="A")
    b = workflow.add(Count().split(x=ys), name="B")
    p = workflow.add(Add2(a=a.out, b=b.out), name="P")
    tup = Tup(p=p.out, q=a.out, r=b.out)
    m = workflow.add(tup.split(["_A", "_B"]) if explicit else tup, name="M")
    return m.out


@workflow.define
def ReadPCB(xs: list[int], ys: list[int]) -> list:
    a = workflow.add(Count().split(x=xs), name="A")
    b = workflow.add(Count().split(x=ys), name="B")
    p = workflow.add(Add2(a=a.out, b=b.out), name="P")
    c = workflow.add(Inc(a=p.out), name="C")
    m = workflow.add(Tup(p=p.out, q=c.out, r=b.out), name="M")
    return m.out


@workflow.define
def ReadAncestorOwnSplit(xs: list[int], ys: list[int]) -> list:
    s = workflow.add(Count().split(x=xs), name="S")
    g = workflow.add(Add2(a=s.out).split(["_S", "b"], b=ys), name="G")
    c = workflow.add(Inc(a=g.out), name="C")
    m = workflow.add(Tup(p=s.out, q=g.out, r=c.out), name="M")
    return m.out


@workflow.define
def ReadOuterTerm(xs: list[int], ys: list[int], zs: list[int]) -> list:
    a = workflow.add(Count().split(x=xs), name="A")
    b = workflow.add(Count().split(x=ys), name="B")
    s = workflow.add(Count().split(x=zs), name="S")
    p = workflow.add(
        Sum3(a=a.out, b=b.out, c=s.out).split([("_A", "_B"), "_S"]), name="P"
    )
    m = workflow.add(Tup(p=p.out, q=s.out), name="M")
    return m.out


SIZES = [(2, 2), (3, 4)]


def _axes(n, m):
    return [10 * (i + 1) for i in range(n)], [i + 1 for i in range(m)]


@pytest.mark.parametrize("n, m", SIZES)
def test_read_outer_node_and_member(submitter, n, m):
    xs, ys = _axes(n, m)
    out = submitter(ReadPA(xs=xs, ys=ys)).outputs.out
    assert out == [[a + b, a, 0] for a in xs for b in ys]


@pytest.mark.parametrize("n", [2, 4])
def test_read_zip_node_and_member(submitter, n):
    xs, ys = _axes(n, n)
    out = submitter(ReadPA(xs=xs, ys=ys, zip_=True)).outputs.out
    assert out == [[a + b, a, 0] for a, b in zip(xs, ys)]


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("n, m", SIZES)
def test_read_outer_node_and_both_members(submitter, n, m, explicit):
    xs, ys = _axes(n, m)
    out = submitter(ReadPAB(xs=xs, ys=ys, explicit=explicit)).outputs.out
    assert out == [[a + b, a, b] for a in xs for b in ys]


@pytest.mark.parametrize("n, m", SIZES)
def test_read_outer_node_its_reader_and_member(submitter, n, m):
    xs, ys = _axes(n, m)
    out = submitter(ReadPCB(xs=xs, ys=ys)).outputs.out
    assert out == [[a + b, a + b + 1, b] for a in xs for b in ys]


@pytest.mark.parametrize("n, m", SIZES)
def test_read_ancestor_beside_node_with_own_split(submitter, n, m):
    xs, ys = _axes(n, m)
    out = submitter(ReadAncestorOwnSplit(xs=xs, ys=ys)).outputs.out
    assert out == [[s, s + b, s + b + 1] for s in xs for b in ys]


@pytest.mark.parametrize("n, m", SIZES)
def test_read_outer_term_beside_zip_outer_split(submitter, n, m):
    xs, zs = _axes(n, m)
    ys = [100 * x for x in xs]
    out = submitter(ReadOuterTerm(xs=xs, ys=ys, zs=zs)).outputs.out
    assert out == [[a + b + z, z, 0] for a, b in zip(xs, ys) for z in zs]


@python.define
def Items(n: int) -> list[int]:
    return list(range(1, n + 1))


@workflow.define
def ReadPAPartial(n: int, ys: list[int]) -> list:
    items = workflow.add(Items(n=n), name="I")
    a = workflow.add(Count().split(x=items.out), name="A")
    b = workflow.add(Count().split(x=ys), name="B")
    p = workflow.add(Add2(a=a.out, b=b.out), name="P")
    m = workflow.add(Tup(p=p.out, q=a.out), name="M")
    return m.out


@pytest.mark.parametrize("n, m", SIZES)
def test_projection_beside_an_upstream_expanded_per_element(submitter, n, m):
    """An upstream split over a lazy list, read directly and through a descendant"""
    ys = [10 * (i + 1) for i in range(m)]
    out = submitter(ReadPAPartial(n=n, ys=ys)).outputs.out
    assert out == [[a + b, a, 0] for a in range(1, n + 1) for b in ys]


@python.define
def Tup4(s: int, g: int, c0: int, c1: int) -> list:
    return [s, g, c0, c1]


@workflow.define
def ChainDiamond(xs: list[int], late: bool = False) -> list:
    s = workflow.add(Count().split(x=xs), name="S")
    g = workflow.add(Count(x=s.out), name="G")
    c0 = workflow.add(Inc(a=g.out), name="C0")
    c1 = workflow.add(Inc(a=g.out), name="C1")
    first = c1.out if late else g.out
    m = workflow.add(Tup4(s=s.out, g=first, c0=c0.out, c1=c1.out), name="M")
    return m.out


@pytest.mark.parametrize("late", [False, True])
def test_diamond_over_an_inheriting_chain_reads_one_element(submitter, late):
    """Readers that inherit a split through a chain of nodes are read at its element"""
    out = submitter(ChainDiamond(xs=[1, 2, 3], late=late)).outputs.out
    assert out == [[x, x + 1 if late else x, x + 1, x + 1] for x in (1, 2, 3)]


@pytest.mark.parametrize("grouped", [False, True])
def test_projected_node_is_never_expanded_per_element(submitter, monkeypatch, grouped):
    """A node with a projected upstream takes the barrier path, which reads every
    upstream at its full state, or is a typed error when it cannot"""
    from pydra.engine import runner as runner_mod
    from pydra.engine.partial import classify
    from pydra.engine.state import Grouping, PydraStateError

    modes = {}

    def forced(ex):
        if ex.name == "P":
            assert classify(ex)[0] == "partial"  # what P is without a projection
            ex.state.projected = ["B"]
            if grouped:  # a grouping node cannot be a barrier
                ex.state.group_by = {"P.unused": Grouping("P.unused", [0])}
            modes["P"] = classify(ex)
        return modes["P"] if ex.name == "P" else classify(ex)

    monkeypatch.setattr(runner_mod, "classify", forced)
    runner = runner_for(submitter, ReadPAPartial(n=2, ys=[10, 20]))
    drive(runner)
    mode, detail = modes["P"]
    if grouped:
        assert mode == "error" and isinstance(detail, PydraStateError)
        assert "projection" in str(detail)
    else:
        assert mode == "barrier"


# -- siblings: inputs tracing back to one split through nodes that only inherit share its
# index ---------------------------------------------------------------------------------------------


@python.define
def Double2(a: int) -> int:
    return 2 * a


@python.define
def Mul(a: int, y: int) -> int:
    return a * y


@workflow.define
def Siblings(xs: list[int], shape: str = "two", ys: list[int] = ()) -> list:
    r = workflow.add(Count().split(x=xs), name="R")
    s = workflow.add(Inc(a=r.out), name="S")
    if shape == "chain":
        t = workflow.add(Double2(a=workflow.add(Inc(a=r.out), name="I").out), name="T")
    elif shape == "own":
        t = workflow.add(Mul(a=r.out).split(["_R", "y"], y=ys), name="T")
    else:
        t = workflow.add(Double2(a=r.out), name="T")
    if shape == "three":
        u = workflow.add(Dec(a=r.out), name="U")
        m = workflow.add(Tup(p=s.out, q=t.out, r=u.out), name="M")
    elif shape == "explicit":
        m = workflow.add(Tup(p=s.out, q=t.out).split(["_S", "_T"]), name="M")
    else:
        m = workflow.add(Tup(p=s.out, q=t.out), name="M")
    return m.out


@workflow.define
def Independent(xs: list[int], ys: list[int]) -> list:
    r = workflow.add(Count().split(x=xs), name="R")
    q = workflow.add(Count().split(x=ys), name="Q")
    s = workflow.add(Inc(a=r.out), name="S")
    t = workflow.add(Double2(a=q.out), name="T")
    m = workflow.add(Tup(p=s.out, q=t.out), name="M")
    return m.out


RECORDS = [3, 12]


def _records(n):
    return [10 * (i + 1) for i in range(n)]


@pytest.mark.parametrize("n", RECORDS)
def test_siblings_share_their_split(submitter, n):
    xs = _records(n)
    out = submitter(Siblings(xs=xs)).outputs.out
    assert out == [[x + 1, 2 * x, 0] for x in xs]


@pytest.mark.parametrize("n", RECORDS)
def test_three_siblings_share_their_split(submitter, n):
    xs = _records(n)
    out = submitter(Siblings(xs=xs, shape="three")).outputs.out
    assert out == [[x + 1, 2 * x, x - 1] for x in xs]


@pytest.mark.parametrize("n", RECORDS)
def test_siblings_through_chains_of_different_length(submitter, n):
    xs = _records(n)
    out = submitter(Siblings(xs=xs, shape="chain")).outputs.out
    assert out == [[x + 1, 2 * (x + 1), 0] for x in xs]


@pytest.mark.parametrize("n", RECORDS)
def test_sibling_with_its_own_split_is_projected(submitter, n):
    xs, ys = _records(n), [2, 3]
    out = submitter(Siblings(xs=xs, shape="own", ys=ys)).outputs.out
    assert out == [[x + 1, x * y, 0] for x in xs for y in ys]


@pytest.mark.parametrize("n", RECORDS)
def test_independent_splits_still_cross(submitter, n):
    xs, ys = _records(n), [1, 2]
    out = submitter(Independent(xs=xs, ys=ys)).outputs.out
    assert out == [[x + 1, 2 * y, 0] for x in xs for y in ys]


@pytest.mark.parametrize("n", RECORDS)
def test_explicit_outer_of_siblings_crosses(submitter, n):
    xs = _records(n)
    out = submitter(Siblings(xs=xs, shape="explicit")).outputs.out
    assert out == [[x + 1, 2 * z, 0] for x in xs for z in xs]


@workflow.define
def OuterWithAncestor(xs: list[int]) -> list:
    r = workflow.add(Count().split(x=xs), name="R")
    s = workflow.add(Inc(a=r.out), name="S")
    m = workflow.add(Tup(p=s.out, q=r.out).split(["_S", "_R"]), name="M")
    return m.out


@pytest.mark.parametrize("n", RECORDS)
def test_explicit_outer_of_a_node_and_its_ancestor_crosses(submitter, n):
    xs = _records(n)
    out = submitter(OuterWithAncestor(xs=xs)).outputs.out
    assert out == [[x + 1, z, 0] for x in xs for z in xs]


# -- an upstream the splitter does not name, beside a named splitter, is read at the
# shared record ----------------------------------------------------------------------------------


@python.define
def Small(a: int) -> bool:
    return a < 25


@workflow.define
def ZipWithUnnamed(xs: list[int], gate: bool = False) -> list:
    r = workflow.add(Count().split(x=xs), name="records")
    x = workflow.add(Inc(a=r.out), name="X")
    y = workflow.add(Double2(a=r.out), name="Y")
    if gate:
        g = workflow.add(Small(a=r.out), name="G")
        h = Tup(p=r.out, q=x.out).split(("_X", "_records"))
        m = workflow.add(h, name="M", when=g.out)
    else:
        h = Tup(p=r.out, q=x.out, r=y.out).split(("_X", "_records"))
        m = workflow.add(h, name="M")
    return m.out


@pytest.mark.parametrize("n", RECORDS)
def test_unnamed_sibling_beside_a_named_zip_reads_its_record(submitter, n):
    xs = _records(n)
    out = submitter(ZipWithUnnamed(xs=xs)).outputs.out
    assert out == [[x, x + 1, 2 * x] for x in xs]


@pytest.mark.parametrize("n", RECORDS)
def test_gate_from_a_mapped_node_beside_a_named_zip(submitter, n):
    xs = _records(n)
    out = submitter(ZipWithUnnamed(xs=xs, gate=True)).outputs.out
    assert [o if isinstance(o, list) else o.cause for o in out] == [
        [x, x + 1, 0] if x < 25 else "not-routed" for x in xs
    ]


@workflow.define
def KeyedIndependent(xs: list[int], qs: list[int]) -> list:
    r = workflow.add(Count().split(x=xs), name="R")
    a = workflow.add(Items(n=r.out), name="A")
    q = workflow.add(Count().split(x=qs), name="Q")
    m = workflow.add(Tup(p=q.out).split(("_Q", "q"), q=a.out), name="M")
    return m.out


def test_keyed_operand_not_sharing_the_source_split_is_refused_at_construction():
    from pydra.engine.state import PydraStateError

    with pytest.raises(PydraStateError, match="pairs its elements with those of 'Q'"):
        Workflow.construct(KeyedIndependent(xs=[2, 3], qs=[7, 8]))


@pytest.mark.parametrize(
    "chosen, mode, zip_advised",
    [
        (("B", "BK"), "plain", True),
        (("G", "PRQ"), "plain", False),
        (("R", "Q", "G"), "zipsub", False),
    ],
    ids=["same-source items", "different axes", "zip group"],
)
def test_overlap_refusal_advises_a_zip_only_over_one_sources_items(
    chosen, mode, zip_advised
):
    """The zip pairs two upstreams only when each adds the items of one source; else
    the advice is the outer splitter or a node holding both"""
    from pydra.engine.state import PydraStateError
    from pydra.engine.tests import state_oracle as oracle

    task = oracle.build(chosen, mode, "Advice_" + "_".join(chosen))(r=[3, 13])
    with pytest.raises(PydraStateError, match="without either holding") as error:
        Workflow.construct(task)
    message = str(error.value)
    assert ("zip them" in message) is zip_advised
    assert "outer splitter" in message and "node that holds both" in message
    if zip_advised:
        assert "('_B', '_BK')" in message
