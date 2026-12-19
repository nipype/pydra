"""Lazy fields inside the list, tuple and dict value of a node input: graph edges,
ordering, resolution, checksum, and the refused cases"""

import collections
import typing as ty
import pytest
from pydra.compose import python, workflow
from pydra.engine.absent import Absent
from pydra.engine.lazy import LazyContainerError
from pydra.engine.runner import Failed, GraphRunner
from pydra.engine.submitter import Submitter
from pydra.engine.workflow import Workflow


@python.define
def Inc(x: int) -> int:
    """``x + 1``, or an ``Absent`` when ``x`` is negative"""
    if x < 0:
        return Absent(cause="negative", source="Inc")
    return x + 1


@python.define
def Add(x: int, y: int) -> int:
    return x + y


@python.define
def Text(x: int) -> str:
    return str(x)


@python.define
def JoinList(vs: list[int]) -> list[int]:
    return vs


@python.define
def JoinTuple(vs: tuple[int, int]) -> tuple[int, int]:
    return vs


@python.define
def JoinDict(vs: dict[str, int]) -> dict[str, int]:
    return vs


@python.define
def JoinAny(vs: ty.Any) -> ty.Any:
    return vs


@python.define(inputs={"vs": python.arg(type=list[int], absent="fill", fill=0)})
def JoinFill(vs) -> list[int]:
    return vs


@python.define(inputs={"vs": python.arg(type=list[int], absent="accept")})
def JoinAccept(vs) -> ty.Any:
    return vs


def _chain(x):
    """``a = x + 1`` and ``b = a + 1``: ``b`` runs after ``a``"""
    a = workflow.add(Inc(x=x), name="a")
    b = workflow.add(Inc(x=a.out), name="b")
    return a, b


@workflow.define
def InList(x: int) -> list[int]:
    a, b = _chain(x)
    return workflow.add(JoinList(vs=[b.out, a.out]), name="j").out


@workflow.define
def InTuple(x: int) -> tuple[int, int]:
    a, b = _chain(x)
    return workflow.add(JoinTuple(vs=(b.out, a.out)), name="j").out


@workflow.define
def InDict(x: int) -> dict[str, int]:
    a, b = _chain(x)
    return workflow.add(JoinDict(vs={"b": b.out, "a": a.out}), name="j").out


@workflow.define
def Literal(x: int) -> list[int]:
    _chain(x)
    return workflow.add(JoinList(vs=[x + 2, x + 1]), name="j").out


CASES = {
    "list": (InList, [3, 2]),
    "tuple": (InTuple, (3, 2)),
    "dict": (InDict, {"b": 3, "a": 2}),
}


@pytest.fixture
def submitter(tmp_path):
    with Submitter(worker="debug", cache_root=tmp_path) as sub:
        yield sub


def handed(submitter, task):
    """The rounds of a run and its job ``j``"""
    runner = GraphRunner(
        task, submitter.store, submitter=submitter, on_error="raise_at_end"
    )
    jobs = {}
    rounds = []
    while not runner.done:
        dispatch = runner.ready().dispatch
        assert dispatch, runner.stuck()
        rounds.append(sorted(j.name for j in dispatch))
        for job in dispatch:
            jobs[job.name] = job
            runner.complete(job, job.run())
    return rounds, jobs["j"]


@pytest.mark.parametrize("case", CASES)
def test_edges_from_inside_a_container(case):
    wf = Workflow.construct(CASES[case][0](x=1))
    edges = {(a.name, b.name) for a, b in wf.graph().edges}
    assert edges == {("a", "b"), ("a", "j"), ("b", "j")}


@pytest.mark.parametrize("case", CASES)
def test_node_runs_after_its_upstreams_and_reads_their_values(submitter, case):
    task, expected = CASES[case]
    rounds, j = handed(submitter, task(x=1))
    assert rounds == [["a"], ["b"], ["j"]]
    assert type(j.task.vs) is type(expected)
    assert j.task.vs == expected
    assert submitter(task(x=1)).outputs.out == expected


def test_value_and_checksum_equal_the_literal_form(submitter, tmp_path):
    _, nested = handed(submitter, InList(x=1))
    with Submitter(worker="debug", cache_root=tmp_path / "literal") as other:
        _, literal = handed(other, Literal(x=1))
    assert nested.task.vs == literal.task.vs == [3, 2]
    assert nested.task._checksum == JoinList(vs=[3, 2])._checksum
    assert nested.checksum == literal.checksum


@workflow.define
def Nested(x: int) -> ty.Any:
    a, b = _chain(x)
    vs = [[b.out, 7], {"k": (a.out, [b.out])}]
    return workflow.add(JoinAny(vs=vs), name="j").out


def test_nested_containers_are_resolved_in_place(submitter):
    rounds, j = handed(submitter, Nested(x=1))
    assert rounds == [["a"], ["b"], ["j"]]
    assert j.task.vs == [[3, 7], {"k": (2, [3])}]
    assert j.task._checksum == JoinAny(vs=[[3, 7], {"k": (2, [3])}])._checksum


@workflow.define
def Untyped(x: int) -> ty.Any:
    a, b = _chain(x)
    return workflow.add(JoinAny(vs=[b.out, a.out]), name="j").out


def test_an_untyped_container_is_resolved_not_stringified(submitter):
    assert submitter(Untyped(x=1)).outputs.out == [3, 2]


def test_a_nested_lazy_field_is_type_checked():
    @workflow.define
    def Mistyped(x: int) -> list[int]:
        t = workflow.add(Text(x=x), name="t")
        return workflow.add(JoinList(vs=[t.out]), name="j").out

    with pytest.raises(TypeError) as exc:
        Workflow.construct(Mistyped(x=1))
    assert "lazy field" in str(exc.value.__cause__)


@workflow.define
def CombinedUpstream(xs: list[int]) -> ty.Any:
    c = workflow.add(Inc().split(x=xs).combine("x"), name="c")
    a = workflow.add(Inc(x=1), name="a")
    return workflow.add(JoinAny(vs=[c.out, a.out]), name="j").out


def test_a_fully_combined_upstream_is_read_whole_and_adds_no_state(submitter):
    wf = Workflow.construct(CombinedUpstream(xs=[1, 2]))
    assert wf["j"].state is None
    rounds, j = handed(submitter, CombinedUpstream(xs=[1, 2]))
    assert rounds[-1] == ["j"]
    assert j.task.vs == [[2, 3], 2]


@workflow.define
def AbsentUpstream(x: int, join: str) -> ty.Any:
    a = workflow.add(Inc(x=x), name="a")
    b = workflow.add(Inc(x=1), name="b")
    task = {"list": JoinList, "fill": JoinFill, "accept": JoinAccept}[join]
    return workflow.add(task(vs=[b.out, a.out]), name="j").out


def test_an_absent_leaf_propagates_by_default(submitter):
    out = submitter(AbsentUpstream(x=-1, join="list")).outputs.out
    assert isinstance(out, Absent) and out.cause == "negative"


def test_an_absent_leaf_is_filled(submitter):
    assert submitter(AbsentUpstream(x=-1, join="fill")).outputs.out == [2, 0]


def test_an_absent_leaf_is_accepted(submitter):
    out = submitter(AbsentUpstream(x=-1, join="accept")).outputs.out
    assert out[0] == 2 and isinstance(out[1], Absent)


def _refused(build):
    @workflow.define
    def Refused(xs: list[int]) -> ty.Any:
        return build(xs)

    with pytest.raises(LazyContainerError) as exc:
        Workflow.construct(Refused(xs=[1, 2]))
    return str(exc.value)


@pytest.mark.parametrize(
    "wrap",
    [
        lambda v: collections.OrderedDict(k=v),
        lambda v: collections.deque([v]),
        lambda v: collections.namedtuple("Pair", "a b")(v, 1),
        lambda v: [collections.OrderedDict(k=v)],
    ],
    ids=["OrderedDict", "deque", "namedtuple", "inside-a-list"],
)
def test_a_lazy_field_in_an_unsupported_container_is_refused(wrap):
    def build(xs):
        a = workflow.add(Inc(x=1), name="a")
        return workflow.add(JoinAny(vs=wrap(a.out)), name="j").out

    assert "list, tuple or dict" in _refused(build)


def test_a_lazy_field_inside_a_split_field_is_refused():
    def build(xs):
        a = workflow.add(Inc(x=1), name="a")
        b = workflow.add(Inc(x=2), name="b")
        return workflow.add(Inc().split(x=[a.out, b.out]), name="j").out

    assert "split" in _refused(build)


def test_an_unsupported_container_set_after_add_is_refused():
    def build(xs):
        a = workflow.add(Inc(x=1), name="a")
        j = workflow.add(JoinAny(vs=[a.out]), name="j")
        workflow.this()["j"].inputs.vs = collections.OrderedDict(k=a.out)
        return j.out

    assert "list, tuple or dict" in _refused(build)


# -- per-element reads of split upstream nodes ------------------------------------------


@python.define
def Raise(x: int) -> int:
    if x == 0:
        raise ValueError("x is 0")
    return x


@workflow.define
def PerRecord(xs: list[int]) -> ty.Any:
    """``a`` per record, ``b`` reads ``a``: ``j`` reads both per record"""
    a = workflow.add(Inc().split(x=xs), name="a")
    b = workflow.add(Inc(x=a.out), name="b")
    return workflow.add(JoinList(vs=[b.out, a.out]), name="j").out


@workflow.define
def PerRecordSplit(xs: list[int]) -> ty.Any:
    a = workflow.add(Inc().split(x=xs), name="a")
    b = workflow.add(Inc(x=a.out), name="b")
    task = JoinList(vs=[b.out, a.out]).split(("_b", "_a"))
    return workflow.add(task, name="j").out


@workflow.define
def PerRecordCombined(xs: list[int]) -> ty.Any:
    a = workflow.add(Inc().split(x=xs), name="a")
    b = workflow.add(Inc(x=a.out), name="b")
    return workflow.add(JoinList(vs=[b.out, a.out]).combine("a.x"), name="j").out


@workflow.define
def Siblings(xs: list[int]) -> ty.Any:
    r = workflow.add(Inc().split(x=xs), name="r")
    a = workflow.add(Inc(x=r.out), name="a")
    b = workflow.add(Text(x=r.out), name="b")
    return workflow.add(JoinAny(vs={"n": a.out, "s": (b.out, r.out)}), name="j").out


@workflow.define
def Broadcast(xs: list[int]) -> ty.Any:
    a = workflow.add(Inc().split(x=xs), name="a")
    c = workflow.add(Inc(x=10), name="c")
    return workflow.add(JoinList(vs=[a.out, c.out]), name="j").out


@workflow.define
def Independent(xs: list[int], ys: list[int]) -> ty.Any:
    a = workflow.add(Inc().split(x=xs), name="a")
    b = workflow.add(Inc().split(x=ys), name="b")
    return workflow.add(JoinList(vs=[a.out, b.out]), name="j").out


@workflow.define
def OneErrors(xs: list[int]) -> ty.Any:
    a = workflow.add(Raise().split(x=xs), name="a")
    b = workflow.add(Inc(x=a.out), name="b")
    return workflow.add(JoinList(vs=[b.out, a.out]), name="j").out


def _elements(submitter, task):
    """The jobs of ``j`` by state index"""
    runner = GraphRunner(
        task, submitter.store, submitter=submitter, on_error="continue"
    )
    jobs = {}
    while dispatch := runner.ready().dispatch:
        for job in dispatch:
            if job.name == "j":
                jobs[job.state_index] = job
            try:
                runner.complete(job, job.run())
            except ValueError as exc:
                runner.complete(job, Failed(exc))
    return runner, jobs


@pytest.mark.parametrize("task", [PerRecord, PerRecordSplit], ids=["default", "split"])
def test_a_container_of_per_record_reads_runs_once_per_record(submitter, task):
    _, jobs = _elements(submitter, task(xs=[1, 5]))
    assert {k: j.task.vs for k, j in jobs.items()} == {0: [3, 2], 1: [7, 6]}
    assert submitter(task(xs=[1, 5])).outputs.out == [[3, 2], [7, 6]]


def test_a_combine_over_the_shared_axis_collects_the_records(submitter):
    assert submitter(PerRecordCombined(xs=[1, 5])).outputs.out == [[3, 2], [7, 6]]


def test_each_element_checksum_equals_the_literal_form(submitter):
    _, jobs = _elements(submitter, PerRecord(xs=[1, 5]))
    assert jobs[0].task._checksum == JoinList(vs=[3, 2])._checksum
    assert jobs[1].task._checksum == JoinList(vs=[7, 6])._checksum


def test_siblings_of_one_split_pair_by_record_not_by_product(submitter):
    _, jobs = _elements(submitter, Siblings(xs=[1, 5, 9]))
    assert [jobs[k].task.vs for k in sorted(jobs)] == [
        {"n": 3, "s": ("2", 2)},
        {"n": 7, "s": ("6", 6)},
        {"n": 11, "s": ("10", 10)},
    ]


def test_an_unsplit_entry_is_read_whole_by_every_element(submitter):
    assert submitter(Broadcast(xs=[1, 5])).outputs.out == [[2, 11], [6, 11]]


def test_an_absent_entry_stays_in_its_record(submitter):
    out = submitter(PerRecord(xs=[1, -1, 5])).outputs.out
    assert out[0] == [3, 2] and out[2] == [7, 6]
    assert isinstance(out[1], Absent) and out[1].cause == "negative"


def test_an_error_stays_in_its_record(submitter):
    runner, jobs = _elements(submitter, OneErrors(xs=[1, 0, 5]))
    assert {k: j.task.vs for k, j in jobs.items()} == {0: [2, 1], 2: [6, 5]}
    assert list(runner.exec_graph["j"].unrunnable) == [1]


def test_upstream_nodes_that_cannot_be_paired_are_a_node_error(submitter):
    runner, jobs = _elements(submitter, Independent(xs=[1, 2], ys=[3, 4]))
    assert not jobs and runner.failed
    j = runner.exec_graph["j"]
    assert j.mode == "error" and not j.tasks
    (entry,) = [e for e in runner.entries if e.job_name == "j"]
    assert entry.phase == "resolution" and "PydraStateError" in entry.exception_type


@workflow.define
def CombinedAbsent(mode: str) -> ty.Any:
    c = workflow.add(Inc().split(x=[1, -1]).combine("x"), name="c")
    task = {
        "propagate": JoinAny,
        "drop": JoinDropNested,
        "fill": JoinFillNested,
        "accept": JoinAcceptNested,
    }[mode]
    return workflow.add(task(vs=[c.out, 7]), name="j").out


@pytest.mark.parametrize(
    "mode,expected",
    [("drop", [[2], 7]), ("fill", [[2, 0], 7]), ("accept", None)],
)
def test_an_absent_element_of_a_combined_entry_follows_the_mode(
    submitter, mode, expected
):
    out = submitter(CombinedAbsent(mode=mode)).outputs.out
    if expected is None:
        assert out[0][0] == 2 and isinstance(out[0][1], Absent) and out[1] == 7
    else:
        assert out == expected


def test_an_absent_element_of_a_combined_entry_propagates(submitter):
    out = submitter(CombinedAbsent(mode="propagate")).outputs.out
    assert isinstance(out, Absent) and out.cause == "negative"


@python.define(inputs={"vs": python.arg(type=list, absent="drop")})
def JoinDropNested(vs) -> ty.Any:
    return vs


@python.define(inputs={"vs": python.arg(type=list, absent="fill", fill=0)})
def JoinFillNested(vs) -> ty.Any:
    return vs


@python.define(inputs={"vs": python.arg(type=list, absent="accept")})
def JoinAcceptNested(vs) -> ty.Any:
    return vs


@python.define(inputs={"vs": python.arg(type=list[int], absent="drop")})
def JoinDrop(vs) -> list[int]:
    return vs


@workflow.define
def Dropped(x: int) -> list[int]:
    a = workflow.add(Inc(x=x), name="a")
    b = workflow.add(Inc(x=1), name="b")
    return workflow.add(JoinDrop(vs=[b.out, a.out, 5]), name="j").out


def test_an_absent_leaf_is_dropped(submitter):
    assert submitter(Dropped(x=-1)).outputs.out == [2, 5]


@workflow.define
def GatedOff(x: int) -> list[int]:
    a = workflow.add(Inc(x=x), name="a")
    return workflow.add(JoinList(vs=[a.out]), name="j", when=False).out


def test_a_gated_off_reader_does_not_read_its_container(submitter):
    out = submitter(GatedOff(x=1)).outputs.out
    assert isinstance(out, Absent) and out.cause == "not-routed"


def test_a_task_holding_a_nested_lazy_field_is_unresolved():
    task = Workflow.construct(InList(x=1))["j"]._task
    with pytest.raises(ValueError, match="lazy values"):
        task._check_resolved()


@workflow.define
def InnerWf(vs: list[int]) -> list[int]:
    return workflow.add(JoinList(vs=vs), name="i").out


@workflow.define
def OuterWf(x: int) -> list[int]:
    a = workflow.add(Inc(x=x), name="a")
    return workflow.add(InnerWf(vs=[a.out]), name="w").out


def test_a_nested_workflow_with_a_nested_lazy_input_is_deferred():
    from pydra.utils.identity import DEFERRED, workflow_nodes

    assert workflow_nodes(OuterWf(x=1), None)["w"] == DEFERRED


def test_a_nested_workflow_reads_a_container_input(submitter):
    assert submitter(OuterWf(x=1)).outputs.out == [2]


@python.define
def Scale(x: int, vs: list[int]) -> list[int]:
    return [x * v for v in vs]


@workflow.define
def SplitReader(xs: list[int]) -> list[list[int]]:
    a, b = _chain(1)
    return workflow.add(Scale(vs=[b.out, a.out]).split(x=xs), name="j").out


def test_a_split_reader_reads_the_whole_container_in_each_element(submitter):
    wf = Workflow.construct(SplitReader(xs=[1, 10]))
    assert wf["j"].state.splitter_rpn == ["j.x"]
    assert submitter(SplitReader(xs=[1, 10])).outputs.out == [[3, 2], [30, 20]]


@workflow.define
def Projection(xs: list[int], ys: list[int]) -> ty.Any:
    a = workflow.add(Inc().split(x=xs), name="a")
    b = workflow.add(Add(x=a.out).split("y", y=ys), name="b")
    return workflow.add(JoinList(vs=[b.out, a.out]), name="j").out


def test_a_projection_onto_a_static_node_is_a_node_error(submitter):
    runner, jobs = _elements(submitter, Projection(xs=[1, 2], ys=[3, 4, 5]))
    assert not jobs and runner.failed
    assert runner.exec_graph["j"].mode == "error"
    (entry,) = [e for e in runner.entries if e.job_name == "j"]
    assert entry.phase == "resolution" and "PydraStateError" in entry.exception_type


@python.define
def Pair(x: int) -> list[int]:
    return [x, 2 * x]


def _static_with_partial(superset):
    """``j`` reads a static per-record ``s`` (per record and ``y`` when ``superset``)
    and the partial per-record gather ``c``"""

    def build(xs: list[int]) -> ty.Any:
        r = workflow.add(Inc().split(x=xs), name="r")
        if superset:
            s = workflow.add(Add(x=r.out).split("y", y=[0, 100]), name="s")
        else:
            s = workflow.add(Inc(x=r.out), name="s")
        p = workflow.add(Pair(x=r.out), name="p")
        e = workflow.add(Inc().split("x", x=p.out), name="e")
        c = workflow.add(Inc(x=e.out).combine("e.x"), name="c")
        return workflow.add(JoinAny(vs=[s.out, c.out]), name="j").out

    build.__name__ = "StaticWithPartial" + "Superset" * superset
    return workflow.define(build)


def test_a_static_and_a_partial_entry_on_one_axis_pair_by_record(submitter):
    _, jobs = _elements(submitter, _static_with_partial(False)(xs=[1, 5]))
    assert {k: j.task.vs for k, j in jobs.items()} == {
        0: [3, [4, 6]],
        1: [7, [8, 14]],
    }


def test_a_static_entry_holding_more_axes_than_a_partial_one_is_a_node_error(
    submitter,
):
    runner, jobs = _elements(submitter, _static_with_partial(True)(xs=[1, 5]))
    assert not jobs and runner.failed
    assert runner.exec_graph["j"].mode == "error"
    (entry,) = [e for e in runner.entries if e.job_name == "j"]
    assert entry.phase == "resolution" and "PydraStateError" in entry.exception_type
