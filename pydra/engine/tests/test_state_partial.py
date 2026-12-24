"""Partial ``State`` (proposal 0001 §3.1 step 2, RFC 0002 E2): a node that splits over
an upstream output is expanded one block per upstream element, so each element's
sub-state is released as soon as that upstream element has succeeded"""

import typing as ty
import pytest
from pydra.compose import python, workflow
from pydra.engine.absent import Absent
from pydra.engine.runner import Failed, GraphRunner
from pydra.engine.submitter import Submitter
from pydra.engine.workflow import Workflow
from pydra.engine.state import PydraStateError, group_axis
from pydra.engine.tests.test_readiness import BadInput


@python.define
def Seg(n: int) -> list[int]:
    return [n * 10 + i for i in range(n)]


@python.define
def L(x: int) -> list[int]:
    return [x, 2 * x, 3 * x]


@python.define(outputs=["a", "b"])
def Two(x: int) -> tuple[list[int], list[int]]:
    return [x, 2 * x], [10 * x, 20 * x]


@python.define(outputs=["a", "b"])
def Uneven(x: int) -> tuple[list[int], list[int]]:
    return [x, 2 * x], ([10 * x] if x == 2 else [10 * x, 20 * x])


@python.define
def FailOn2(x: int) -> list[int]:
    if x == 2:
        raise ValueError("record 2 failed")
    return [x, 2 * x, 3 * x]


@python.define
def AnyOut(x: int) -> ty.Any:
    return [x, 2 * x] if x != 2 else x


@python.define
def Route(go: bool, x: int) -> list[int]:
    return [x] if go else []


@python.define
def ListP(n: int) -> list[int]:
    return list(range(n))


@python.define
def Mul(x: int, y: int) -> int:
    return x * y


@python.define
def Add(x: int, d: int) -> int:
    return x + d


@python.define
def Ident(x: int) -> int:
    return x


@python.define
def Inc(x: int) -> int:
    return x + 1


@python.define
def Double(x: int) -> int:
    return 2 * x


@python.define
def IdentL(x: list[int]) -> list[int]:
    return x


@python.define
def SumL(x: list[int]) -> int:
    return sum(x)


# ----------------------------------------------------------------------------------
# Workflows


@workflow.define
def YOuter(x: list[int], y: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b = workflow.add(Mul().split(["y", "x"], x=a.out, y=y), name="B")
    return b.out


@workflow.define
def XOuter(x: list[int], y: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b = workflow.add(Mul().split(["x", "y"], x=a.out, y=y), name="B")
    return b.out


@workflow.define
def YOuterCombX(x: list[int], y: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b = workflow.add(Mul().split(["y", "x"], x=a.out, y=y).combine("x"), name="B")
    return b.out


@workflow.define
def YOuterCombY(x: list[int], y: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b = workflow.add(Mul().split(["y", "x"], x=a.out, y=y).combine("y"), name="B")
    return b.out


@workflow.define
def XOuterCombY(x: list[int], y: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b = workflow.add(Mul().split(["x", "y"], x=a.out, y=y).combine("y"), name="B")
    return b.out


@workflow.define
def MixedD(x: list[int], d: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    dd = workflow.add(Ident().split("x", x=d), name="D")
    b = workflow.add(Add(d=dd.out).split("x", x=a.out), name="B")
    return b.out


@workflow.define
def CombX(x: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b = workflow.add(Ident().split("x", x=a.out).combine("x"), name="B")
    return b.out


@workflow.define
def Downstream(x: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b = workflow.add(Ident().split("x", x=a.out), name="B")
    c = workflow.add(Mul(x=b.out, y=10), name="C")
    return c.out


@workflow.define
def DownCombBx(x: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b = workflow.add(Ident().split("x", x=a.out), name="B")
    c = workflow.add(Ident(x=b.out).combine("B.x"), name="C")
    return c.out


@workflow.define
def DownCombAx(x: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b = workflow.add(Ident().split("x", x=a.out), name="B")
    c = workflow.add(Ident(x=b.out).combine("A.x"), name="C")
    return c.out


@workflow.define
def RaggedDownCombAx(n: list[int]):
    a = workflow.add(Seg().split("n", n=n), name="A")
    b = workflow.add(Ident().split("x", x=a.out), name="B")
    c = workflow.add(Ident(x=b.out).combine("A.n"), name="C")
    return c.out


@workflow.define
def Sibling(x: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b1 = workflow.add(Mul(y=1).split("x", x=a.out), name="B1")
    b2 = workflow.add(Mul(y=1000).split("x", x=a.out), name="B2")
    c = workflow.add(Add(x=b1.out, d=b2.out).split(["_B1", "_B2"]), name="C")
    return c.out


@workflow.define
def UpCombAll(x: list[int]):
    a = workflow.add(Ident().split("x", x=x).combine("x"), name="A")
    b = workflow.add(Ident().split("x", x=a.out), name="B")
    return b.out


@workflow.define
def Unsplit(n: int):
    p = workflow.add(ListP(n=n), name="P")
    b = workflow.add(Mul(y=10).split("x", x=p.out), name="B")
    return b.out


@workflow.define
def ScalarSame(x: list[int]):
    a = workflow.add(Two().split("x", x=x), name="A")
    b = workflow.add(Add().split(("x", "d"), x=a.a, d=a.b), name="B")
    return b.out


@workflow.define
def UnevenZip(x: list[int]):
    a = workflow.add(Uneven().split("x", x=x), name="A")
    b = workflow.add(Add().split(("x", "d"), x=a.a, d=a.b), name="B")
    return b.out


@workflow.define
def StaticD(x: list[int], d: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b = workflow.add(Add().split(["x", "d"], x=a.out, d=d), name="B")
    c = workflow.add(Ident(x=b.out).combine("B.d"), name="C")
    return c.out


@workflow.define
def CombBoth(x: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b = workflow.add(Ident().split("x", x=a.out).combine(["x", "A.x"]), name="B")
    return b.out


@workflow.define
def CombAOnNode(x: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b = workflow.add(Ident().split("x", x=a.out).combine("A.x"), name="B")
    return b.out


@workflow.define
def UpComb(x: list[int], y: list[int]):
    a = workflow.add(Mul().split(["x", "y"], x=x, y=y).combine("y"), name="A")
    b = workflow.add(Ident().split("x", x=a.out), name="B")
    return b.out


@workflow.define
def Ragged(n: list[int]):
    a = workflow.add(Seg().split("n", n=n), name="A")
    b = workflow.add(Inc().split("x", x=a.out), name="B")
    return b.out


@workflow.define
def RaggedComb(n: list[int]):
    a = workflow.add(Seg().split("n", n=n), name="A")
    b = workflow.add(Inc().split("x", x=a.out).combine("x"), name="B")
    return b.out


@workflow.define
def EmptySplit(go: list[bool], x: int):
    p = workflow.add(Route(x=x).split("go", go=go), name="P")
    b = workflow.add(Double().split("x", x=p.out).combine("x"), name="B")
    return b.out


@workflow.define
def EmptySplitReader(go: list[bool], x: int):
    p = workflow.add(Route(x=x).split("go", go=go), name="P")
    b = workflow.add(Double().split("x", x=p.out).combine("x"), name="B")
    c = workflow.add(IdentL(x=b.out), name="C")
    return c.out


@workflow.define
def MixedAny(x: list[int]):
    a = workflow.add(AnyOut().split("x", x=x), name="A")
    b = workflow.add(Ident().split("x", x=a.out), name="B")
    return b.out


@workflow.define
def Records(n: list[int]):
    """Segments within records: split each record into its segments, process each
    segment, and gather the segments of each record back into one value per record"""
    a = workflow.add(Seg().split("n", n=n), name="A")
    b = workflow.add(Inc().split("x", x=a.out), name="B")
    c = workflow.add(Double(x=b.out).combine("B.x"), name="C")
    d = workflow.add(SumL(x=c.out), name="D")
    return d.out


@workflow.define
def PerRecord(x: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b = workflow.add(Ident().split("x", x=a.out).combine("x"), name="B")
    c = workflow.add(SumL(x=b.out), name="C")
    return c.out


@workflow.define
def FailRecord(x: list[int]):
    a = workflow.add(FailOn2().split("x", x=x), name="A")
    b = workflow.add(Mul(y=1).split("x", x=a.out), name="B")
    c = workflow.add(Ident(x=b.out).combine(["B.x", "A.x"]), name="C")
    e = workflow.add(SumL(x=c.out), name="E")
    return e.out


@workflow.define
def FailRecordGather(x: list[int]):
    a = workflow.add(FailOn2().split("x", x=x), name="A")
    b = workflow.add(Ident().split("x", x=a.out).combine("x"), name="B")
    c = workflow.add(SumL(x=b.out), name="C")
    return c.out


@workflow.define
def FailRecordReader(x: list[int]):
    a = workflow.add(FailOn2().split("x", x=x), name="A")
    b = workflow.add(Ident().split("x", x=a.out), name="B")
    c = workflow.add(Ident(x=b.out).combine("A.x"), name="C")
    return c.out


@workflow.define
def ZipStatic(x: list[int], y: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b = workflow.add(Mul().split(("x", "y"), x=a.out, y=y), name="B")
    return b.out


@workflow.define
def ZipPartials(x: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b1 = workflow.add(Mul(y=1).split("x", x=a.out), name="B1")
    b2 = workflow.add(Mul(y=1000).split("x", x=a.out), name="B2")
    c = workflow.add(Add(x=b1.out, d=b2.out).split(("_B1", "_B2")), name="C")
    return c.out


@workflow.define
def SameSrc(x: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    dd = workflow.add(SumL(x=a.out), name="D")
    b = workflow.add(Add(d=dd.out).split("x", x=a.out), name="B")
    return b.out


# ----------------------------------------------------------------------------------
# Helpers: a pure runner, driven by hand so that the test controls completion order


@pytest.fixture
def submitter(tmp_path):
    with Submitter(worker="debug", cache_root=tmp_path) as sub:
        yield sub


def runner_for(submitter, task) -> GraphRunner:
    return GraphRunner(
        task, submitter.store, submitter=submitter, on_error="raise_at_end"
    )


def finish(runner, job):
    """Run a handed-out job and report its outcome"""
    try:
        result = job.run()
    except Exception as exc:
        runner.complete(job, Failed(exc))
    else:
        runner.complete(job, result)


def by_name(jobs, name):
    return [j for j in jobs if j.name == name]


def outputs(runner):
    wf = runner.workflow
    return wf.outputs.out._get_value(workflow=wf, graph=runner.exec_graph)


def drain(runner, keep=None):
    """Run every handed-out job, round after round, except those ``keep`` holds back,
    which are returned"""
    held = []
    while True:
        jobs = runner.ready().dispatch
        if not jobs:
            return held
        for job in jobs:
            if keep is not None and keep(job):
                held.append(job)
            else:
                finish(runner, job)


def run_wf(task, worker, tmp_path):
    return task(worker=worker, cache_root=tmp_path).out


# ----------------------------------------------------------------------------------
# The brief's tests (pure runner)


def test_outer_split_over_upstream_output_per_element(submitter):
    """Upstream element 0 completed, element 1 not: element 0's sub-state is
    dispatched. Elements carry their key before the node is sealed and get today's flat
    index once it is"""
    runner = runner_for(submitter, YOuter(x=[1, 2], y=[10, 100]))
    a0, a1 = runner.ready().dispatch
    finish(runner, a0)
    released = runner.ready().dispatch
    assert {j.name for j in released} == {"B"}
    # key: (y index, A element, position in A's output), in today's ``["y","x"]`` order
    assert {j.state_key for j in released} == {
        (k, 0, j) for k in range(2) for j in range(3)
    }
    assert all(j.state_index is None for j in released)
    assert sorted(j.task.x * 1000 + j.task.y for j in released) == sorted(
        x * 1000 + y for x in (1, 2, 3) for y in (10, 100)
    )
    for job in released:
        finish(runner, job)
    finish(runner, a1)
    drain(runner)
    assert runner.done and not runner.failed
    node = runner.exec_graph["B"]
    first = {j.state_index for j in released}
    assert first == {0, 1, 2, 6, 7, 8}
    assert [j.state_index for j in node.tasks] == list(range(12))
    assert outputs(runner) == [10, 20, 30, 20, 40, 60, 100, 200, 300, 200, 400, 600]


def test_scalar_splitter_per_element(submitter):
    """A scalar splitter over two outputs of the same upstream is expanded per
    upstream element"""
    runner = runner_for(submitter, ScalarSame(x=[1, 2]))
    a0, a1 = runner.ready().dispatch
    finish(runner, a0)
    released = runner.ready().dispatch
    assert sorted((j.task.x, j.task.d) for j in released) == [(1, 10), (2, 20)]
    for job in released:
        finish(runner, job)
    finish(runner, a1)
    drain(runner)
    assert outputs(runner) == [11, 22, 22, 44]


def test_nested_segments_within_records(submitter):
    """Two levels (records, then segments; a third inner level is refused at
    construction, ``lazy.py:83``). Record 1's segments, their per-segment readers and
    record 1's gather all run while record 0 is still running"""
    runner = runner_for(submitter, Records(n=[2, 3]))
    a0, a1 = runner.ready().dispatch
    finish(runner, a1)
    for name in ("B", "C", "D"):
        released = runner.ready().dispatch
        assert {j.name for j in released} == {name}, name
        for job in released:
            finish(runner, job)
    assert not runner.done
    finish(runner, a0)
    drain(runner)
    assert runner.done and not runner.failed
    # record 0: segments 20, 21 -> +1 -> x2 -> 42 + 44; record 1: 30, 31, 32
    assert outputs(runner) == [42 + 44, 62 + 64 + 66]


def test_combine_after_partial_failure(submitter):
    """A failed record makes only its own gather unrunnable; the other record's gather
    runs, and a whole read is failed"""
    runner = runner_for(submitter, FailRecordGather(x=[1, 2, 3]))
    drain(runner)
    assert runner.done and runner.failed
    c = runner.exec_graph["C"]
    assert sorted(j.task.x for j in c.successful.values()) == [[1, 2, 3], [3, 6, 9]]
    b = runner.exec_graph["B"]
    assert [type(k).__name__ for k in b.unrunnable] == ["Block"]
    assert len(c.unrunnable) == 1


def test_empty_split_routes_per_element(any_worker, tmp_path):
    """The per-element empty split gives one list per element"""
    assert run_wf(EmptySplit(go=[True, False], x=3), any_worker, tmp_path) == [[6], []]
    assert run_wf(EmptySplit(go=[False, True], x=3), any_worker, tmp_path / "2") == [
        [],
        [6],
    ]


# ----------------------------------------------------------------------------------
# Release algebra


def test_zero_element_block_wakes_reader(submitter):
    """A block that expands to no element closes its group, which wakes the reader of
    the group although no element count changed"""
    runner = runner_for(submitter, EmptySplitReader(go=[True, False], x=3))
    p0, p1 = runner.ready().dispatch
    finish(runner, p0)
    (b,) = runner.ready().dispatch
    finish(runner, b)
    (c0,) = runner.ready().dispatch
    assert c0.name == "C" and c0.task.x == [6]
    finish(runner, c0)
    finish(runner, p1)
    (c1,) = runner.ready().dispatch
    assert c1.name == "C" and c1.task.x == []
    finish(runner, c1)
    assert runner.ready().dispatch == []
    assert runner.done
    assert outputs(runner) == [[6], []]


def test_reader_without_a_block_registers_its_first_group(submitter):
    """A reader of a combined partial node starts with no block and registers each
    group as it closes"""
    runner = runner_for(submitter, PerRecord(x=[1, 2]))
    a0, a1 = runner.ready().dispatch
    finish(runner, a0)
    for job in runner.ready().dispatch:
        finish(runner, job)
    (c0,) = runner.ready().dispatch
    assert c0.name == "C" and c0.task.x == [1, 2, 3]
    finish(runner, c0)
    finish(runner, a1)
    drain(runner)
    assert outputs(runner) == [6, 12]


def test_downstream_not_done_between_blocks(submitter):
    """A reader of a partial node is not done between the node's blocks"""
    runner = runner_for(submitter, Downstream(x=[1, 2]))
    a0, a1 = runner.ready().dispatch
    finish(runner, a0)
    drain(runner, keep=lambda j: j is a1)
    c = runner.exec_graph["C"]
    assert len(c.successful) == 3
    assert not c.done and not runner.done
    finish(runner, a1)
    drain(runner)
    assert runner.done
    assert outputs(runner) == [10, 20, 30, 20, 40, 60]


def test_last_block_runs_when_source_finishes_before_reader_is_visited(tmp_path):
    """Every element of B completes before C is first visited: C still expands B's
    last block before it is done"""
    with Submitter(worker="debug", cache_root=tmp_path) as sub:
        wf = Workflow.construct(Downstream(x=[1, 2]))
        graph = wf.execution_graph(submitter=sub)
        a, b, c = graph["A"], graph["B"], graph["C"]
        for job in a.get_runnable_tasks(graph):
            job.run()
        a.update_status()
        for job in b.get_runnable_tasks(graph):
            job.run()
        b.update_status()
        assert b.done
        released = c.get_runnable_tasks(graph)
        assert len(released) == 6
        for job in released:
            job.run()
        c.update_status()
        assert c.done


def test_failed_source_block_reaches_readers(submitter):
    """A failed block of a source registers a failed block in each reader, so a
    reader of every element is unrunnable and the readers are never sealed"""
    runner = runner_for(submitter, FailRecord(x=[1, 2]))
    drain(runner)
    assert runner.done and runner.failed
    b, c, e = (runner.exec_graph[n] for n in "BCE")
    assert len(b.successful) == 3
    assert [type(k).__name__ for k in b.unrunnable] == ["Block"]
    assert c.unrunnable and len(c.successful) == 3
    assert e.unrunnable == {None: [c]}
    assert not b.sealed and not c.sealed
    assert all(j.state_index is None for j in b.tasks)
    with pytest.raises(RuntimeError, match="not sealed"):
        b.read_value(lambda job: None, None)


def test_barrier_reader_of_never_sealing_upstream(submitter):
    """A barrier reader of a partial node with a failed block is unrunnable as a whole,
    naming the partial node"""
    runner = runner_for(submitter, FailRecordReader(x=[1, 2]))
    drain(runner)
    assert runner.done and runner.failed
    b, c = runner.exec_graph["B"], runner.exec_graph["C"]
    assert c.mode == "barrier"
    assert c.unrunnable == {None: [b]}


def test_expansion_error_is_reported(any_worker, tmp_path):
    """Unequal lengths under a scalar splitter error that block only; the workflow
    raises with the expansion error"""
    with pytest.raises(RuntimeError, match=r"B\[block") as exc_info:
        run_wf(UnevenZip(x=[1, 2, 3]), any_worker, tmp_path)
    assert "same length" in str(exc_info.value)


def test_expansion_error_entry(submitter):
    runner = runner_for(submitter, UnevenZip(x=[1, 2, 3]))
    drain(runner)
    assert runner.done and runner.failed
    (entry,) = runner.entries
    assert entry.phase == "expansion"
    assert entry.job_name == "B"
    assert entry.state_index is None and entry.state_key is None
    assert entry.block == (1,)
    b = runner.exec_graph["B"]
    assert len(b.successful) == 4


def test_out_of_order_blocks_keep_keys(submitter):
    """Completing upstream element 1 before element 0 assigns element 1's keys first;
    no key changes, and the flat order is today's"""
    runner = runner_for(submitter, XOuter(x=[1, 2], y=[10, 100]))
    a0, a1 = runner.ready().dispatch
    finish(runner, a1)
    first = runner.ready().dispatch
    keys = {id(j): j.state_key for j in first}
    assert set(keys.values()) == {(1, j, k) for j in range(3) for k in range(2)}
    for job in first:
        finish(runner, job)
    finish(runner, a0)
    drain(runner)
    assert {id(j): j.state_key for j in first} == keys
    assert sorted(j.state_index for j in first) == list(range(6, 12))
    assert outputs(runner) == [10, 100, 20, 200, 30, 300, 20, 200, 40, 400, 60, 600]


def test_reads_of_an_unsealed_upstream(submitter):
    """An element read is released per element, a group read when its group closes,
    and a whole read only once the upstream is sealed"""
    runner = runner_for(submitter, PerRecord(x=[1, 2]))
    a0, a1 = runner.ready().dispatch
    finish(runner, a0)
    b_jobs = runner.ready().dispatch  # element reads of A[0]
    assert len(b_jobs) == 3
    b = runner.exec_graph["B"]
    with pytest.raises(RuntimeError, match="not sealed"):
        b.read_value(lambda job: None, None)  # whole read
    for job in b_jobs:
        finish(runner, job)
    (c0,) = runner.ready().dispatch  # group read
    assert c0.task.x == [1, 2, 3]
    finish(runner, c0)
    finish(runner, a1)
    drain(runner)
    assert b.sealed
    assert b.read_value(lambda job: job.task.x, None) == [[1, 2, 3], [2, 4, 6]]


def test_stuck_names_pending_block(submitter):
    runner = runner_for(submitter, YOuter(x=[1, 2], y=[10]))
    runner.ready()  # A's jobs handed out, never completed
    runner.ready()  # B starts, with a pending block per A element
    diagnosis = runner.stuck()
    assert "pending blocks" in diagnosis
    assert "B" in diagnosis


# ----------------------------------------------------------------------------------
# Order and identity: today's results are kept wherever they are correct


# workflow, inputs, output
UNCHANGED = {
    "y-outer": (
        YOuter,
        dict(x=[1, 2], y=[10, 100]),
        [10, 20, 30, 20, 40, 60, 100, 200, 300, 200, 400, 600],
    ),
    "x-outer": (
        XOuter,
        dict(x=[1, 2], y=[10, 100]),
        [10, 100, 20, 200, 30, 300, 20, 200, 40, 400, 60, 600],
    ),
    "y-outer-combine-x": (
        YOuterCombX,
        dict(x=[1, 2], y=[10, 100]),
        [[10, 20, 30], [100, 200, 300], [20, 40, 60], [200, 400, 600]],
    ),
    "y-outer-combine-y": (
        YOuterCombY,
        dict(x=[1, 2], y=[10, 100]),
        [[10, 100], [20, 200], [30, 300], [20, 200], [40, 400], [60, 600]],
    ),
    "x-outer-combine-y": (
        XOuterCombY,
        dict(x=[1, 2], y=[10, 100]),
        [[10, 100], [20, 200], [30, 300], [20, 200], [40, 400], [60, 600]],
    ),
    "d-major": (
        MixedD,
        dict(x=[1, 2], d=[1000, 2000]),
        [1001, 1002, 1003, 1002, 1004, 1006, 2001, 2002, 2003, 2002, 2004, 2006],
    ),
    "combine-x": (CombX, dict(x=[1, 2]), [[1, 2, 3], [2, 4, 6]]),
    "downstream": (Downstream, dict(x=[1, 2]), [10, 20, 30, 20, 40, 60]),
    "downstream-combine-inner": (DownCombBx, dict(x=[1, 2]), [[1, 2, 3], [2, 4, 6]]),
    "downstream-combine-source": (
        DownCombAx,
        dict(x=[1, 2]),
        [[1], [2], [3], [2], [4], [6]],
    ),
    "sibling": (
        Sibling,
        dict(x=[1, 2]),
        [
            b1 + b2
            for b1 in (1, 2, 3, 2, 4, 6)
            for b2 in (1000, 2000, 3000, 2000, 4000, 6000)
        ],
    ),
    "upstream-combined-all": (UpCombAll, dict(x=[1, 2, 3]), [1, 2, 3]),
    "unsplit-source": (Unsplit, dict(n=3), [0, 10, 20]),
    "scalar-same-source": (ScalarSame, dict(x=[1, 2]), [11, 22, 22, 44]),
    "zip-partials": (ZipPartials, dict(x=[1, 2]), [1001, 2002, 3003, 2002, 4004, 6006]),
}


@pytest.mark.parametrize("case", UNCHANGED)
def test_partial_order_matches_full_state(case, tmp_path):
    """Elements, groups and values are today's for every case that is correct today"""
    wf, kwargs, expected = UNCHANGED[case]
    assert run_wf(wf(**kwargs), "debug", tmp_path) == expected


CHECKSUM_INPUTS = {
    # node, the fields compared, today's inputs of each element in today's order
    "y-outer": (
        "B",
        ("x", "y"),
        [(x, y) for y in (10, 100) for a in (1, 2) for x in (a, 2 * a, 3 * a)],
    ),
    "d-major": (
        "B",
        ("x", "d"),
        [(x, d) for d in (1000, 2000) for a in (1, 2) for x in (a, 2 * a, 3 * a)],
    ),
    "sibling": (
        "C",
        ("x", "d"),
        [
            (b1, b2)
            for b1 in (1, 2, 3, 2, 4, 6)
            for b2 in (1000, 2000, 3000, 2000, 4000, 6000)
        ],
    ),
    "scalar-same-source": ("B", ("x", "d"), [(1, 10), (2, 20), (2, 20), (4, 40)]),
}


@pytest.mark.parametrize("case", CHECKSUM_INPUTS)
def test_partial_checksums_match_full_state(case, tmp_path):
    """Each element resolves to the inputs it resolves to today, in today's order, so it
    has the checksum a full-state run gives it, so the two share their cache"""
    wf, kwargs, _ = UNCHANGED[case]
    name, fields, expected = CHECKSUM_INPUTS[case]
    with Submitter(worker="debug", cache_root=tmp_path) as sub:
        runner = runner_for(sub, wf(**kwargs))
        drain(runner)
        node = runner.exec_graph[name]
        assert [
            tuple(getattr(j.task, f) for f in fields) for j in node.tasks
        ] == expected
        assert [j.state_index for j in node.tasks] == list(range(len(expected)))


@pytest.mark.parametrize("case", UNCHANGED)
def test_partial_cases_any_worker(case, any_worker, tmp_path):
    wf, kwargs, expected = UNCHANGED[case]
    assert run_wf(wf(**kwargs), any_worker, tmp_path) == expected


# ----------------------------------------------------------------------------------
# Wrong today: corrected (#945 lists them; checksums change only here)


CORRECTED = {
    "ragged": (Ragged, dict(n=[1, 3]), [11, 31, 32, 33]),
    "ragged-combined": (RaggedComb, dict(n=[1, 3]), [[11], [31, 32, 33]]),
    "combined-source": (UpComb, dict(x=[1, 2], y=[10, 100]), [10, 100, 20, 200]),
    "mixed-scalar-and-list": (MixedAny, dict(x=[1, 2, 3]), [1, 2, 2, 3, 6]),
    "reader-combines-static-field": (
        StaticD,
        dict(x=[1, 2], d=[100, 200]),
        [[101, 201], [102, 202], [103, 203], [102, 202], [104, 204], [106, 206]],
    ),
    "empty-split": (EmptySplit, dict(go=[True, False], x=3), [[6], []]),
    "combine-inner-and-source": (CombBoth, dict(x=[1, 2]), [1, 2, 3, 2, 4, 6]),
}


@pytest.mark.parametrize("case", CORRECTED)
def test_wrong_today_corrected(case, any_worker, tmp_path):
    wf, kwargs, expected = CORRECTED[case]
    assert run_wf(wf(**kwargs), any_worker, tmp_path) == expected


def test_ragged_inner_split(submitter):
    runner = runner_for(submitter, Ragged(n=[1, 3]))
    drain(runner)
    b = runner.exec_graph["B"]
    assert [j.state_key for j in b.tasks] == [(0, 0), (1, 0), (1, 1), (1, 2)]
    assert [j.state_index for j in b.tasks] == [0, 1, 2, 3]
    assert outputs(runner) == [11, 31, 32, 33]


def test_scalar_upstream_is_one_element_block(submitter):
    """A non-sequence upstream value is a block of one element, as today"""
    runner = runner_for(submitter, BadInput(xs=[0, 2]))
    drain(runner)
    b = runner.exec_graph["B"]
    assert [j.state_key for j in b.tasks] == [(0, 0), (1, 0)]
    assert outputs(runner) == [1, 3]


# ----------------------------------------------------------------------------------
# Combiners and barrier shapes


def test_combine_source_without_inner_on_node_raises(any_worker, tmp_path):
    """Combining the block axis without its inner input on the node itself is a
    ``PydraStateError``, reported as a resolution error"""
    with pytest.raises(RuntimeError, match="PydraStateError|combining"):
        run_wf(CombAOnNode(x=[1, 2]), any_worker, tmp_path)


@python.define
def LL(x: int) -> list[list[int]]:
    return [[x, x + 1], [x + 2, x + 3]]


@python.define
def AnyId(x: ty.Any) -> ty.Any:
    return x


@workflow.define
def UserNdim(x: list[int]):
    a = workflow.add(LL().split("x", x=x), name="A")
    b = workflow.add(AnyId().split("x", x=a.out, container_ndim={"x": 2}), name="B")
    return b.out


@python.define
def RaggedLL(x: int) -> list[list[int]]:
    return [[x], [x + 1, x + 2]] if x == 1 else [[x, x + 1], [x + 2, x + 3]]


@workflow.define
def RaggedNdim(x: list[int]):
    a = workflow.add(RaggedLL().split("x", x=x), name="A")
    b = workflow.add(AnyId().split("x", x=a.out, container_ndim={"x": 2}), name="B")
    return b.out


def test_barrier_ragged_container_ndim_drops_nothing(tmp_path):
    """A barrier inner split of container dimension 2 over upstream values whose
    nested lists differ in length runs every item"""
    assert run_wf(RaggedNdim(x=[1, 2]), "debug", tmp_path) == [1, 2, 3, 2, 3, 4, 5]


@workflow.define
def AmbigComb(x: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b1 = workflow.add(Mul(y=1).split("x", x=a.out), name="B1")
    b2 = workflow.add(Mul(y=1000).split("x", x=a.out), name="B2")
    c = workflow.add(Add(x=b1.out, d=b2.out).combine("A.x"), name="C")
    return c.out


# the outputs for shapes 2-4
BARRIER_VALUES = {
    2: [1001, 2002, 3003, 2002, 4004, 6006],
    3: [1, 2, 3, 4, 2, 3, 4, 5],
    4: [[1], [2], [3], [2], [4], [6]],
}


BARRIER_SHAPES = {
    # shape: (workflow, the barrier node, its output, or the error its entry names)
    1: (ZipStatic(x=[1, 2], y=[1, 2, 3, 4, 5, 6]), "B", "do not have same shape"),
    3: (UserNdim(x=[1, 2]), "B", BARRIER_VALUES[3]),
    4: (DownCombAx(x=[1, 2]), "C", BARRIER_VALUES[4]),
}


@pytest.mark.parametrize("shape", sorted(BARRIER_SHAPES))
def test_barrier_shape_waits(shape, submitter):
    """Each barrier shape waits for every upstream node: holding A's last
    element back, the node has no job; then it gives today's output or error, recorded
    as an entry rather than raised out of ``ready()``"""
    task, name, expected = BARRIER_SHAPES[shape]
    runner = runner_for(submitter, task)
    jobs = runner.ready().dispatch
    held = [j for j in jobs if j.name == "A"][-1]
    while jobs:
        for job in jobs:
            if job is not held:
                finish(runner, job)
        jobs = runner.ready().dispatch
    node = runner.exec_graph[name]
    assert node.mode == "barrier"
    assert not node.started and not node.queued and not node.successful
    finish(runner, held)
    drain(runner)
    assert runner.done
    if isinstance(expected, str):
        assert runner.failed
        assert any(
            e.job_name == name and expected in e.message + e.traceback
            for e in runner.entries
        ), runner.entries
    else:
        assert not runner.failed and outputs(runner) == expected


def test_barrier_shape_errors_unchanged(tmp_path):
    with pytest.raises(Exception, match="do not have same shape"):
        run_wf(ZipStatic(x=[1, 2], y=[1, 2, 3, 4, 5, 6]), "debug", tmp_path / "1")


def test_reader_of_the_inner_source_reads_its_element(submitter):
    """Shape 5: ``d`` reads ``SumL(A)``, which inherits the inner source ``A``, at each
    item's element of ``A``"""
    runner = runner_for(submitter, SameSrc(x=[1, 2]))
    drain(runner)
    assert runner.done and not runner.failed
    assert outputs(runner) == [7, 8, 9, 14, 16, 18]


def test_two_inner_splits_over_one_source_without_a_splitter_are_refused():
    """Shape 6: ``B1`` and ``B2`` each split ``A``'s items, so they share ``A`` and add
    an axis each; reading both needs a splitter that says how"""
    with pytest.raises(PydraStateError, match="'B1' and 'B2', which share the split"):
        Workflow.construct(AmbigComb(x=[1, 2]))


def test_barrier_reader_of_ragged_partial_node_raises(submitter):
    """A barrier reader of a ragged partial node is a ``PydraStateError``, recorded
    as a resolution entry for the whole node rather than raised out of ``ready()``"""
    runner = runner_for(submitter, RaggedDownCombAx(n=[1, 3]))
    drain(runner)
    assert runner.done and runner.failed
    c = runner.exec_graph["C"]
    assert isinstance(c.errored[None], PydraStateError)
    (entry,) = runner.entries
    assert entry.phase == "resolution" and entry.job_name == "C"
    assert entry.state_index is None and entry.state_key is None


# ----------------------------------------------------------------------------------
# Labels and workers


def test_error_names_use_the_key(any_worker, tmp_path):
    """On a partial node an error names the element by its key, whatever the timing"""
    with pytest.raises(
        RuntimeError, match=r"Job 'B\[1,0\]', inputs could not be resolved"
    ):
        run_wf(BadInput(xs=[0, 1, 2, 3]), any_worker, tmp_path)


def test_entry_of_partial_node_carries_key(submitter):
    runner = runner_for(submitter, BadInput(xs=[0, 1, 2]))
    drain(runner)
    (entry,) = runner.entries
    assert (entry.job_name, entry.state_index, entry.state_key, entry.phase) == (
        "B",
        None,
        (1, 0),
        "resolution",
    )


def test_slurm_array_eligible_partial():
    from pydra.workers.slurm import Worker as SlurmWorker

    worker = SlurmWorker.__new__(SlurmWorker)
    worker.max_array_size = 10
    worker.sbatch_args = ""

    class FakeJob:
        def __init__(self, state_index, state_key):
            self.state_index = state_index
            self.state_key = state_key

    assert worker._array_eligible(FakeJob(None, (0, 1)))
    assert worker._array_eligible(FakeJob(3, None))
    assert not worker._array_eligible(FakeJob(None, None))


# ----------------------------------------------------------------------------------
# plan(), upstream(), entries and the ready() fixpoint


def _plan(runner):
    return {n.path: n for n in runner.plan().nodes}


def _live_tables(node):
    return (dict(node._tasks or {}), dict(node.blocked or {}), dict(node.queued))


def test_plan_counts_the_elements_of_expanded_blocks(submitter):
    """A partial node's plan counts the elements of the blocks whose upstream elements
    the runner has accepted, including blocks ``ready`` has not expanded yet, and
    leaves the live node's tables alone"""
    runner = runner_for(submitter, Records(n=[2, 3]))
    a0, a1 = runner.ready().dispatch
    b = _plan(runner)["B"]
    assert (b.elements, b.known_elements, b.state) == (None, 0, "deferred")
    finish(runner, a1)  # no ready() since: the live node has not expanded the block
    live = runner.exec_graph.node("B")
    before = _live_tables(live)
    b = _plan(runner)["B"]
    assert (b.elements, b.known_elements, b.state) == (None, 3, "pending")
    assert _live_tables(live) == before
    released = runner.ready().dispatch
    assert sorted(j.task.x for j in released) == [30, 31, 32]
    finish(runner, a0)
    b = _plan(runner)["B"]
    assert (b.elements, b.known_elements) == (5, 5)  # every block is expanded
    for job in released:
        finish(runner, job)
    drain(runner)
    assert runner.done and not runner.failed and outputs(runner) == [86, 192]


def test_planned_partial_run_equals_unplanned(tmp_path):
    def run(plan_each_round):
        with Submitter(
            worker="debug", cache_root=tmp_path / str(plan_each_round)
        ) as sub:
            runner = runner_for(sub, Records(n=[2, 3]))
            seen = []
            while True:
                if plan_each_round:
                    runner.plan()
                jobs = runner.ready().dispatch
                if not jobs:
                    break
                for job in reversed(jobs):  # complete later elements first
                    seen.append((job.name, job.state_key or job.state_index))
                    finish(runner, job)
                    if plan_each_round:
                        runner.plan()
            return seen, outputs(runner), runner.failed

    planned = run(True)
    assert planned == run(False)
    assert len(planned[0]) == 2 + 5 + 5 + 2


def test_upstream_names_the_source_element_of_a_block(submitter):
    runner = runner_for(submitter, Records(n=[2, 3]))
    a0, a1 = runner.ready().dispatch
    finish(runner, a1)
    released = runner.ready().dispatch
    assert {j.name for j in released} == {"B"}
    for job in released:
        assert runner.upstream(job) == {"x": [(a1, 1)]}


def test_partial_bookkeeping_is_progress_for_the_ready_fixpoint(submitter):
    """A partial node registers blocks, closes groups and seals without changing its
    tables (each bumps ``version``), so ``_progress`` must see the version and the
    seal"""
    runner = runner_for(submitter, Records(n=[2, 3]))
    runner.ready()
    assert runner.ready().dispatch == []  # B starts
    live = runner.exec_graph.node("B")
    assert live.is_partial
    before, tables = runner._progress(), _live_tables(live)
    live._partial.version += 1  # what registering a block or closing a group does
    assert _live_tables(live) == tables
    assert runner._progress() != before
    before = runner._progress()
    live._partial.is_sealed = True
    assert runner._progress() != before


def test_partial_entries_name_the_key(submitter):
    runner = runner_for(submitter, Records(n=[2, 3]))
    a0, a1 = runner.ready().dispatch
    finish(runner, a0)
    finish(runner, a1)
    b = runner.ready().dispatch
    victim = next(j for j in b if j.state_key is not None)
    runner.complete(victim, Failed(ValueError("segment failed")))
    for job in b:
        if job is not victim:
            finish(runner, job)
    drain(runner)
    (entry,) = [e for e in runner.entries if e.job_name == "B"]
    assert entry.state_key == victim.state_key and entry.phase == "run"
    assert entry.state_index is None


# ----------------------------------------------------------------------------------
# Early-release guards: groups that span blocks, whole reads, failed blocks


@workflow.define
def AllComb(x: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b = workflow.add(Ident().split("x", x=a.out), name="B")
    c = workflow.add(Ident(x=b.out).combine(["B.x", "A.x"]), name="C")
    d = workflow.add(SumL(x=c.out), name="D")
    return d.out


@workflow.define
def GroupByY(x: list[int], y: list[int]):
    a = workflow.add(FailOn2().split("x", x=x), name="A")
    b = workflow.add(
        Mul().split(["x", "y"], x=a.out, y=y).combine(["x", "A.x"]), name="B"
    )
    c = workflow.add(SumL(x=b.out), name="C")
    return c.out


@workflow.define
def GroupByYOk(x: list[int], y: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b = workflow.add(
        Mul().split(["x", "y"], x=a.out, y=y).combine(["x", "A.x"]), name="B"
    )
    c = workflow.add(SumL(x=b.out), name="C")
    return c.out


def _drain_holding(runner, keep):
    """Drain, holding back the jobs ``keep`` selects; return the names dispatched"""
    seen, held = [], []
    jobs = runner.ready().dispatch
    while jobs:
        for job in jobs:
            seen.append(job.name)
            if keep(job):
                held.append(job)
            else:
                finish(runner, job)
        jobs = runner.ready().dispatch
    return seen, held


def test_group_spanning_blocks_waits_for_every_block(submitter):
    """B groups by y across every block of A, so C's read of a group waits for all of
    A's elements, not only those whose blocks are expanded"""
    runner = runner_for(submitter, GroupByYOk(x=[1, 2, 3], y=[10, 100]))
    seen, held = _drain_holding(runner, lambda j: j.name == "A" and j.state_index == 1)
    assert "B" in seen and "C" not in seen
    (a1,) = held
    finish(runner, a1)
    drain(runner)
    assert runner.done and not runner.failed
    assert outputs(runner) == [360, 3600]


def test_whole_read_waits_for_the_seal(submitter):
    """D reads all of C, which combines every element: it waits for the seal"""
    runner = runner_for(submitter, AllComb(x=[1, 2, 3]))
    seen, held = _drain_holding(runner, lambda j: j.name == "A" and j.state_index != 0)
    assert "B" in seen and "D" not in seen and not runner.failed
    for job in held:
        finish(runner, job)
    drain(runner)
    assert runner.done and not runner.failed
    assert outputs(runner) == 6 * (1 + 2 + 3)


def test_group_with_a_failed_block_is_unrunnable(submitter):
    """A[1] fails, so every group of B (by y) misses its members: C never runs, and
    each of C's two elements is reported unrunnable exactly once"""
    runner = runner_for(submitter, GroupByY(x=[1, 2, 3], y=[10, 100]))
    reported = []
    jobs = runner.ready().dispatch
    dispatched = []
    while True:
        dispatched += [j.name for j in jobs]
        for job in jobs:
            finish(runner, job)
        rnd = runner.ready()
        reported += [(u.node, u.index) for u in rnd.unrunnable]
        jobs = rnd.dispatch
        if not jobs and not rnd.unrunnable and not rnd.settled:
            break
    assert runner.done and runner.failed
    assert "C" not in dispatched
    of_c = [i for n, i in reported if n == "C"]
    assert len(of_c) == 2 and set(of_c) == {(0,), (1,)}, of_c


@workflow.define
def PerElement(x: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b = workflow.add(Inc().split("x", x=a.out), name="B")
    c = workflow.add(Inc().split("x", x=a.out).combine("x"), name="C")
    d = workflow.add(SumL(x=c.out), name="D")
    return d.out


def test_expand_ready_visits_only_changed_blocks(submitter, monkeypatch):
    """With one upstream element completing per round (an async pool), each pending
    block is visited when it is registered and when its source element finishes, not
    on every round: the visits grow linearly, not quadratically"""
    from pydra.engine import partial

    visits = []
    candidates = partial.PartialExpansion._candidates

    def counted(self):
        found = candidates(self)
        visits.append(len(found))
        return found

    monkeypatch.setattr(partial.PartialExpansion, "_candidates", counted)
    n = 60
    runner = runner_for(submitter, PerElement(x=list(range(n))))
    held = []
    while True:
        jobs = runner.ready().dispatch
        held += [j for j in jobs if j.name == "A"]
        others = [j for j in jobs if j.name != "A"]
        batch, held = held[:1], held[1:]
        if not (batch or others):
            break
        for job in batch + others:
            finish(runner, job)
    assert runner.done and not runner.failed
    # B and C, n blocks each: a visit at registration (first pass), one when the
    # block's A element finishes, and a few more for their D/group closures; visiting
    # every pending block on every round would be about n * n
    assert sum(visits) <= 6 * n, sum(visits)


# ----------------------------------------------------------------------------------
# Keyed zip: a scalar splitter over upstream states pairs elements by state key


@python.define
def Items(r: int) -> list[int]:
    return [10 * r + i for i in range(r % 10)]


@python.define
def Side(r: int) -> int:
    return 1000 * r


@python.define
def Shifted(xs: list[int], s: int) -> list[int]:
    return [x + s for x in xs]


@python.define
def AddSum(x: int, xs: list[int]) -> int:
    return x + sum(xs)


@python.define
def Add3(x: int, d: int, y: int) -> int:
    return x + d + y


FAILING = 31  # the one item ``FailOn`` raises on: a middle item of the record r=3


@python.define
def FailOn(x: int) -> int:
    if x == FAILING:
        raise ValueError(f"item {x} failed")
    return x


@python.define(outputs=["a", "b"])
def TwoItems(r: int) -> tuple[list[int], list[int]]:
    items = [10 * r + i for i in range(r % 10)]
    return items, [-v for v in items]


# records whose items are of equal (rect) and unequal (ragged) length: Items(r) has
# r % 10 items
DATA = {"rect": [3, 13], "ragged": [2, 3]}


def _items(r):
    return [10 * r + i for i in range(r % 10)]


def _elements(rows):
    """Each item of each record by its element key ``(record, item)``"""
    return {(k, i): v for k, r in enumerate(rows) for i, v in enumerate(_items(r))}


def _keyed(reader, name, extra=None):
    """A workflow of records ``R``, their items ``A`` and per-record ``S``, two element
    nodes ``B`` (v + 1) and ``E`` (2v), the per-record gather ``G`` of ``E``, the nodes
    ``extra`` adds, and ``Z = reader(nodes)``"""

    def construct(r: list[int]):
        rec = workflow.add(Ident().split("x", x=r), name="R")
        a = workflow.add(Items(r=rec.out), name="A")
        nodes = dict(
            rec=rec,
            a=a,
            s=workflow.add(Side(r=rec.out), name="S"),
            b=workflow.add(Inc().split("x", x=a.out), name="B"),
            e=workflow.add(Double().split("x", x=a.out), name="E"),
            g=workflow.add(Double().split("x", x=a.out).combine("x"), name="G"),
        )
        nodes.update((extra or (lambda **_: {}))(**nodes))
        z = workflow.add(reader(**nodes), name="Z")
        return z.out

    return workflow.define(construct, name=name, outputs=["out"])


def _z(runner):
    """Each run ``Z`` element's value by key"""
    z = runner.exec_graph["Z"]
    return {
        k: runner.store.read_result(j).outputs.out
        for k, j in z._tasks.items()
        if j is not None and k in z.successful
    }


def _reads(runner, job):
    return {p: [(j.name, i) for j, i in f] for p, f in runner.upstream(job).items()}


def _drive(runner):
    """Drain, recording what each ``Z`` job read at hand-out"""
    reads = {}
    while True:
        jobs = runner.ready().dispatch
        if not jobs:
            return reads
        for job in jobs:
            if job.name == "Z":
                reads[job.state_key] = _reads(runner, job)
            finish(runner, job)


SiblingZip = _keyed(
    lambda b, e, **_: Add(x=b.out, d=e.out).split(("_B", "_E")), "SiblingZip"
)


@pytest.mark.parametrize("data", DATA)
def test_zip_partial_siblings_pairs_by_key(data, submitter):
    """``("_B", "_E")`` over two element nodes of one split: one element per item, each
    reading the same item of both"""
    runner = runner_for(submitter, SiblingZip(r=DATA[data]))
    reads = _drive(runner)
    assert runner.done and not runner.failed
    assert runner.exec_graph["Z"].mode == "partial"
    expected = _elements(DATA[data])
    assert list(runner.exec_graph["Z"]._tasks) == list(expected)
    assert _z(runner) == {k: 3 * v + 1 for k, v in expected.items()}
    assert reads == {k: {"x": [("B", k)], "d": [("E", k)]} for k in expected}


def _forced_barrier(monkeypatch, name):
    from pydra.engine import runner as runner_mod

    classify = runner_mod.classify
    monkeypatch.setattr(
        runner_mod,
        "classify",
        lambda ex: ("barrier", None) if ex.name == name else classify(ex),
    )


def _jobs(task, path):
    with Submitter(worker="debug", cache_root=path) as sub:
        runner = runner_for(sub, task)
        drain(runner)
        assert runner.done and not runner.failed
        c = runner.exec_graph["C"]
        jobs = sorted(c.tasks, key=lambda j: j.state_index)
        return (
            c.mode,
            [(j.state_index, j.checksum, j.task.x, j.task.d) for j in jobs],
            outputs(runner),
        )


def test_zip_partials_equals_barrier_output(tmp_path, monkeypatch):
    """Barrier shape 2 on rectangular data, now partial, keeps the elements, order,
    values and checksums the barrier gives"""
    mode, partial_jobs, values = _jobs(ZipPartials(x=[1, 2]), tmp_path / "p")
    assert mode == "partial" and values == BARRIER_VALUES[2]
    _forced_barrier(monkeypatch, "C")
    barrier = _jobs(ZipPartials(x=[1, 2]), tmp_path / "b")
    assert barrier == ("barrier", partial_jobs, values)
    assert [j[0] for j in partial_jobs] == list(range(6))


def test_zip_partials_released_per_element(submitter):
    """Holding A's last element back, ``C``'s elements of A's first are released"""
    runner = runner_for(submitter, ZipPartials(x=[1, 2]))
    jobs = runner.ready().dispatch
    held = by_name(jobs, "A")[-1]
    released = []
    while jobs:
        for job in jobs:
            if job is not held:
                released.append((job.name, job.state_key))
                finish(runner, job)
        jobs = runner.ready().dispatch
    assert [k for n, k in released if n == "C"] == [(0, 0), (0, 1), (0, 2)]
    finish(runner, held)
    drain(runner)
    assert runner.done and outputs(runner) == BARRIER_VALUES[2]


ElemSide = _keyed(
    lambda e, s, **_: Add(x=e.out, d=s.out).split(("_E", "_S")), "ElemSide"
)
SideElem = _keyed(
    lambda e, s, **_: Add(x=e.out, d=s.out).split(("_S", "_E")), "SideElem"
)


@pytest.mark.parametrize("data", DATA)
@pytest.mark.parametrize("wf", [ElemSide, SideElem], ids=["E-S", "S-E"])
def test_zip_element_with_record_node(wf, data, submitter):
    """An element node zipped with a per-record node: each element reads its record's
    value, whichever operand is written first"""
    rows = DATA[data]
    runner = runner_for(submitter, wf(r=rows))
    reads = _drive(runner)
    assert runner.done and not runner.failed
    expected = _elements(rows)
    assert _z(runner) == {
        (k, i): 2 * v + 1000 * rows[k] for (k, i), v in expected.items()
    }
    assert reads == {
        (k, i): {"x": [("E", (k, i))], "d": [("S", k)]} for k, i in expected
    }


GatherSide = _keyed(
    lambda g, s, **_: Shifted(xs=g.out, s=s.out).split(("_G", "_S")), "GatherSide"
)


@pytest.mark.parametrize("data", DATA)
def test_zip_gather_with_record_node(data, submitter):
    """A per-record gather zipped with a per-record node: one element per record"""
    rows = DATA[data]
    runner = runner_for(submitter, GatherSide(r=rows))
    reads = _drive(runner)
    assert runner.done and not runner.failed
    assert _z(runner) == {
        (k,): [2 * v + 1000 * r for v in _items(r)] for k, r in enumerate(rows)
    }
    assert {k: r["s"] for k, r in reads.items()} == {(k,): [("S", k)] for k in range(2)}


ElemGather = _keyed(
    lambda e, g, **_: AddSum(x=e.out, xs=g.out).split(("_E", "_G")), "ElemGather"
)


@pytest.mark.parametrize("data", DATA)
def test_zip_element_with_its_gather(data, submitter):
    """An element zipped with the gather of its record reads that record's group"""
    rows = DATA[data]
    runner = runner_for(submitter, ElemGather(r=rows))
    reads = _drive(runner)
    assert runner.done and not runner.failed
    expected = _elements(rows)
    total = {k: sum(2 * v for v in _items(r)) for k, r in enumerate(rows)}
    assert _z(runner) == {(k, i): 2 * v + total[k] for (k, i), v in expected.items()}
    assert set(reads) == set(expected)


def _failing_key(rows):
    (key,) = [k for k, v in _elements(rows).items() if v == FAILING]
    return key


ElemFailed = _keyed(
    lambda e, f, **_: Add(x=e.out, d=f.out).split(("_E", "_F")),
    "ElemFailed",
    extra=lambda a, **_: {"f": workflow.add(FailOn().split("x", x=a.out), name="F")},
)


def _unrunnable_of(runner, name):
    rounds, found = 0, []
    while rounds < 64:
        rounds += 1
        rnd = runner.ready()
        found += [u.index for u in rnd.unrunnable if u.node == name]
        for job in rnd.dispatch:
            finish(runner, job)
        if not (rnd.dispatch or rnd.unrunnable or rnd.settled):
            return found
    raise AssertionError("the run did not end")


@pytest.mark.parametrize("data", DATA)
def test_aligned_failed_element_fails_only_its_reader(data, submitter):
    """One ``F`` element raises: only the ``Z`` element paired with it is unrunnable"""
    rows = DATA[data]
    runner = runner_for(submitter, ElemFailed(r=rows))
    unrunnable = _unrunnable_of(runner, "Z")
    assert runner.done and runner.failed and runner.stuck() is None
    bad = _failing_key(rows)
    assert unrunnable == [bad]
    expected = _elements(rows)
    ran = {k: v for k, v in _z(runner).items()}
    assert ran == {k: 3 * v for k, v in expected.items() if k != bad}


@python.define
def OddOnly(x: int) -> int:
    return Absent(cause="even", source="OddOnly") if x % 2 == 0 else x


@python.define(inputs={"d": python.arg(type=int, absent="accept")})
def AddOrMark(x: int, d) -> int:
    return -x if isinstance(d, Absent) else x + d


@python.define
def Flag(on: bool) -> bool:
    return on


ABSENT_W = {
    # how ``W`` is absent: (its nodes, whether a ``W`` element is absent, the cause)
    "element": (
        lambda a, **_: {"w": workflow.add(OddOnly().split("x", x=a.out), name="W")},
        lambda v: v % 2 == 0,
        "even",
    ),
    "gated": (
        lambda a, **_: {
            "w": workflow.add(
                Double().split("x", x=a.out),
                name="W",
                when=workflow.add(Flag(on=False), name="F").out,
            )
        },
        lambda v: True,
        "not-routed",
    ),
}


@pytest.mark.parametrize("reader", [Add, AddOrMark], ids=["default", "accept"])
@pytest.mark.parametrize("how", ABSENT_W)
def test_aligned_absent_element_follows_absent_mode(how, reader, submitter):
    """An absent element of an aligned upstream reaches the element paired with it: a
    default reader is absent with its cause, an ``absent="accept"`` reader runs on it"""
    extra, absent, cause = ABSENT_W[how]
    rows = DATA["ragged"]
    wf = _keyed(
        lambda e, w, **_: reader(x=e.out, d=w.out).split(("_E", "_W")),
        "AbsentAligned",
        extra=extra,
    )
    runner = runner_for(submitter, wf(r=rows))
    reads = _drive(runner)
    assert runner.done and not runner.failed
    expected = _elements(rows)
    ran = [k for k, v in expected.items() if reader is AddOrMark or not absent(v)]
    assert reads == {k: {"x": [("E", k)], "d": [("W", k)]} for k in ran}
    if reader is AddOrMark:
        assert _z(runner) == {
            k: -2 * v if absent(v) else 3 * v for k, v in expected.items()
        }
    else:
        out = submitter(wf(r=rows)).outputs.out
        assert [o.cause if isinstance(o, Absent) else o for o in out] == [
            cause if absent(v) else 3 * v for v in expected.values()
        ]


def _tied(splitter):
    """``E`` multiplies the two lists of each ``U`` element and ``W`` zips them, so
    ``W`` holds their two axes as one; ``Z`` zips ``E`` and ``W`` with ``splitter``"""

    @workflow.define
    def Tied(x: list[int]):
        u = workflow.add(Two().split("x", x=x), name="U")
        e = workflow.add(Add().split(["x", "d"], x=u.a, d=u.b), name="E")
        w = workflow.add(Add().split(("x", "d"), x=u.a, d=u.b), name="W")
        z = workflow.add(Add(x=e.out, d=w.out).split(splitter), name="Z")
        return z.out

    return Tied


@pytest.mark.parametrize("splitter", [("_E", "_W"), ("_W", "_E")], ids=str)
def test_zip_over_tied_axes_stays_barrier(splitter, tmp_path, monkeypatch):
    """An operand that zips two lists holds them as one axis, so neither ``E`` nor
    ``W`` holds the other's axes: in either operand order the zip stays a barrier and
    keeps today's error"""
    with Submitter(worker="debug", cache_root=tmp_path / "p") as sub:
        runner = runner_for(sub, _tied(splitter)(x=[1, 2]))
        drain(runner)
        z = runner.exec_graph["Z"]
        assert runner.done and runner.failed and runner.stuck() is None
        assert z.mode == "barrier" and not z._tasks
        error = z.errored[None]
    _forced_barrier(monkeypatch, "Z")
    with Submitter(worker="debug", cache_root=tmp_path / "b") as sub:
        runner = runner_for(sub, _tied(splitter)(x=[1, 2]))
        drain(runner)
        forced = runner.exec_graph["Z"].errored[None]
    assert (type(error), str(error)) == (type(forced), str(forced))


@workflow.define
def OtherOrder(x: list[int], q: list[int], s: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    qq = workflow.add(Ident().split("x", x=q), name="Q")
    ss = workflow.add(Ident().split("x", x=s), name="S")
    b1 = workflow.add(Add3(x=qq.out, d=ss.out).split("y", y=a.out), name="B1")
    b2 = workflow.add(Add3(x=ss.out, d=qq.out).split("y", y=a.out), name="B2")
    c = workflow.add(Add(x=b1.out, d=b2.out).split(("_B1", "_B2")), name="C")
    return c.out


def test_zip_same_axes_other_order_stays_barrier(tmp_path, monkeypatch):
    """Two operands holding the same axes in another order are zipped by position, as
    today: the node stays a barrier"""
    mode, jobs, values = _jobs(
        OtherOrder(x=[1, 2], q=[1, 10], s=[100, 1000]), tmp_path / "p"
    )
    assert mode == "barrier"
    _forced_barrier(monkeypatch, "C")
    assert _jobs(OtherOrder(x=[1, 2], q=[1, 10], s=[100, 1000]), tmp_path / "b") == (
        "barrier",
        jobs,
        values,
    )


SiblingProduct = _keyed(
    lambda b, e, **_: Add(x=b.out, d=e.out).split(["_B", "_E"]), "SiblingProduct"
)
SiblingDefault = _keyed(lambda b, e, **_: Add(x=b.out, d=e.out), "SiblingDefault")


def test_explicit_product_of_sibling_element_nodes(submitter):
    """``["_B", "_E"]`` multiplies two sibling element nodes: 5 x 5 keys; without a
    splitter they share the record split and each add an axis, which is refused"""
    runner = runner_for(submitter, SiblingProduct(r=DATA["ragged"]))
    drain(runner)
    assert runner.done and not runner.failed
    keys = list(runner.exec_graph["Z"]._tasks)
    expected = list(_elements(DATA["ragged"]))
    assert keys == [kb + ke for kb in expected for ke in expected]
    with pytest.raises(PydraStateError, match="'B' and 'E', which share the split"):
        Workflow.construct(SiblingDefault(r=DATA["ragged"]))


@pytest.mark.parametrize(
    "rows", [[3, 0], [0, 2], [11, 4, 0, 1], [5], [20, 10]], ids=str
)
def test_keyed_zip_keys_are_the_carriers(rows, submitter):
    """Whatever the item counts, zero included, the zip has the carrier's keys"""
    runner = runner_for(submitter, SiblingZip(r=rows))
    drain(runner)
    assert runner.done and not runner.failed
    assert list(runner.exec_graph["Z"]._tasks) == list(runner.exec_graph["B"]._tasks)
    assert list(runner.exec_graph["Z"]._tasks) == list(_elements(rows))


OtherList = _keyed(
    lambda b2, c2, **_: Add(x=b2.out, d=c2.out).split(("_B2", "_C2")),
    "OtherList",
    extra=lambda rec, **_: (
        lambda t: {
            "b2": workflow.add(Inc().split("x", x=t.a), name="B2"),
            "c2": workflow.add(Inc().split("x", x=t.b), name="C2"),
        }
    )(workflow.add(TwoItems(r=rec.out), name="T")),
)


def test_unalignable_zip_is_a_typed_node_error(submitter):
    """A zip whose operands do not nest (two lists of one record) is not a keyed zip:
    on ragged data it is a ``PydraStateError`` of the node, with no job"""
    runner = runner_for(submitter, OtherList(r=DATA["ragged"]))
    drain(runner)
    assert runner.done and runner.failed
    z = runner.exec_graph["Z"]
    assert z.mode == "barrier" and isinstance(z.errored[None], PydraStateError)
    (entry,) = [e for e in runner.entries if e.job_name == "Z"]
    assert entry.phase == "resolution" and entry.state_key is None


@python.define
def PairLists(a: list[int], b: list[int]) -> str:
    return f"{a}|{b}"


@python.define
def AddY(x: list[int], y: int) -> list[int]:
    return [v + y for v in x]


def _static_with_partial(order, superset):
    """Per-record ``Z`` zipping a static ``S`` (each record's list, shifted by each
    ``y`` when ``superset``) with the partial per-record gather ``C``"""

    def build(x: list[int]):
        a = workflow.add(L().split("x", x=x), name="A")
        if superset:
            s = workflow.add(AddY(x=a.out).split("y", y=[0, 100]), name="S")
        else:
            s = workflow.add(IdentL(x=a.out), name="S")
        b = workflow.add(Inc().split("x", x=a.out), name="B")
        c = workflow.add(Ident(x=b.out).combine("B.x"), name="C")
        z = workflow.add(PairLists(a=s.out, b=c.out).split(order), name="Z")
        return z.out

    build.__name__ = "StaticWithPartial" + "".join(order) + "S" * superset
    return workflow.define(build)


ORDERS = pytest.mark.parametrize(
    "order", [("_S", "_C"), ("_C", "_S")], ids=["S-C", "C-S"]
)


@ORDERS
def test_keyed_zip_of_static_and_partial_on_one_axis(order, submitter):
    """A static and a partial node holding the same axis pair per record, in either
    order: the partial one carries"""
    runner = runner_for(submitter, _static_with_partial(order, False)(x=[1, 2]))
    drain(runner)
    assert runner.done and not runner.failed
    assert outputs(runner) == ["[1, 2, 3]|[2, 3, 4]", "[2, 4, 6]|[3, 5, 7]"]


@ORDERS
def test_keyed_zip_with_no_partial_carrier_is_a_typed_node_error(order, submitter):
    """A static operand holding more axes than every partial one is not a carrier: the
    zip is a ``PydraStateError`` of the node, with no job"""
    runner = runner_for(submitter, _static_with_partial(order, True)(x=[1, 2]))
    drain(runner)
    assert runner.done and runner.failed
    z = runner.exec_graph["Z"]
    assert isinstance(z.errored[None], PydraStateError) and not z._tasks
    (entry,) = [e for e in runner.entries if e.job_name == "Z"]
    assert entry.phase == "resolution" and entry.state_key is None


@pytest.mark.parametrize("wf", [SiblingZip, ElemSide, ElemGather])
def test_keyed_zip_any_worker(wf, any_worker, tmp_path):
    """A keyed zip gives the same values on every worker"""
    with Submitter(worker="debug", cache_root=tmp_path / "debug") as sub:
        runner = runner_for(sub, wf(r=DATA["ragged"]))
        drain(runner)
        expected = outputs(runner)
    assert run_wf(wf(r=DATA["ragged"]), any_worker, tmp_path / "any") == expected


# ----------------------------------------------------------------------------------
# A scalar splitter pairing upstream states with one inner field


@python.define(outputs=["elems", "summary"])
def Table(r: int) -> tuple[list[int], int]:
    return [10 * r + i for i in range(r % 10)], 1000 * r


InnerSide = _keyed(
    lambda a, s, **_: Add(d=s.out).split(("_S", "x"), x=a.out), "InnerSide"
)
InnerRec = _keyed(
    lambda a, rec, **_: Add(d=rec.out).split(("_R", "x"), x=a.out), "InnerRec"
)


@pytest.mark.parametrize("data", DATA)
@pytest.mark.parametrize(
    "wf, node, side",
    [(InnerSide, "S", lambda r: 1000 * r), (InnerRec, "R", lambda r: r)],
    ids=["side", "rec"],
)
def test_inner_split_paired_with_record_node(wf, node, side, data, submitter):
    """``("_S", "x")``: each item reads its own record's value"""
    rows = DATA[data]
    runner = runner_for(submitter, wf(r=rows))
    reads = _drive(runner)
    assert runner.done and not runner.failed
    assert runner.exec_graph["Z"].mode == "partial"
    expected = _elements(rows)
    assert _z(runner) == {(k, i): v + side(rows[k]) for (k, i), v in expected.items()}
    assert {k: r["d"] for k, r in reads.items()} == {
        (k, i): [(node, k)] for k, i in expected
    }


OtherOutput = _keyed(
    lambda t, **_: Add(d=t.summary).split(("_T", "x"), x=t.elems),
    "OtherOutput",
    extra=lambda rec, **_: {"t": workflow.add(Table(r=rec.out), name="T")},
)


@pytest.mark.parametrize("data", DATA)
def test_inner_split_paired_with_other_output_of_its_source(data, submitter):
    """``x`` splits ``T.elems``; ``d`` reads its own record's ``T.summary``"""
    rows = DATA[data]
    runner = runner_for(submitter, OtherOutput(r=rows))
    reads = _drive(runner)
    assert runner.done and not runner.failed
    expected = _elements(rows)
    assert _z(runner) == {(k, i): v + 1000 * rows[k] for (k, i), v in expected.items()}
    assert {k: r["d"] for k, r in reads.items()} == {
        (k, i): [("T", k)] for k, i in expected
    }


InnerElem = _keyed(
    lambda a, e, **_: Add(d=e.out).split(("_E", "x"), x=a.out), "InnerElem"
)
InnerTwoElems = _keyed(
    lambda a, b, e, **_: Add3(x=b.out, d=e.out).split(("_B", "_E", "y"), y=a.out),
    "InnerTwoElems",
)


@pytest.mark.parametrize("data", DATA)
def test_inner_split_paired_with_element_node(data, submitter):
    """``("_E", "x")``: each item reads the same item of ``E``"""
    rows = DATA[data]
    runner = runner_for(submitter, InnerElem(r=rows))
    reads = _drive(runner)
    assert runner.done and not runner.failed
    expected = _elements(rows)
    assert _z(runner) == {k: 3 * v for k, v in expected.items()}
    assert {k: r["d"] for k, r in reads.items()} == {k: [("E", k)] for k in expected}


@pytest.mark.parametrize("data", DATA)
def test_inner_split_paired_with_two_element_nodes(data, submitter):
    """``("_B", "_E", "y")``: each item reads the same item of both"""
    rows = DATA[data]
    runner = runner_for(submitter, InnerTwoElems(r=rows))
    reads = _drive(runner)
    assert runner.done and not runner.failed
    expected = _elements(rows)
    assert _z(runner) == {k: 4 * v + 1 for k, v in expected.items()}
    assert reads == {
        k: {"x": [("B", k)], "d": [("E", k)], "y": [("A", k[0])]} for k in expected
    }


InnerSideComb = _keyed(
    lambda a, s, **_: Add(d=s.out).split(("_S", "x"), x=a.out).combine("x"),
    "InnerSideComb",
)


@pytest.mark.parametrize("data", DATA)
def test_paired_inner_split_then_combine(data, submitter):
    """Combining the paired field gives one group per record, in item order"""
    rows = DATA[data]
    runner = runner_for(submitter, InnerSideComb(r=rows))
    drain(runner)
    assert runner.done and not runner.failed
    assert outputs(runner) == [[v + 1000 * r for v in _items(r)] for r in rows]


@python.define
def Const(r: int) -> list[int]:
    return [7, 8, 9]


PairStatic = _keyed(
    lambda s, **_: Add(d=s.out).split(("_S", "x"), x=[1, 2]), "PairStatic"
)
PairOtherList = _keyed(
    lambda s, c, **_: Add(d=s.out).split(("_S", "x"), x=c.out),
    "PairOtherList",
    extra=lambda **_: {"c": workflow.add(Const(r=0), name="C")},
)
PairOtherAxis = _keyed(
    lambda b2, t, **_: Add(d=b2.out).split(("_B2", "x"), x=t.elems),
    "PairOtherAxis",
    extra=lambda rec, a, **_: {
        "t": workflow.add(Table(r=rec.out), name="T"),
        "b2": workflow.add(Inc().split("x", x=a.out), name="B2"),
    },
)


@workflow.define
def PairTied(r: list[int]):
    u = workflow.add(Two().split("x", x=r), name="U")
    w = workflow.add(Add().split(("x", "d"), x=u.a, d=u.b), name="W")
    z = workflow.add(Add3(d=w.out).split([("_W", "x"), "y"], x=u.a, y=u.b), name="Z")
    return z.out


def test_pairing_with_an_operand_over_another_axis_is_refused_at_construction():
    """``("_B2", "x")`` with ``x`` over another source's items: refused by the graph
    alone, before any upstream runs"""
    with pytest.raises(PydraStateError, match="pairs its elements with those of 'B2'"):
        Workflow.construct(PairOtherAxis(r=DATA["rect"]))


@pytest.mark.parametrize(
    "wf",
    [PairStatic, PairOtherList, PairTied],
    ids=["static", "list", "tied"],
)
def test_unalignable_pairing_is_a_node_error(wf, submitter):
    """Pairing upstream states with a static field, or with a split over an output the
    upstream is not split by, is a ``PydraStateError`` of the node, with no job"""
    runner = runner_for(submitter, wf(r=DATA["rect"]))
    drain(runner)
    assert runner.done and runner.failed
    z = runner.exec_graph["Z"]
    assert z.mode == "error" and not z.tasks
    (entry,) = [e for e in runner.entries if e.job_name == "Z"]
    assert entry.phase == "resolution" and "PydraStateError" in entry.exception_type


# ----------------------------------------------------------------------------------
# A combiner that groups a split field (``combine(..., by=)``)

ROWS = list("abcd")
BY = [1, 0, 1, 0]  # group 0 holds rows 1 and 3, group 1 rows 0 and 2
MEMBERS = [[i for i, p in enumerate(BY) if p == g] for g in range(2)]


@python.define
def Title(x: str) -> str:
    return f"t:{x}"


@python.define
def TitleFailB(x: str) -> str:
    if x == "b":
        raise ValueError("row b failed")
    return f"t:{x}"


@python.define
def TitleAbsentB(x: str) -> str:
    return Absent(cause="no-b", source="TitleAbsentB") if x == "b" else f"t:{x}"


@python.define
def Same(x: str) -> str:
    return x


@python.define
def SameL(x: list[str]) -> list[str]:
    return x


@python.define
def Join(values: list[str]) -> str:
    return "+".join(values)


@python.define(inputs={"values": python.arg(type=list[str], absent="accept")})
def JoinAccept(values) -> str:
    return "+".join("-" if isinstance(v, Absent) else v for v in values)


@python.define(inputs={"values": python.arg(type=list[str], absent="drop")})
def JoinDrop(values) -> str:
    return "+".join(values)


@python.define
def JoinNested(values: list[list[str]]) -> str:
    return "+".join(v for vs in values for v in vs)


@python.define
def Pair(a: str, b: str) -> str:
    return f"{a}|{b}"


def _over(title, join, by):
    """rec -> a copy grouped by ``by`` -> one reader per group"""

    def build(rows: list[str]):
        rec = workflow.add(title().split("x", x=rows), name="rec")
        if by is None:
            g = workflow.add(Same(x=rec.out).combine("rec.x"), name="g")
        else:
            g = workflow.add(
                Same(x=rec.out).combine("rec.x", by={"rec.x": by}), name="g"
            )
        j = workflow.add(join(values=g.out), name="j")
        return j.out

    build.__name__ = f"Over_{title.__name__}_{join.__name__}_{by is not None}"
    return workflow.define(build)


Over = _over(Title, Join, BY)
OverFail = _over(TitleFailB, Join, BY)
OverAbsent = {j: _over(TitleAbsentB, j, BY) for j in (Join, JoinAccept, JoinDrop)}
Gathered = {j: _over(TitleAbsentB, j, None) for j in (Join, JoinAccept, JoinDrop)}


def _ran(runner, name):
    """Each successful element of node ``name`` by state index"""
    node = runner.exec_graph[name]
    return {
        k: runner.store.read_result(j).outputs.out
        for k, j in node._tasks.items()
        if j is not None and k in node.successful
    }


def test_group_by_reader_reads_each_group_in_element_order(submitter):
    runner = runner_for(submitter, Over(rows=ROWS))
    held = drain(runner, keep=lambda j: j.name == "j")
    assert sorted(j.state_index for j in held) == [0, 1]
    for job in held:
        assert _reads(runner, job) == {
            "values": [("g", i) for i in MEMBERS[job.state_index]]
        }
        finish(runner, job)
    drain(runner)
    assert runner.done and not runner.failed
    assert outputs(runner) == ["t:b+t:d", "t:a+t:c"]
    assert runner.exec_graph["g"].mode == "static"


def test_group_released_when_its_members_finish(submitter):
    """the rows of group 1 are held back: group 0's reader runs meanwhile"""
    runner = runner_for(submitter, Over(rows=ROWS))
    held = drain(runner, keep=lambda j: j.name == "rec" and j.state_index in MEMBERS[1])
    assert _ran(runner, "j") == {0: "t:b+t:d"}
    for job in held:
        finish(runner, job)
    drain(runner)
    assert _ran(runner, "j") == {0: "t:b+t:d", 1: "t:a+t:c"}


def test_failed_member_fails_only_its_group(submitter):
    runner = runner_for(submitter, OverFail(rows=ROWS))
    assert _unrunnable_of(runner, "j") == [0]
    assert runner.done and runner.failed and runner.stuck() is None
    assert _ran(runner, "j") == {1: "t:a+t:c"}


@pytest.mark.parametrize("join", [Join, JoinAccept, JoinDrop])
def test_absent_member_follows_the_readers_mode(join, submitter):
    """group g reads as the whole-combined read of the rows of g alone"""

    def plain(o):
        return o.cause if isinstance(o, Absent) else o

    out = submitter(OverAbsent[join](rows=ROWS)).outputs.out
    oracle = [
        submitter(Gathered[join](rows=[ROWS[i] for i in m])).outputs.out
        for m in MEMBERS
    ]
    assert [plain(o) for o in out] == [plain(o) for o in oracle]


AXIS = group_axis("rec.x", BY)
SESSIONS = [0, 1, 2, 0, 1, 2]
S_AXIS = group_axis("rec.x", SESSIONS)


@workflow.define
def WholeOfGroups(rows: list[str]):
    rec = workflow.add(Title().split("x", x=rows), name="rec")
    g = workflow.add(Same(x=rec.out).combine("rec.x", by={"rec.x": BY}), name="g")
    j = workflow.add(Join(values=g.out).combine(AXIS), name="j")
    return j.out


@workflow.define
def GroupsOfGroups(rows: list[str]):
    rec = workflow.add(Title().split("x", x=rows), name="rec")
    g = workflow.add(Same(x=rec.out).combine("rec.x", by={"rec.x": SESSIONS}), name="g")
    h = workflow.add(SameL(x=g.out).combine(S_AXIS, by={S_AXIS: [1, 0, 1]}), name="h")
    j = workflow.add(JoinNested(values=h.out), name="j")
    return j.out


@workflow.define
def SplitBelowGroups(rows: list[str]):
    rec = workflow.add(Title().split("x", x=rows), name="rec")
    g = workflow.add(Same(x=rec.out).combine("rec.x", by={"rec.x": BY}), name="g")
    m = workflow.add(SameL(x=g.out), name="m")
    k = workflow.add(Same().split("x", x=m.out), name="k")
    return k.out


def _two_groupings(splitter):
    def build(rows: list[str]):
        rec = workflow.add(Title().split("x", x=rows), name="rec")
        ga = workflow.add(Same(x=rec.out).combine("rec.x", by={"rec.x": BY}), name="ga")
        gb = workflow.add(Same(x=rec.out).combine("rec.x", by={"rec.x": BY}), name="gb")
        if splitter:
            pair = PairL(a=ga.out, b=gb.out).split(splitter)
        else:
            pair = PairL(a=ga.out, b=gb.out)
        z = workflow.add(pair, name="z")
        return z.out

    build.__name__ = f"TwoGroupings_{bool(splitter)}"
    return workflow.define(build)


@python.define
def PairL(a: list[str], b: list[str]) -> str:
    return "+".join(a) + "|" + "+".join(b)


def test_group_axis_is_a_split_field(submitter):
    assert submitter(WholeOfGroups(rows=ROWS)).outputs.out == ["t:b+t:d", "t:a+t:c"]
    rows6 = [str(i) for i in range(6)]
    assert submitter(GroupsOfGroups(rows=rows6)).outputs.out == [
        "t:1+t:4",
        "t:0+t:3+t:2+t:5",
    ]
    runner = runner_for(submitter, SplitBelowGroups(rows=ROWS))
    drain(runner)
    assert runner.exec_graph["k"].mode == "partial"
    assert _ran(runner, "k") == {
        (0, 0): "t:b",
        (0, 1): "t:d",
        (1, 0): "t:a",
        (1, 1): "t:c",
    }
    zipped = submitter(_two_groupings(("_ga", "_gb"))(rows=ROWS)).outputs.out
    assert zipped == ["t:b+t:d|t:b+t:d", "t:a+t:c|t:a+t:c"]
    # two nodes grouping one field by equal positions hold one axis: they pair
    paired = submitter(_two_groupings(None)(rows=ROWS)).outputs.out
    assert paired == zipped
    product = submitter(_two_groupings(["_ga", "_gb"])(rows=ROWS)).outputs.out
    assert len(product) == 4


def _group_with_source(n_rows, by):
    def build(rows: list[str]):
        rec = workflow.add(Title().split("x", x=rows), name="rec")
        g = workflow.add(Same(x=rec.out).combine("rec.x", by={"rec.x": by}), name="g")
        j = workflow.add(Join(values=g.out), name="j")
        z = workflow.add(Pair(a=j.out, b=rec.out).split(("_j", "_rec")), name="z")
        return z.out

    build.__name__ = f"GroupWithSource{n_rows}"
    return workflow.define(build)(rows=ROWS[:n_rows])


@pytest.mark.parametrize("n_rows, by", [(4, BY), (2, [1, 0])], ids=["4-in-2", "2-in-2"])
def test_scalar_splitter_over_a_group_and_its_source_is_refused(n_rows, by, submitter):
    runner = runner_for(submitter, _group_with_source(n_rows, by))
    drain(runner)
    assert runner.done and runner.failed
    z = runner.exec_graph["z"]
    assert isinstance(z.errored[None], PydraStateError), z.errored
    assert "lineage" in str(z.errored[None])


# the checksum of ``Title().split(x=ROWS).combine("x")`` at the commit before grouping
UNGROUPED_CHECKSUM = "8488934da29ca5c96e329e0c60883f68"


def test_group_by_leaves_checksums(submitter):
    from pydra.utils.hash import hash_function

    plain = Title().split(x=ROWS).combine("x")
    grouped = Title().split(x=ROWS).combine("x", by={"x": BY})
    other = Title().split(x=ROWS).combine("x", by={"x": [0, 1, 1, 0]})
    assert grouped._element_checksums() == plain._element_checksums()
    assert hash_function(plain) == UNGROUPED_CHECKSUM
    assert len({hash_function(t) for t in (plain, grouped, other)}) == 3

    def g_checksums(wf):
        runner = runner_for(submitter, wf(rows=ROWS))
        drain(runner)
        return [j.checksum for j in runner.exec_graph["g"]._tasks.values()]

    assert g_checksums(Over) == g_checksums(_over(Title, Join, None))


def test_group_by_on_a_top_level_task(any_worker, tmp_path):
    task = Title().split(x=ROWS).combine("x", by={"x": BY})
    out = task(worker=any_worker, cache_root=tmp_path).out
    assert out == [["t:b", "t:d"], ["t:a", "t:c"]]


def _per_record_gather(
    by, inc=Inc, rows_task=L, gather_on_split=False, field="x", reader=None
):
    """records -> segments -> a per-record gather -> grouped by ``by`` (None: whole),
    read by ``reader`` if given"""

    def build(x: list[int]):
        a = workflow.add(rows_task().split(field, **{field: x}), name="A")
        if gather_on_split:
            c = workflow.add(inc().split("x", x=a.out).combine("x"), name="C")
        else:
            b = workflow.add(inc().split("x", x=a.out), name="B")
            c = workflow.add(Ident(x=b.out).combine("B.x"), name="C")
        combine = {"by": {f"A.{field}": by}} if by is not None else {}
        g = workflow.add(IdentL(x=c.out).combine(f"A.{field}", **combine), name="G")
        if reader is None:
            return g.out
        return workflow.add(reader(x=g.out), name="J").out

    build.__name__ = "PerRecordGather"
    return workflow.define(build)


def _shown(value) -> str:
    if isinstance(value, Absent):
        return f"absent:{value.cause}"
    if isinstance(value, list):
        return "[" + ",".join(_shown(v) for v in value) + "]"
    return str(value)


@python.define(inputs={"x": python.arg(type=list[list[int]], absent="accept")})
def Show(x) -> str:
    return _shown(x)


def _against_oracle(make, x, positions, submitter, tmp_path):
    """Each group read by ``Show`` equals ``Show`` of the whole-combined node over the
    records of that group alone"""
    runner = runner_for(submitter, make(positions, reader=Show)(x=x))
    drain(runner)
    assert runner.done and not runner.failed
    count = max(positions) + 1
    oracle = []
    for g in range(count):
        with Submitter(worker="debug", cache_root=tmp_path / f"oracle{g}") as sub:
            rows = [x[i] for i, p in enumerate(positions) if p == g]
            oracle.append(sub(make(None, reader=Show)(x=rows)).outputs.out)
    assert outputs(runner) == oracle
    return oracle


X4 = [1, 2, 3, 4]  # per record L(x) = [x, 2x, 3x]; Inc each; a record sums to 6x + 3


@python.define
def SumNested(x: list[list[int]]) -> int:
    return sum(v for vs in x for v in vs)


GroupedGather = _per_record_gather(BY)
GroupedGatherJ = _per_record_gather(BY, reader=SumNested)


def test_group_by_on_a_partial_node(submitter):
    runner = runner_for(submitter, GroupedGatherJ(x=X4))
    drain(runner)
    assert runner.done and not runner.failed
    g = runner.exec_graph["G"]
    assert g.mode == "partial"
    assert g._partial.spec.group_paths == [("_C", "_B", "_A", group_axis("A.x", BY))]
    assert outputs(runner) == [15 + 27, 9 + 21]
    assert sorted(_ran(runner, "J")) == [(0,), (1,)]


def test_partial_group_released_when_its_records_finish(submitter):
    """record 0 (group 1) is held back: group 0's reader runs meanwhile"""
    runner = runner_for(submitter, GroupedGatherJ(x=X4))
    held = drain(runner, keep=lambda j: j.name == "A" and j.state_index == 0)
    assert _ran(runner, "J") == {(0,): 15 + 27}
    for job in held:
        finish(runner, job)
    drain(runner)
    assert _ran(runner, "J") == {(0,): 15 + 27, (1,): 9 + 21}


@python.define
def IncFail8(x: int) -> int:
    if x == 8:
        raise ValueError("segment 8 failed")
    return x + 1


@pytest.mark.parametrize("failing", ["element", "block"])
def test_partial_group_failed_element_and_failed_block(failing, submitter):
    """a segment of record 3, or the whole of record 1, fails: both are in group 0"""
    if failing == "element":
        wf = _per_record_gather(BY, inc=IncFail8, reader=SumNested)
    else:
        wf = _per_record_gather(BY, rows_task=FailOn2, reader=SumNested)
    runner = runner_for(submitter, wf(x=X4))
    assert _unrunnable_of(runner, "J") == [(0,)]
    assert runner.done and runner.failed and runner.stuck() is None
    assert _ran(runner, "J") == {(1,): 9 + 21}


SOLE = [0, 1, 0, 0]  # record 1, which fails, is group 1's only member


def test_static_group_of_one_failed_record_is_unrunnable(submitter):
    runner = runner_for(submitter, _over(TitleFailB, Join, SOLE)(rows=ROWS))
    assert _unrunnable_of(runner, "j") == [1]
    assert runner.done and runner.failed and runner.stuck() is None
    assert _ran(runner, "j") == {0: "t:a+t:c+t:d"}


@pytest.mark.parametrize("gather_on_split", [False, True], ids=["below", "on-split"])
def test_partial_group_of_one_failed_block_is_unrunnable(gather_on_split, submitter):
    """record 1's block fails at ``A``: its group, which no other record fills, is
    reported by its reader"""
    wf = _per_record_gather(
        SOLE, rows_task=FailOn2, gather_on_split=gather_on_split, reader=SumNested
    )
    runner = runner_for(submitter, wf(x=X4))
    assert _unrunnable_of(runner, "J") == [(1,)]
    assert runner.done and runner.failed and runner.stuck() is None
    assert _ran(runner, "J") == {(0,): 9 + 21 + 27}


@python.define
def LAbsent(x: int) -> list[int]:
    if x in (1, 3, 4):
        return Absent(cause=f"no-{x}", source="LAbsent")
    return [x, 2 * x, 3 * x]


def _flat_gather(by, reader):
    """records -> each group's segments, gathered flat in the grouped node itself"""

    def build(x: list[int]):
        a = workflow.add(LAbsent().split("x", x=x), name="A")
        combine = {"by": {"A.x": by}} if by is not None else {}
        g = workflow.add(
            Inc().split("x", x=a.out).combine(["x", "A.x"], **combine), name="G"
        )
        return workflow.add(reader(x=g.out), name="J").out

    build.__name__ = "FlatGather"
    return workflow.define(build)


@python.define(inputs={"x": python.arg(type=list[int], absent="accept")})
def ShowFlat(x) -> str:
    return _shown(x)


def test_partial_group_absent_members(submitter, tmp_path):
    """group 1 (records 1 and 3) is wholly absent, group 0 (2 and 4) mixed. Absent
    member elements are items of their group, as in the whole-combined read of the
    group's records alone"""

    def make(by, reader):
        return _per_record_gather(by, rows_task=LAbsent, reader=reader)

    _against_oracle(make, X4, BY, submitter, tmp_path)


def test_partial_group_of_absent_sub_states(submitter):
    """a group whose every member sub-state is absent reads as the first one's Absent; a
    mixed group holds its present members"""
    runner = runner_for(submitter, _flat_gather(BY, reader=ShowFlat)(x=X4))
    drain(runner)
    assert runner.done and not runner.failed
    assert outputs(runner) == ["[3,5,7]", "absent:no-1"]


@pytest.mark.parametrize(
    "n, expected",
    [
        ([2, 0, 1, 3], [[[], [31, 32, 33]], [[21, 22], [11]]]),
        ([2, 0, 1, 0], [[[], []], [[21, 22], [11]]]),
    ],
    ids=["empty-member", "all-empty-group"],
)
def test_partial_group_with_empty_member(n, expected, submitter):
    wf = _per_record_gather(BY, rows_task=Seg, gather_on_split=True, field="n")
    runner = runner_for(submitter, wf(x=n))
    drain(runner)
    assert runner.done and not runner.failed
    assert outputs(runner) == expected


def test_barrier_reader_of_grouped_partial_node(tmp_path, monkeypatch):
    with Submitter(worker="debug", cache_root=tmp_path / "partial") as sub:
        runner = runner_for(sub, GroupedGatherJ(x=X4))
        drain(runner)
        expected = outputs(runner)
    _forced_barrier(monkeypatch, "J")
    with Submitter(worker="debug", cache_root=tmp_path / "barrier") as sub:
        runner = runner_for(sub, GroupedGatherJ(x=X4))
        drain(runner)
        assert runner.exec_graph["J"].mode == "barrier"
        assert runner.done and not runner.failed
        assert outputs(runner) == expected == [15 + 27, 9 + 21]


@workflow.define
def GroupOwnInner(x: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    g = workflow.add(
        Ident().split("x", x=a.out).combine("x", by={"x": [0, 1, 0]}), name="G"
    )
    return g.out


@workflow.define
def GroupUpstreamInner(x: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    b = workflow.add(Ident().split("x", x=a.out), name="B")
    g = workflow.add(Ident(x=b.out).combine("B.x", by={"B.x": [0, 1, 0]}), name="G")
    return g.out


@pytest.mark.parametrize(
    "wf, x",
    [
        (GroupOwnInner, [1]),
        (GroupUpstreamInner, [1]),
        (GroupedGather, [1, 2, 3]),
    ],
    ids=["own-inner", "upstream-inner", "length"],
)
def test_group_by_inner_axis_is_a_node_error(wf, x, submitter):
    runner = runner_for(submitter, wf(x=x))
    drain(runner)
    assert runner.done and runner.failed
    g = runner.exec_graph["G"]
    assert g.mode == "error" and isinstance(g.errored[None], PydraStateError)


def _group_keeping_elements(by):
    """records -> their elements -> a node keeping each element, grouped by record"""

    def build(x: list[int]):
        a = workflow.add(L().split("x", x=x), name="A")
        b = workflow.add(Inc().split("x", x=a.out), name="B")
        g = workflow.add(Ident(x=b.out).combine("A.x", by={"A.x": by}), name="G")
        return g.out

    build.__name__ = "GroupKeepingElements"
    return workflow.define(build)


@pytest.mark.parametrize("by", [BY, [0, 1, 2, 3]], ids=["two", "identity"])
def test_group_by_keeping_a_records_elements_is_a_node_error(by, submitter):
    """``by`` on the record axis of a node that keeps each record's elements is refused,
    not run as a barrier"""
    runner = runner_for(submitter, _group_keeping_elements(by)(x=X4))
    drain(runner)
    assert runner.done and runner.failed
    g = runner.exec_graph["G"]
    assert g.mode == "error" and not g._tasks
    assert "gather its elements first" in str(g.errored[None])
    assert isinstance(g.errored[None], PydraStateError)


@python.define
def PairNested(a: list[list[int]], b: list[list[int]]) -> str:
    return f"{a}|{b}"


@workflow.define
def StaticAndPartialGroups(x: list[int]):
    a = workflow.add(L().split("x", x=x), name="A")
    s = workflow.add(IdentL(x=a.out).combine("A.x", by={"A.x": BY}), name="S")
    b = workflow.add(Inc().split("x", x=a.out), name="B")
    c = workflow.add(Ident(x=b.out).combine("B.x"), name="C")
    g = workflow.add(IdentL(x=c.out).combine("A.x", by={"A.x": BY}), name="G")
    z = workflow.add(PairNested(a=s.out, b=g.out).split(("_S", "_G")), name="Z")
    return z.out


def test_zip_static_and_partial_nodes_of_one_grouping(submitter):
    runner = runner_for(submitter, StaticAndPartialGroups(x=X4))
    drain(runner)
    assert runner.done and not runner.failed
    assert runner.exec_graph["S"].mode == "static"
    assert runner.exec_graph["G"].mode == "partial"
    assert outputs(runner) == [
        "[[2, 4, 6], [4, 8, 12]]|[[3, 5, 7], [5, 9, 13]]",
        "[[1, 2, 3], [3, 6, 9]]|[[2, 3, 4], [4, 7, 10]]",
    ]


@pytest.mark.parametrize("seed", range(6))
def test_partial_groups_match_the_oracle(seed, submitter, tmp_path):
    """ragged records, some empty, in random groups"""
    import random

    rnd = random.Random(seed)
    n = [rnd.randint(0, 3) for _ in range(rnd.randint(1, 5))]
    count = rnd.randint(1, len(n))
    positions = list(range(count)) + [rnd.randrange(count) for _ in n[count:]]
    rnd.shuffle(positions)

    def make(by, reader):
        return _per_record_gather(
            by, rows_task=Seg, gather_on_split=True, field="n", reader=reader
        )

    _against_oracle(make, n, positions, submitter, tmp_path)


SideSibling = _keyed(lambda b, s, **_: Add(x=b.out, d=s.out), "SideSibling")


@pytest.mark.parametrize("data", DATA)
def test_item_node_and_record_sibling_pair_by_record(data, submitter):
    """``Add(B, S)``: each item of a record reads that record's side value, never
    another record's; a ragged record set is refused, never crossed"""
    rows = DATA[data]
    runner = runner_for(submitter, SideSibling(r=rows))
    drain(runner)
    z = runner.exec_graph["Z"]
    if data == "ragged":
        assert runner.done and runner.failed
        assert isinstance(z.errored[None], PydraStateError)
        return
    assert runner.done and not runner.failed
    values = sorted(_z(runner).values())
    expected = sorted(v + 1 + 1000 * rows[k] for (k, _), v in _elements(rows).items())
    assert values == expected


SideOverItems = _keyed(
    lambda a, s, **_: Add(d=s.out).split("x", x=a.out), "SideOverItems"
)


@pytest.mark.parametrize("data", DATA)
def test_record_sibling_of_an_inner_split_source_is_read_at_its_record(data, submitter):
    """``Add(d=S).split("x", x=A)``: S and A are siblings over R, so each item reads its
    own record's side value, as ``split(("_S", "x"), ...)`` writes it"""
    rows = DATA[data]
    runner = runner_for(submitter, SideOverItems(r=rows))
    drain(runner)
    assert runner.done and not runner.failed
    expected = _elements(rows)
    assert _z(runner) == {(k, i): v + 1000 * rows[k] for (k, i), v in expected.items()}


RecordOverItems = _keyed(
    lambda a, rec, **_: Add(d=rec.out).split("x", x=a.out), "RecordOverItems"
)
RecordAndSideOverItems = _keyed(
    lambda a, rec, s, **_: Add3(d=s.out, y=rec.out).split("x", x=a.out),
    "RecordAndSideOverItems",
)


@pytest.mark.parametrize("data", DATA)
@pytest.mark.parametrize(
    "wf, extra",
    [(RecordOverItems, lambda r: r), (RecordAndSideOverItems, lambda r: 1001 * r)],
    ids=["record", "record-and-side"],
)
def test_record_root_beside_an_inner_split_is_read_at_its_record(
    wf, extra, data, submitter
):
    """``Add(d=R).split("x", x=A)``: the record split itself, and a sibling with it, are
    read at each item's record, as ``split(("_R", "x"), ...)`` writes it"""
    rows = DATA[data]
    runner = runner_for(submitter, wf(r=rows))
    drain(runner)
    assert runner.done and not runner.failed
    expected = _elements(rows)
    assert _z(runner) == {(k, i): v + extra(rows[k]) for (k, i), v in expected.items()}
