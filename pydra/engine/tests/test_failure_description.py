import typing as ty
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from pydra.compose import python, shell, workflow
from pydra.compose.base.helpers import is_set
from pydra.engine import runner as runner_module
from pydra.engine.runner import GraphRunner
from pydra.engine.submitter import Submitter

# a generous cap: a hang fails the test instead of stalling the session
HANG_CAP = pytest.mark.timeout(120, method="signal")


@python.define
def MakeArray(n: int) -> ty.Any:
    return np.arange(n)


@python.define
def MakeList(n: int) -> ty.Any:
    return list(range(n))


@python.define
def Fail(x: ty.Any) -> ty.Any:
    raise ValueError("task failed")


@workflow.define
def ArrayWf(n: int) -> ty.Any:
    a = workflow.add(MakeArray(n=n))
    return workflow.add(Fail(x=a.out)).out


@workflow.define
def ListWf(n: int) -> ty.Any:
    a = workflow.add(MakeList(n=n))
    return workflow.add(Fail(x=a.out)).out


@python.define
def MakeBadRepr() -> ty.Any:
    class BadRepr:  # local, so a worker process unpickles it by value
        def __repr__(self) -> str:
            raise RuntimeError("repr broke")

    return BadRepr()


@workflow.define
def BadReprWf() -> ty.Any:
    a = workflow.add(MakeBadRepr())
    return workflow.add(Fail(x=a.out)).out


def _chain(exc: BaseException) -> list[BaseException]:
    seen = []
    while exc is not None and exc not in seen:
        seen.append(exc)
        exc = exc.__cause__ or exc.__context__
    return seen


@HANG_CAP
@pytest.mark.parametrize("wf", [ArrayWf, ListWf], ids=["array", "list"])
def test_failed_task_input_is_described(worker, wf, tmp_path):
    with pytest.raises(Exception, match="task failed"):
        wf(n=3)(worker=worker, cache_root=tmp_path)


@HANG_CAP
def test_failed_task_with_unrepresentable_input_is_described(worker, tmp_path):
    with pytest.raises(Exception, match="task failed"):
        BadReprWf()(worker=worker, cache_root=tmp_path)


@HANG_CAP
def test_describe_raising_surfaces_with_task_failure(worker, tmp_path, monkeypatch):
    def broken(job, exc):
        raise RuntimeError("describe broke")

    monkeypatch.setattr(runner_module, "job_error", broken)
    with pytest.raises(RuntimeError, match="describe broke") as info:
        ListWf(n=3)(worker=worker, cache_root=tmp_path)
    assert any(
        isinstance(e, ValueError) and str(e) == "task failed"
        for e in _chain(info.value)
    )


@HANG_CAP
def test_errored_result_record_raising_chains_task_error(tmp_path, monkeypatch):
    with Submitter(worker="debug", cache_root=Path(tmp_path)) as sub:
        runner = GraphRunner(
            ListWf(n=3), sub.store, submitter=sub, on_error="raise_at_end"
        )
        (make,) = runner.ready().dispatch
        runner.complete(make, make.run())
        (fail,) = runner.ready().dispatch
        with pytest.raises(ValueError, match="task failed"):
            fail.run()
        result = fail.result()
        assert result.errored

        def broken(*args, **kwargs):
            raise OSError("store broke")

        monkeypatch.setattr(GraphRunner, "_record", broken)
        with pytest.raises(OSError, match="store broke") as info:
            runner.complete(fail, result)
    assert any("task failed" in str(e) for e in _chain(info.value)[1:])


def test_shell_outarg_array_default_gives_validator_message():
    with pytest.raises(ValueError, match="path_template"):
        shell.outarg(name="o", type=ty.Any, path_template="o.txt", default=np.arange(3))


def test_task_repr_with_array_input():
    assert "x=array([0, 1, 2])" in repr(Fail(x=np.arange(3)))


def test_is_set_with_array():
    assert is_set(np.arange(3))


class EqRaises:
    def __eq__(self, other):
        raise TypeError("no eq")

    __hash__ = object.__hash__


class EqNotBool:
    def __eq__(self, other):
        return "yes"

    __hash__ = object.__hash__


@pytest.mark.parametrize(
    "a, b, expected",
    [
        (1, 1, True),
        (1, 2, False),
        (np.arange(3), np.arange(3), True),
        (np.arange(3), np.arange(4), False),
        (np.arange(3), None, False),
        (pd.DataFrame({"a": [1, 2]}), pd.DataFrame({"a": [1, 2]}), True),
        (pd.DataFrame({"a": [1, 2]}), None, False),
        (EqRaises(), 1, False),
        (EqNotBool(), 1, False),
        (np.float64(0.5), 0.5, True),
        (np.int64(1), 1, True),
        (np.True_, True, True),
        (np.float64(0.5), 0.25, False),
    ],
)
def test_display_equal(a, b, expected):
    from pydra.utils.hash import _display_equal

    assert _display_equal(a, b) is expected
