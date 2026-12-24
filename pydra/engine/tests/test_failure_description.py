import traceback
import typing as ty
import numpy as np
import pytest
from pydra.compose import python, workflow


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


def _run_and_format(wf, worker, tmp_path) -> str:
    with pytest.raises(Exception) as info:
        wf(worker=worker, cache_root=tmp_path)
    return "".join(traceback.format_exception(info.value))


@pytest.mark.parametrize(
    "wf", [ArrayWf(n=3), ListWf(n=3), BadReprWf()], ids=["array", "list", "bad_repr"]
)
def test_failed_task_error_is_its_own(worker, wf, tmp_path):
    text = _run_and_format(wf, worker, tmp_path)
    assert "ValueError: task failed" in text
    assert "truth value" not in text
    assert "RuntimeError: repr broke" not in text


def test_task_repr_with_array_input():
    assert "x=array([0, 1, 2])" in repr(Fail(x=np.arange(3)))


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
