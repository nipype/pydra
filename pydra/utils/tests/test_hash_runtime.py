"""Runtime objects hash, as task inputs and as globals a task's code reads."""

import collections
import concurrent.futures
import contextvars
import dataclasses
import io
import logging
import multiprocessing
import os
import queue
import socket
import sqlite3
import subprocess
import sys
import threading
import typing as ty

import pytest

from pydra.compose import python
from pydra.engine.submitter import Submitter
from pydra.utils.hash import Cache, TaskFunction, hash_function

_CV: contextvars.ContextVar = contextvars.ContextVar("cv", default=1)
_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=1)
_DB = sqlite3.connect(":memory:", check_same_thread=False)


@python.define
def UsesCV(x: int) -> int:
    return x + _CV.get()


@python.define
def UsesPool(x: int) -> int:
    return _POOL.submit(lambda: x + 1).result()


@python.define
def UsesDB(x: int) -> int:
    return _DB.execute("select ?", (x,)).fetchone()[0]


@python.define
def Echo(x: ty.Any) -> str:
    return type(x).__name__


@pytest.mark.parametrize("task, out", [(UsesCV, 2), (UsesPool, 2), (UsesDB, 1)])
def test_task_reading_a_runtime_global_runs(task, out, tmp_path):
    with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
        result = sub(task(x=1))
    assert not result.errored, result.errors
    assert result.outputs.out == out


class Locked:
    def __init__(self):
        self.lock = threading.Lock()


@pytest.mark.parametrize(
    "make, name",
    [
        (lambda p: contextvars.ContextVar("input"), "ContextVar"),
        (lambda p: Locked(), "Locked"),
        (lambda p: sys.stdout, None),
        (lambda p: sqlite3.connect(":memory:", check_same_thread=False), "Connection"),
        (lambda p: concurrent.futures.ThreadPoolExecutor(1), "ThreadPoolExecutor"),
        (lambda p: open(p, "rb"), "BufferedReader"),  # noqa: SIM115
        (lambda p: socket.socket(), "socket"),
    ],
)
def test_a_runtime_value_runs_as_an_input(make, name, tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"x")
    value = make(path)
    with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
        result = sub(Echo(x=value))
    assert not result.errored, result.errors
    assert result.outputs.out == (name or type(value).__name__)
    assert hash_function(value) == hash_function(value)


def test_multiprocessing_locks_hash_by_type():
    assert hash_function(multiprocessing.Lock()) == hash_function(
        multiprocessing.Lock()
    )


def test_dict_views_hash_by_contents():
    d, e = {"a": 1, "b": 2}, {"a": 1, "b": 3}
    for view in ("keys", "values", "items"):
        assert hash_function(getattr(d, view)()) == hash_function(
            getattr(dict(d), view)()
        )
    assert hash_function(d.values()) != hash_function(e.values())
    assert hash_function(d.items()) != hash_function(e.items())
    assert hash_function({"a": 1}.keys()) != hash_function({"b": 1}.keys())
    assert hash_function(d.keys()) != hash_function(list(d.keys()))


def test_in_memory_streams_hash_by_contents():
    assert hash_function(io.BytesIO(b"a")) == hash_function(io.BytesIO(b"a"))
    assert hash_function(io.BytesIO(b"a")) != hash_function(io.BytesIO(b"b"))
    assert hash_function(io.StringIO("a")) != hash_function(io.StringIO("b"))


class Key:
    def __init__(self, n):
        self.n = n


def test_unorderable_mapping_keys_hash_deterministically():
    a, b = Key(1), Key(2)
    assert hash_function({a: 1, b: 2}) == hash_function({b: 2, a: 1})
    assert hash_function({a: 1, b: 2}) != hash_function({a: 2, b: 1})


def test_equal_hash_keys_hash_equal_in_any_order():
    a, b = Key(1), Key(1)
    assert hash_function({a: 1, b: 2}) == hash_function({b: 2, a: 1})


def test_logger_with_placeholder_children_hashes():
    logging.getLogger("pydra-hash-ph.a")
    logging.getLogger("pydra-hash-ph.b")
    holder = logging.Logger.manager.loggerDict["pydra-hash-ph"]
    assert isinstance(holder, logging.PlaceHolder)
    assert hash_function(holder) == hash_function(holder)
    child = logging.getLogger("pydra-hash-ph.a")
    assert hash_function(child) != hash_function(logging.getLogger("pydra-hash-ph.b"))


CONFIG = {"db": sqlite3.connect(":memory:", check_same_thread=False), "threshold": 0.5}


@python.define
def AboveThreshold(x: float) -> bool:
    return x > CONFIG["threshold"]


def test_a_value_beside_a_resource_in_a_global_stays_keyed(tmp_path):
    cache = tmp_path / "cache"
    try:
        with Submitter(worker="debug", cache_root=cache) as sub:
            assert sub(AboveThreshold(x=0.7)).outputs.out is True
        CONFIG["threshold"] = 0.9
        with Submitter(worker="debug", cache_root=cache) as sub:
            assert sub(AboveThreshold(x=0.7)).outputs.out is False
    finally:
        CONFIG["threshold"] = 0.5


_MODULE = """
import sqlite3
from pydra.compose import python

CONFIG = {{"db": sqlite3.connect(":memory:"), "threshold": {threshold}}}


@python.define
def AboveThreshold(x: float) -> bool:
    return x > CONFIG["threshold"]
"""

_RUN = """
import sys
sys.path.insert(0, sys.argv[1])
from pydra.engine.submitter import Submitter
from cfgmod import AboveThreshold

with Submitter(worker="debug", cache_root=sys.argv[2]) as sub:
    print(sub(AboveThreshold(x=0.7)).outputs.out)
"""


def test_an_edited_value_beside_a_resource_recomputes_in_a_new_process(tmp_path):
    src, cache = tmp_path / "src", tmp_path / "cache"
    src.mkdir()
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    outs = []
    for threshold in ("0.5", "0.9"):
        (src / "cfgmod.py").write_text(_MODULE.format(threshold=threshold))
        proc = subprocess.run(
            [sys.executable, "-c", _RUN, str(src), str(cache)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr
        outs.append(proc.stdout.strip().splitlines()[-1])
    assert outs == ["True", "False"]


class Holder:
    def __init__(self, out):
        self.out = out


@dataclasses.dataclass
class Settings:
    rate: int = 1
    stream: ty.TextIO = sys.stderr


@pytest.mark.parametrize(
    "make",
    [
        lambda: sys.stdout,
        lambda: sys.__stdout__,
        lambda: Holder(sys.stdout),
        lambda: logging.StreamHandler(),
        lambda: Settings(),
    ],
)
def test_standard_streams_and_handlers_hash(make):
    assert hash_function(make()) == hash_function(make())


def test_standard_streams_hash_by_name():
    assert hash_function(sys.stdout) == hash_function(sys.__stdout__)
    assert hash_function(sys.stdout) != hash_function(sys.stderr)
    assert hash_function(Holder(sys.stdout)) != hash_function(Holder(sys.stderr))
    assert hash_function(Settings(rate=1)) != hash_function(Settings(rate=2))


def test_handlers_hash_by_type_and_level():
    assert hash_function(logging.StreamHandler(sys.stdout)) == hash_function(
        logging.StreamHandler(sys.stderr)
    )
    quiet = logging.StreamHandler()
    quiet.setLevel(logging.ERROR)
    assert hash_function(quiet) != hash_function(logging.StreamHandler())
    assert hash_function(logging.StreamHandler()) != hash_function(
        logging.NullHandler()
    )


def test_a_progress_bar_hashes():
    tqdm = pytest.importorskip("tqdm")
    with tqdm.tqdm(total=1, file=sys.__stderr__) as bar:
        hash_function(bar)


@pytest.mark.parametrize(
    "make, golden",
    [
        (
            lambda: contextvars.ContextVar("v", default=1),
            "782eca8a7bd0929f7ef2a5e3eccbcabf",
        ),
        (contextvars.Context, "3e28172d3a2e10c06aefa4f1ae42c893"),
        (queue.SimpleQueue, "e4d0e78bfd6ae3d53204720a74eb1eeb"),
    ],
)
def test_a_value_reduce_cannot_reduce_hashes_by_its_attributes(make, golden):
    assert hash_function(make()) == golden
    assert hash_function(contextvars.ContextVar("a")) != hash_function(
        contextvars.ContextVar("b")
    )


class Fresh:
    def __reduce__(self):
        return (Fresh, (Fresh(),))


def nested(depth: int, make=collections.deque):
    value = make()
    for _ in range(depth):
        value = make([value])
    return value


def closed(stream):
    stream.close()
    return stream


# a depth the generic path hashed: past the reduce path's stack, short of the generic's
DEPTH = 300

_HELD: list = []


@python.define
def ReadsHeld(x: int) -> str:
    return type(_HELD[0]).__name__


def attempt(fn: ty.Callable[[], ty.Any]) -> tuple[ty.Any, str | None]:
    """``fn()``, or the RecursionError it raised as text, kept out of pytest's report"""
    try:
        return fn(), None
    except RecursionError as e:
        return None, f"RecursionError: {e}"


def run(task, tmp_path, held=None):
    _HELD[:] = [held]
    try:
        with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
            return attempt(lambda: sub(task))
    finally:
        _HELD.clear()


@pytest.mark.parametrize(
    "make, name",
    [
        (lambda: closed(io.BytesIO(b"a")), "BytesIO"),
        (lambda: closed(io.StringIO("a")), "StringIO"),
        (Fresh, "Fresh"),
        (lambda: nested(DEPTH), "deque"),
        (lambda: nested(DEPTH, lambda v=(): ValueError(*v)), "ValueError"),
    ],
)
@pytest.mark.parametrize("as_global", [False, True])
def test_a_value_the_generic_path_hashed_runs(make, name, as_global, tmp_path):
    value = make()
    task = ReadsHeld(x=1) if as_global else Echo(x=value)
    result, error = run(task, tmp_path, held=value)
    assert error is None, error
    assert not result.errored, str(result.errors)[:2000]
    assert result.outputs.out == name
    first, error = attempt(lambda: hash_function(make()))
    assert error is None, error
    assert first == hash_function(make())


@pytest.mark.parametrize("as_global", [False, True])
def test_a_value_too_deep_for_any_path_fails_promptly(as_global, tmp_path):
    value = nested(sys.getrecursionlimit(), list)
    task = ReadsHeld(x=1) if as_global else Echo(x=value)
    _, error = run(task, tmp_path, held=value)
    assert error is not None and error.startswith("RecursionError")


def test_closed_streams_hash_by_type():
    assert hash_function(closed(io.BytesIO(b"a"))) == hash_function(
        closed(io.BytesIO(b"b"))
    )
    assert hash_function(closed(io.BytesIO(b"a"))) != hash_function(
        closed(io.StringIO("a"))
    )
    assert hash_function(closed(io.BytesIO(b"a"))) != hash_function(io.BytesIO(b"a"))


def deeper(frames: int, fn: ty.Callable[[], ty.Any]) -> ty.Any:
    """``fn()`` called `frames` frames below the caller"""
    return fn() if frames == 0 else deeper(frames - 1, fn)


def test_a_reduced_value_hashes_the_same_at_any_caller_depth():
    value = nested(100)
    assert hash_function(value) == deeper(150, lambda: hash_function(value))


def around(levels: int, leaf: ty.Any) -> list:
    value = leaf
    for _ in range(levels):
        value = [value]
    return value


def test_the_nesting_bound_decides_by_the_value_alone():
    from pydra.utils.hash import REDUCE_NESTING_LIMIT

    def merges(levels):
        """whether the leaf's value has left the hash: the whole value fell back"""
        a, b = around(levels, collections.deque([1])), around(
            levels, collections.deque([2])
        )
        return hash_function(a) == hash_function(b)

    first = next(n for n in range(REDUCE_NESTING_LIMIT + 1) if merges(n))
    assert REDUCE_NESTING_LIMIT - 10 < first <= REDUCE_NESTING_LIMIT
    for levels in (first - 1, first, first + 1):
        value = around(levels, collections.deque([1]))
        assert hash_function(value) == deeper(150, lambda: hash_function(value))
    assert not merges(first - 1) and merges(first + 1)


_MODULE_C = """
import collections


class C:
    D = collections.deque([1, {last}])
"""

_HASH_C = """
import collections, sys
sys.path.insert(0, sys.argv[1])
from cmod import C
from pydra.utils.hash import hash_function
if sys.argv[2] == "after-fallback":
    value = collections.deque()
    for _ in range(400):
        value = collections.deque([value])
    hash_function([value, C()])
print(hash_function(C()))
"""


def test_a_fallback_leaves_no_trace_in_later_hashes(tmp_path):
    def hash_c(last, mode):
        src = tmp_path / f"src{last}"
        src.mkdir(exist_ok=True)
        (src / "cmod.py").write_text(_MODULE_C.format(last=last))
        proc = subprocess.run(
            [sys.executable, "-c", _HASH_C, str(src), mode],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        assert proc.returncode == 0, proc.stderr[-2000:]
        return proc.stdout.strip()

    clean, after = hash_c(2, "clean"), hash_c(2, "after-fallback")
    assert clean == after
    assert hash_c(3, "clean") != clean
    assert hash_c(3, "after-fallback") != after


_SETTINGS = collections.deque([1, 2])


def scaled(x):
    return x * len(_SETTINGS)


def rescaled(x):
    return x * len(_SETTINGS) + 1


rescaled.__name__ = rescaled.__qualname__ = "scaled"


def declared(function, levels):
    cache = Cache()
    hash_function(around(levels, TaskFunction(function, "1")), cache=cache)
    return cache.declared


@pytest.mark.parametrize("levels", [5, 120])
def test_a_declared_version_records_its_reduced_code_digest_at_any_nesting(levels):
    assert declared(scaled, levels) == declared(scaled, 0)
    assert declared(rescaled, levels) == declared(rescaled, 0)
    assert declared(scaled, levels) != declared(rescaled, levels)
