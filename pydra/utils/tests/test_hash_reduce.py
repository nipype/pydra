"""Objects with no attributes to hash hash by what ``__reduce_ex__`` gives."""

import array
import cmath
import collections
import copy
import dataclasses
import decimal
import gc
import logging
import math
import queue
import re
import threading
import types
import typing as ty
import weakref

import pytest

from pydra.compose import python
from pydra.engine.submitter import Submitter
from pydra.utils.hash import hash_function


@pytest.mark.parametrize(
    "a, b",
    [
        (bytearray(b"a"), bytearray(b"b")),
        (bytearray(b"a"), b"a"),
        (memoryview(b"ab"), memoryview(b"ac")),
        (memoryview(array.array("i", [1])), memoryview(array.array("f", [0]))[:0]),
        (collections.deque([1]), collections.deque([2])),
        (collections.deque([1], maxlen=1), collections.deque([1], maxlen=2)),
        (array.array("i", [1]), array.array("i", [2])),
        (array.array("i", [1]), array.array("l", [1])),
        (decimal.Decimal(1), decimal.Decimal(2)),
        (re.compile("a"), re.compile("b")),
    ],
)
def test_distinct_values_hash_distinct(a, b):
    assert hash_function(a) != hash_function(b)
    assert hash_function(a) == hash_function(twin(a))


def twin(value):
    """An equal value that is not the same object"""
    if isinstance(value, memoryview):
        return memoryview(bytes(value)).cast(value.format, value.shape)
    return copy.copy(value)


class Boom:
    def __bytes_repr__(self, cache):
        raise ValueError("boom")


class Bare:
    """No ``__dict__`` and no ``__slots__``; reduces to, and reads, its `payload`"""

    __slots__ = ()
    __pydra_unhashed__ = ("payload",)
    payload = Boom()

    def __reduce__(self):
        return (Bare, (type(self).payload,))

    @property
    def inner(self):
        return type(self).payload


del Bare.__slots__


def test_a_value_that_failed_to_hash_fails_again_in_the_same_cache():
    with pytest.raises(ValueError, match="boom"):
        hash_function(Bare())


def test_globals_are_qualified_by_module():
    assert hash_function(math.sqrt) != hash_function(cmath.sqrt)


_LOCK = threading.Lock()


class WithLock:
    def __init__(self, value):
        self.value = value
        self.lock = threading.Lock()


class ClassLock:
    lock = threading.RLock()

    def __init__(self, value):
        self.value = value


@pytest.mark.parametrize(
    "make",
    [
        threading.Lock,
        threading.RLock,
        lambda: WithLock(1),
        lambda: ClassLock,
        lambda: ClassLock(1),
        queue.Queue,
        threading.Event,
        lambda: types.MappingProxyType({"a": 1}),
        lambda: property(len),
    ],
)
def test_runtime_machinery_hashes(make):
    assert hash_function(make()) == hash_function(make())


def test_lock_holders_hash_by_their_value():
    assert hash_function(WithLock(1)) != hash_function(WithLock(2))
    assert hash_function(ClassLock(1)) != hash_function(ClassLock(2))
    proxy = types.MappingProxyType
    assert hash_function(proxy({"a": 1})) != hash_function(proxy({"a": 2}))
    assert hash_function(property(len)) != hash_function(property(abs))


def test_logger_after_basic_config_hashes(monkeypatch):
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [logging.StreamHandler()])
    child = logging.getLogger("pydra-hash-test-child")
    assert hash_function(child) == hash_function(child)


def test_weakref_hashes_by_its_referent_while_alive():
    a, b = WithLock(1), WithLock(2)
    ref_a, ref_b = weakref.ref(a), weakref.ref(b)
    assert hash_function(ref_a) == hash_function(weakref.ref(a))
    assert hash_function(ref_a) != hash_function(ref_b)
    del a, b
    gc.collect()
    assert ref_a() is None
    assert hash_function(ref_a) == hash_function(ref_b)


@python.define
def UsesLock(x: int) -> int:
    with _LOCK:
        return x + 1


def test_task_closing_over_a_lock_runs(tmp_path):
    with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
        assert sub(UsesLock(x=1)).outputs.out == 2


@python.define
def ReadValue(m: ty.Any) -> int:
    return m.value


def test_task_with_a_lock_holding_input_runs(tmp_path):
    with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
        assert sub(ReadValue(m=WithLock(3))).outputs.out == 3
        assert sub(ReadValue(m=WithLock(4))).outputs.out == 4


@dataclasses.dataclass
class Point:
    x: int
    y: list


class Plain:
    def __init__(self):
        self.a = {"k": (1, 2.0)}


class Slotted:
    __slots__ = ("a",)

    def __init__(self):
        self.a = "s"


@pytest.mark.parametrize(
    "value, golden",
    [
        (Point(1, [2]), "9297197aefa3ba7acee4d44c1ad7c408"),
        (Plain(), "fe5e75c6519408e8938f196d14ba7eb9"),
        (Slotted(), "229a2f7d83e5be03a161cf1c9e830c3e"),
        (b"ab", "06d258b89f33a792b342516c8fbcad4a"),
    ],
)
def test_objects_that_hashed_by_content_keep_their_hash(value, golden):
    assert hash_function(value) == golden
