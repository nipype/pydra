"""The ``py@1`` hash of an array keys its dtype and shape, never its memory layout."""

import typing as ty

import numpy as np
import pytest

from pydra.compose import python
from pydra.engine.submitter import Submitter
from pydra.utils.digest import digest
from pydra.utils.hash import hash_function

A = np.arange(8)


def test_reshape_changes_the_hash():
    assert hash_function(A.reshape(2, 4)) != hash_function(A.reshape(4, 2))
    assert hash_function(A) != hash_function(A.reshape(8, 1))
    assert hash_function(np.zeros((0, 3))) != hash_function(np.zeros((3, 0)))


def test_dtype_changes_the_hash():
    assert hash_function(np.array([True, False])) != hash_function(
        np.array([1, 0], dtype=np.int8)
    )
    assert hash_function(np.array([1065353216], "<i4")) != hash_function(
        np.array([1.0], "<f4")
    )
    assert hash_function(np.array([1], "M8[s]")) != hash_function(
        np.array([1], "M8[D]")
    )
    assert hash_function(np.zeros(2, dtype=[("x", "<i4")])) != hash_function(
        np.zeros(2, dtype=[("y", "<i4")])
    )


def test_byte_order_changes_the_hash():
    big = np.array([1], ">i4")
    little = np.array([16777216], "<i4")
    assert big.tobytes() == little.tobytes()
    assert hash_function(big) != hash_function(little)


@pytest.mark.parametrize(
    "view",
    [
        np.asfortranarray(A.reshape(2, 4)),
        np.repeat(A, 2)[::2].reshape(2, 4),
        np.ascontiguousarray(A.reshape(2, 4)[::-1])[::-1],
    ],
)
def test_memory_layout_does_not_change_the_hash(view):
    np.testing.assert_array_equal(view, A.reshape(2, 4))
    assert not view.flags.c_contiguous
    assert hash_function(view) == hash_function(A.reshape(2, 4))


def test_zero_dimensional_arrays():
    assert hash_function(np.array(5)) == hash_function(np.array(5))
    assert hash_function(np.array(5)) != hash_function(np.array([5]))
    assert hash_function(np.array(5, "<i4")) != hash_function(np.array(5, "<i8"))
    assert hash_function(np.array(5)) != hash_function(np.int64(5))


def test_numpy_scalars_key_their_dtype():
    assert hash_function(np.datetime64(1, "s")) != hash_function(np.datetime64(1, "D"))
    assert hash_function(np.timedelta64(1, "s")) != hash_function(
        np.timedelta64(1, "ms")
    )
    void_x = np.zeros(1, dtype=[("x", "<i4")])[0]
    void_y = np.zeros(1, dtype=[("y", "<i4")])[0]
    assert hash_function(void_x) != hash_function(void_y)


def test_object_arrays_hash_their_elements_deterministically():
    def make():
        return np.array(["".join("ab"), {"k": 1}, None, 1.5], dtype=object)

    assert hash_function(make()) == hash_function(make())
    assert hash_function(make().reshape(2, 2)) != hash_function(make())
    assert hash_function(np.array([1, 2], dtype=object)) != hash_function(
        np.array([1, 2])
    )


def test_masked_array_keys_its_shape():
    assert hash_function(np.ma.masked_array(A.reshape(2, 4))) != hash_function(
        np.ma.masked_array(A.reshape(4, 2))
    )


@python.define
def Shape(x: ty.Any) -> tuple:
    return tuple(x.shape)


def test_cached_task_does_not_serve_another_shape(tmp_path):
    wide = np.ma.masked_array(A.reshape(2, 4))
    tall = np.ma.masked_array(A.reshape(4, 2))
    assert digest(wide).startswith("py@1:")
    with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
        assert sub(Shape(x=wide)).outputs.out == (2, 4)
        assert sub(Shape(x=tall)).outputs.out == (4, 2)


STRUCT = np.dtype([("a", "<i4"), ("b", "<i4"), ("c", "<i4")])
UNION = np.dtype({"names": ["x", "y"], "formats": ["<i4", "<f4"], "offsets": [0, 0]})


def test_multi_field_view_hashes_its_fields_and_offsets():
    s = np.arange(6, dtype="<i4").view(STRUCT)
    view = s[["c", "a"]]
    assert hash_function(view) == hash_function(s.copy()[["c", "a"]])
    assert hash_function(view) != hash_function(s[["a", "c"]])
    assert hash_function(view[0]) != hash_function(s[["a", "c"]][0])


def test_union_dtype_hashes_its_offsets():
    union = np.zeros(2, dtype=UNION)
    packed = np.zeros(2, dtype=[("x", "<i4"), ("y", "<f4")])
    assert hash_function(union) == hash_function(np.zeros(2, dtype=UNION))
    assert hash_function(union) != hash_function(packed)
