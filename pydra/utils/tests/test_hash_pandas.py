"""The ``py@1`` hash of a pandas value keys its dtype, labels and values."""

import copy
import subprocess
import sys

import pytest

from pydra.utils.hash import hash_function

pd = pytest.importorskip("pandas")


@pytest.mark.parametrize(
    "a, b",
    [
        (pd.Series([1, 0]), pd.Series([True, False])),
        (pd.Series([1, 2], index=[0, 1]), pd.Series([1, 2], index=[5, 6])),
        (pd.Series([1, 2], name="a"), pd.Series([1, 2], name="b")),
        (pd.DataFrame({"a": [1]}), pd.DataFrame({"b": [1]})),
        (
            pd.DataFrame({"a": [1, 2], "b": [3, 4]}),
            pd.DataFrame({"a": [1, 3], "b": [2, 4]}),
        ),
        (
            pd.Series(pd.Categorical(["a"], categories=["a", "b"])),
            pd.Series(pd.Categorical(["a"], categories=["a"])),
        ),
        (
            pd.Series(pd.to_datetime(["2020-01-01"]).tz_localize("UTC")),
            pd.Series(pd.to_datetime(["2021-01-01"]).tz_localize("UTC")),
        ),
        (pd.Series([1, None], dtype="Int64"), pd.Series([1, 0], dtype="Int64")),
        (pd.Index([1, 2]), pd.Index([1, 2], name="i")),
    ],
)
def test_pandas_values_key_dtype_shape_and_labels(a, b):
    assert hash_function(a) != hash_function(b)
    assert hash_function(a) == hash_function(a.copy(deep=True))


def test_a_registered_pandas_serializer_is_kept():
    script = (
        "import pandas as pd\n"
        "from pydra.utils.hash import Cache, bytes_repr, hash_function, register_serializer\n"
        "register_serializer(pd.DataFrame)(lambda obj, cache: iter([b'mine']))\n"
        "hash_function(pd.Series([1]))\n"
        "assert b''.join(bytes_repr(pd.DataFrame({'a': [1]}), Cache())) == b'mine'\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_a_serializer_on_a_pandas_base_class_is_kept():
    script = (
        "import pandas as pd\n"
        "from pandas.core.generic import NDFrame\n"
        "from pydra.utils.hash import Cache, bytes_repr, hash_function, register_serializer\n"
        "register_serializer(NDFrame)(lambda obj, cache: iter([b'mine']))\n"
        "hash_function(object())\n"
        "assert b''.join(bytes_repr(pd.Series([1]), Cache())) == b'mine'\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize(
    "a, b",
    [
        (pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-01")),
        (pd.Timestamp("2020-01-01", tz="UTC"), pd.Timestamp("2020-01-01", tz="CET")),
        (pd.Timedelta(1), pd.Timedelta(2)),
        (
            pd.Series([pd.Timestamp("2020-01-01"), "x"], dtype=object),
            pd.Series([pd.Timestamp("2021-01-01"), "x"], dtype=object),
        ),
        (
            pd.Series([pd.Timedelta(1), "x"], dtype=object),
            pd.Series([pd.Timedelta(2), "x"], dtype=object),
        ),
    ],
)
def test_pandas_scalars_hash_by_value(a, b):
    assert hash_function(a) != hash_function(b)
    assert hash_function(a) == hash_function(copy.copy(a))


_TAG_DTYPE = '''
import numpy as np
import pandas as pd


class TagDtype(pd.Int64Dtype):
    """An extension dtype with the default ``object.__repr__``"""

    name = "tag64"
    unit = "m"
    _metadata = ("unit",)
    __repr__ = object.__repr__

    @classmethod
    def construct_array_type(cls):
        return TagArray


class SecondsDtype(TagDtype):
    """`TagDtype` under its name, differing only in its metadata"""

    unit = "s"


SecondsDtype.__name__ = SecondsDtype.__qualname__ = "TagDtype"


class TagArray(pd.arrays.IntegerArray):
    dtype_class = TagDtype

    @property
    def dtype(self):
        return self.dtype_class()


class SecondsArray(TagArray):
    dtype_class = SecondsDtype


def series(array=TagArray):
    return pd.Series(array(np.array([1, 2]), np.array([False, False])))
'''

_PRINT_HASH = (
    "import sys; sys.path.insert(0, sys.argv[1])\n"
    "from tagdtype import series\n"
    "from pydra.utils.hash import hash_function\n"
    "print(hash_function(series()))\n"
)


def test_an_extension_dtype_hashes_the_same_in_every_process(tmp_path):
    (tmp_path / "tagdtype.py").write_text(_TAG_DTYPE)
    hashes = [
        subprocess.run(
            [sys.executable, "-c", _PRINT_HASH, str(tmp_path)],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        ).stdout.strip()
        for _ in range(2)
    ]
    assert hashes[0] == hashes[1]


def test_an_extension_dtype_keys_its_metadata(tmp_path, monkeypatch):
    (tmp_path / "tagdtype.py").write_text(_TAG_DTYPE)
    monkeypatch.syspath_prepend(str(tmp_path))
    tagdtype = __import__("tagdtype")
    assert hash_function(tagdtype.series()) != hash_function(
        tagdtype.series(tagdtype.SecondsArray)
    )
