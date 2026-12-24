import ast
import gc
import importlib
import importlib.util
import json
import linecache
import re
import os
import subprocess
import sys
import textwrap
import time
import types
import uuid
import weakref
import zipfile
from concurrent.futures import ThreadPoolExecutor
from hashlib import blake2b
from pathlib import Path, PurePosixPath
from unittest import mock
import attrs
import cloudpickle
import numpy
import pytest
import typing as ty
from fileformats.application import Zip, Json, Yaml
from fileformats.text import TextFile
from pydra.utils import hash as hash_module
from pydra.utils.hash import (
    TIMESTAMP_RESOLUTION_NS,
    Cache,
    bytes_repr,
    hash_object,
    register_serializer,
    PersistentCache,
)
import shutil
import random
from fileformats.generic import Directory, File
from pydra.utils.hash import hash_function, type_digest
from pydra.utils.tests.utils import (
    Concatenate,
    OtherSpecificFuncTask,
    SpecificFuncTask,
)


def test_hash_file(tmpdir):
    outdir = Path(tmpdir)
    with open(outdir / "test.file", "w") as fp:
        fp.write("test")
    assert (
        hash_function(File(outdir / "test.file")) == "a372c0b478b3f750b57a4e6a1c4042ce"
    )


def test_hashfun_float():
    import math

    pi_50 = 3.14159265358979323846264338327950288419716939937510
    pi_15 = 3.141592653589793
    pi_10 = 3.1415926536
    # comparing for x that have the same x.as_integer_ratio()
    assert (
        math.pi.as_integer_ratio()
        == pi_50.as_integer_ratio()
        == pi_15.as_integer_ratio()
    )
    assert hash_function(math.pi) == hash_function(pi_15) == hash_function(pi_50)
    # comparing for x that have different x.as_integer_ratio()
    assert math.pi.as_integer_ratio() != pi_10.as_integer_ratio()
    assert hash_function(math.pi) != hash_function(pi_10)


def test_hash_function_dict():
    dict1 = {"a": 10, "b": 5}
    dict2 = {"b": 5, "a": 10}
    assert hash_function(dict1) == hash_function(dict2)


def test_hash_function_list_tpl():
    lst = [2, 5.6, "ala"]
    tpl = (2, 5.6, "ala")
    assert hash_function(lst) != hash_function(tpl)


def test_hash_function_list_dict():
    lst = [2, {"a": "ala", "b": 1}]
    hash_function(lst)


def test_hash_function_files(tmp_path: Path):
    file_1 = tmp_path / "file_1.txt"
    file_2 = tmp_path / "file_2.txt"
    file_1.write_text("hello")
    file_2.write_text("hello")

    assert hash_function(File(file_1)) == hash_function(File(file_2))


def test_hash_function_dir_and_files_list(tmp_path: Path):
    dir1 = tmp_path / "foo"
    dir2 = tmp_path / "bar"
    for d in (dir1, dir2):
        d.mkdir()
        for i in range(3):
            f = d / f"{i}.txt"
            f.write_text(str(i))

    assert hash_function(Directory(dir1)) == hash_function(Directory(dir2))
    file_list1: ty.List[File] = [File(f) for f in dir1.iterdir()]
    file_list2: ty.List[File] = [File(f) for f in dir2.iterdir()]
    assert hash_function(file_list1) == hash_function(file_list2)


def test_hash_function_files_mismatch(tmp_path: Path):
    file_1 = tmp_path / "file_1.txt"
    file_2 = tmp_path / "file_2.txt"
    file_1.write_text("hello")
    file_2.write_text("hi")

    assert hash_function(File(file_1)) != hash_function(File(file_2))


def test_hash_function_nested(tmp_path: Path):
    dpath = tmp_path / "dir"
    dpath.mkdir()
    hidden = dpath / ".hidden"
    nested = dpath / "nested"
    hidden.mkdir()
    nested.mkdir()
    file_1 = dpath / "file_1.txt"
    file_2 = hidden / "file_2.txt"
    file_3 = nested / ".file_3.txt"
    file_4 = nested / "file_4.txt"

    for fx in [file_1, file_2, file_3, file_4]:
        fx.write_text(str(random.randint(0, 1000)))

    nested_dir = Directory(dpath)

    orig_hash = nested_dir.hash()

    nohidden_hash = nested_dir.hash(ignore_hidden_dirs=True, ignore_hidden_files=True)
    nohiddendirs_hash = nested_dir.hash(ignore_hidden_dirs=True)
    nohiddenfiles_hash = nested_dir.hash(ignore_hidden_files=True)

    assert orig_hash != nohidden_hash
    assert orig_hash != nohiddendirs_hash
    assert orig_hash != nohiddenfiles_hash

    os.remove(file_3)
    assert nested_dir.hash() == nohiddenfiles_hash
    shutil.rmtree(hidden)
    assert nested_dir.hash() == nohidden_hash


@pytest.fixture
def hasher():
    yield blake2b(digest_size=16, person=b"pydra-hash")


def join_bytes_repr(obj):
    return b"".join(bytes_repr(obj, Cache()))


def test_bytes_repr_builtins():
    # Can't beat repr for some
    assert join_bytes_repr(None) == b"None"
    assert join_bytes_repr(Ellipsis) == b"Ellipsis"
    assert join_bytes_repr(True) == b"True"
    assert join_bytes_repr(False) == b"False"
    assert join_bytes_repr(range(1)) == b"range(0, 1)"
    assert join_bytes_repr(range(-1, 10, 2)) == b"range(-1, 10, 2)"
    # String types
    assert join_bytes_repr(b"abc") == b"bytes:3:abc"
    assert join_bytes_repr("abc") == b"str:3:abc"
    # Little-endian, 64-bit signed integer
    assert join_bytes_repr(123) == b"int:\x7b\x00\x00\x00\x00\x00\x00\x00"
    # ASCII string representation of a Python "long" integer
    assert join_bytes_repr(12345678901234567890) == b"long:20:12345678901234567890"
    # Float uses little-endian double-precision format
    assert join_bytes_repr(1.0) == b"float:\x00\x00\x00\x00\x00\x00\xf0?"
    # Complex concatenates two floats
    complex_repr = join_bytes_repr(0.0 + 0j)
    assert complex_repr == b"complex:" + bytes(16)
    # Dicts are sorted by key, and values are hashed
    dict_repr = join_bytes_repr({"b": "c", "a": 0})
    assert re.match(rb"dict:{str:1:a=.{16},str:1:b=.{16},}$", dict_repr)
    # Lists and tuples concatenate hashes of their contents
    list_repr = join_bytes_repr([1, 2, 3])
    assert re.match(rb"list:\(.{48}\)$", list_repr)
    tuple_repr = join_bytes_repr((1, 2, 3))
    assert re.match(rb"tuple:\(.{48}\)$", tuple_repr)
    # Sets sort, hash and concatenate their contents
    set_repr = join_bytes_repr({1, 2, 3})
    assert re.match(rb"set:{.{48}}$", set_repr)
    # Sets sort, hash and concatenate their contents
    fset_repr = join_bytes_repr(frozenset((1, 2, 3)))
    assert re.match(rb"frozenset:{.{48}}$", fset_repr)
    # Slice fields can be anything, so hash contents
    slice_repr = join_bytes_repr(slice(1, 2, 3))
    assert re.match(rb"slice\(.{48}\)$", slice_repr)


@pytest.mark.parametrize(
    "obj,expected",
    [
        ("abc", "bc6289a80ec21621f20dea1907cc8b9a"),
        (b"abc", "29ddaec80d4b3baba945143faa4c9e96"),
        (1, "6dc1db8d4dcdd8def573476cbb90cce0"),
        (12345678901234567890, "2b5ba668c1e8ea4902361b8d81e53074"),
        (1.0, "29492927b2e505840235e15a5be9f79a"),
        ({"b": "c", "a": 0}, "04e5c65ec2269775d3b9ccecaf10da38"),
        ([1, 2, 3], "2f8902ff90f63d517bd6f6e6111e15b8"),
        ((1, 2, 3), "054a7b31c29e7875a6f83ff1dcb4841b"),
    ],
)
def test_hash_object_known_values(obj: object, expected: str):
    # Regression test to avoid accidental changes to hash_object
    # We may update this, but it will indicate that users should
    # expect cache directories to be invalidated
    assert hash_object(obj).hex() == expected


def _path_repr(path) -> bytes:
    """A path is its string, as RFC 0004 section 6.2 digests it: ``{"$path": <str>}``"""
    return b'{"$path":' + json.dumps(os.fspath(path)).encode() + b"}"


def test_pathlike_reprs(tmp_path):
    # Directory
    assert join_bytes_repr(tmp_path) == _path_repr(tmp_path)
    # Non-existent file
    empty_file = tmp_path / "empty"
    assert join_bytes_repr(empty_file) == _path_repr(empty_file)
    # Existent file
    empty_file.touch()
    assert join_bytes_repr(empty_file) == _path_repr(empty_file)

    class MyPathLike:
        def __fspath__(self):
            return "/tmp"

    # the class, and its module, are not part of the value
    assert join_bytes_repr(MyPathLike()) == _path_repr("/tmp")
    assert join_bytes_repr(PurePosixPath("/tmp")) == _path_repr("/tmp")


def test_pathlike_with_a_lone_surrogate_has_no_repr():
    with pytest.raises(UnicodeEncodeError):
        join_bytes_repr(Path("bad\udcffname"))


def test_hash_pathlikes(tmp_path, hasher):
    # Directory
    h = hasher.copy()
    h.update(_path_repr(tmp_path))
    assert hash_object(tmp_path) == h.digest()

    # Non-existent file
    empty_file = tmp_path / "empty"
    h = hasher.copy()
    h.update(_path_repr(empty_file))
    assert hash_object(empty_file) == h.digest()

    # Existent file: the same digest as when it did not exist
    empty_file.touch()
    assert hash_object(empty_file) == h.digest()

    class MyPathLike:
        def __fspath__(self):
            return "/tmp"

    h = hasher.copy()
    h.update(_path_repr("/tmp"))
    assert hash_object(MyPathLike()) == h.digest()


def test_bytes_repr_custom_obj():
    class MyClass:
        def __init__(self, x):
            self.x = x

    obj_repr = join_bytes_repr(MyClass(1))
    assert re.match(rb".*\.MyClass:{class@1:[0-9a-f]{64},str:1:x=.{16},}", obj_repr)


def test_bytes_repr_slots_obj():
    class MyClass:
        __slots__ = ("x",)

        def __init__(self, x):
            self.x = x

    obj_repr = join_bytes_repr(MyClass(1))
    assert re.match(rb".*\.MyClass:{class@1:[0-9a-f]{64},str:1:x=.{16},}", obj_repr)


def test_bytes_repr_attrs_slots():
    @attrs.define
    class MyClass:
        x: int

    obj_repr = join_bytes_repr(MyClass(1))
    assert re.match(rb".*\.MyClass:{class@1:[0-9a-f]{64},str:1:x=.{16},}", obj_repr)


def test_bytes_repr_attrs_no_slots():
    @attrs.define(slots=False)
    class MyClass:
        x: int

    obj_repr = join_bytes_repr(MyClass(1))
    assert re.match(rb".*\.MyClass:{class@1:[0-9a-f]{64},str:1:x=.{16},}", obj_repr)


def test_bytes_repr_type1():
    obj_repr = join_bytes_repr(Path)
    assert obj_repr == b"type:(pathlib.Path)"


def test_bytes_repr_type1a():
    obj_repr = join_bytes_repr(Zip[Json])
    assert obj_repr == rb"type:(mime-like:(application/json+zip))"


def test_bytes_repr_type2():
    T = ty.TypeVar("T")

    class MyClass(ty.Generic[T]):
        a: int
        b: str

        def method(self, f: float) -> float:
            return f + 1

    obj_repr = join_bytes_repr(MyClass[int])
    assert re.match(
        (
            rb"type:\(origin:\(type:\(.*\.MyClass,class:\(class@1:[0-9a-f]{64}\)\)\),"
            rb"args:\(type:\(builtins.int\)\)\)"
        ),
        obj_repr,
    )


def type_token(tp) -> bytes:
    """The digest of a type as it appears inside another type's bytes"""
    return type_digest(tp).removeprefix("type@1:").encode()


def union_repr(*members) -> bytes:
    """A union is the sorted digests of its members, so its spelling and the Python
    minor do not matter"""
    return b"type:(union:(" + b",".join(sorted(type_token(m) for m in members)) + b"))"


def test_bytes_special_form1():
    assert join_bytes_repr(ty.Union[int, float]) == union_repr(int, float)
    assert join_bytes_repr(ty.Union[float, int]) == union_repr(int, float)


@pytest.mark.skipif(condition=sys.version_info < (3, 10), reason="requires python3.10")
def test_bytes_special_form1a():
    assert join_bytes_repr(int | float) == union_repr(int, float)
    assert join_bytes_repr(float | int) == join_bytes_repr(ty.Union[int, float])


def test_bytes_special_form2():
    obj_repr = join_bytes_repr(ty.Any)
    assert re.match(rb"type:\(typing.Any\)", obj_repr)


def test_bytes_special_form3():
    assert join_bytes_repr(ty.Optional[Path]) == union_repr(Path, type(None))


@pytest.mark.skipif(condition=sys.version_info < (3, 10), reason="requires python3.10")
def test_bytes_special_form3a():
    assert join_bytes_repr(Path | None) == join_bytes_repr(ty.Optional[Path])


def test_bytes_special_form4():
    obj_repr = join_bytes_repr(ty.Type[Path])
    assert (
        obj_repr == b"type:(origin:(type:(builtins.type)),args:(type:(pathlib.Path)))"
    )


def test_bytes_special_form5():
    obj_repr = join_bytes_repr(ty.Callable[[Path, int], ty.Tuple[float, str]])
    assert obj_repr == (
        b"type:(origin:(type:(collections.abc.Callable)),args:(list:(type:(pathlib.Path)"
        b"type:(builtins.int))type:(origin:(type:(builtins.tuple)),"
        b"args:(type:(builtins.float)type:(builtins.str)))))"
    )


def test_bytes_special_form6():
    obj_repr = join_bytes_repr(ty.Tuple[float, ...])
    assert obj_repr == (
        b"type:(origin:(type:(builtins.tuple)),args:(type:(builtins.float)type:(...)))"
    )


def test_recursive_object():
    a = []
    b = [a]
    a.append(b)

    obj_repr = join_bytes_repr(a)
    assert re.match(rb"list:\(.{16}\)$", obj_repr)

    # Objects are structurally equal, but not the same object
    assert hash_object(a) == hash_object(b)


def test_multi_object():
    # Including the same object multiple times in a list
    # should produce the same hash each time it is encountered
    set1 = {1, 2, 3}
    set2 = {4, 5, 6}
    listA = [set1, set2, set1]
    listB = [set1, set2, set2]

    reprA = join_bytes_repr(listA)
    reprB = join_bytes_repr(listB)
    assert re.match(rb"list:\((.{16})(.{16})\1\)$", reprA)
    assert re.match(rb"list:\((.{16})(.{16})\2\)$", reprB)


def test_magic_method():
    class MyClass:
        def __init__(self, x):
            self.x = x

        def __bytes_repr__(self, cache):
            yield b"x"

    assert join_bytes_repr(MyClass(1)) == b"x"


def test_registration():
    # WARNING: This test appends to a registry that cannot be restored
    # to previous state.
    class MyClass:
        def __init__(self, x):
            self.x = x

    @register_serializer
    def _(obj: MyClass, cache: Cache):
        yield b"x"

    assert join_bytes_repr(MyClass(1)) == b"x"


def test_registration_conflict():
    # Verify the order of precedence: class/superclass registration, __bytes_repr__, protocols
    #
    # WARNING: This test appends to a registry that cannot be restored
    # to previous state.
    class MyClass:
        def __init__(self, x):
            self.x = x

        def __fspath__(self):
            return "pathlike"

    assert join_bytes_repr(MyClass(1)) == _path_repr("pathlike")

    class MyNewClass(MyClass):
        def __bytes_repr__(self, cache: Cache):
            yield b"bytes_repr"

    assert join_bytes_repr(MyNewClass(1)) == b"bytes_repr"

    @register_serializer
    def _(obj: MyClass, cache: Cache):
        yield b"serializer"

    assert join_bytes_repr(MyClass(1)) == b"serializer"

    register_serializer(MyNewClass, _)

    assert join_bytes_repr(MyNewClass(1)) == b"serializer"


@pytest.fixture
def cache_path(tmp_path):
    cache_path = tmp_path / "hash-cache"
    cache_path.mkdir()
    return cache_path


@pytest.fixture
def text_file(tmp_path):
    text_file_path = tmp_path / "text-file.txt"
    text_file_path.write_text("foo")
    return TextFile(text_file_path)


@pytest.fixture
def settled(monkeypatch):
    """Hashes as if every file written so far was last changed long enough ago to be cached.
    The clock is an hour ahead of this host's, past any skew between it and the file server
    that stamps a network file system's times."""
    monkeypatch.setattr(
        hash_module,
        "time_ns",
        lambda: time.time_ns() + TIMESTAMP_RESOLUTION_NS + 3600 * 10**9,
    )


def _hash_when_changed(monkeypatch, fileset, cache_path):
    """Hashes ``fileset`` at the instant its file was last changed"""
    st = fileset.fspath.stat()
    monkeypatch.setattr(
        hash_module, "time_ns", lambda: max(st.st_mtime_ns, st.st_ctime_ns)
    )
    return hash_object(fileset, persistent_cache=cache_path)


def _rewrite(path, text, mtime_ns):
    path.write_text(text)
    os.utime(path, ns=(mtime_ns, mtime_ns))


def test_persistent_hash_cache_skips_recently_changed_files(
    monkeypatch, cache_path, text_file
):
    hsh = _hash_when_changed(monkeypatch, text_file, cache_path)
    assert list(cache_path.iterdir()) == []
    assert hsh == hash_object(text_file, persistent_cache=cache_path)


def test_persistent_hash_cache_rewrite_within_timestamp_resolution(
    monkeypatch, cache_path, text_file
):
    mtime_ns = text_file.fspath.stat().st_mtime_ns - 10 * TIMESTAMP_RESOLUTION_NS
    _rewrite(text_file.fspath, "hello", mtime_ns)
    first = _hash_when_changed(monkeypatch, text_file, cache_path)
    _rewrite(text_file.fspath, "world", mtime_ns)
    assert text_file.fspath.stat().st_mtime_ns == mtime_ns
    assert _hash_when_changed(monkeypatch, text_file, cache_path) != first


class _Stat:
    """A stat result with some fields replaced"""

    def __init__(self, st, **fields):
        self._st = st
        self._fields = fields

    def __getattr__(self, name):
        return self._fields.get(name, getattr(self._st, name))


def _poison_cached_hash(cache_path, fileset):
    """Replace the one cached hash, so a cache hit returns b"poisoned" """
    hash_object(fileset, persistent_cache=cache_path)
    (entry,) = cache_path.iterdir()
    entry.write_bytes(b"poisoned")
    assert hash_object(fileset, persistent_cache=cache_path) == b"poisoned"


@pytest.mark.parametrize("field", ["st_size", "st_ino", "st_mtime_ns", "st_ctime_ns"])
def test_persistent_hash_cache_key_has_each_stat_field(
    monkeypatch, settled, cache_path, text_file, field
):
    _poison_cached_hash(cache_path, text_file)
    target = os.stat(text_file.fspath)
    fstat = os.fstat

    def altered_fstat(fd):
        st = fstat(fd)
        if (st.st_dev, st.st_ino) != (target.st_dev, target.st_ino):
            return st
        return _Stat(st, **{field: getattr(st, field) - 1})

    monkeypatch.setattr(os, "fstat", altered_fstat)
    assert hash_object(text_file, persistent_cache=cache_path) != b"poisoned"
    assert len(list(cache_path.iterdir())) == 2


def test_persistent_hash_cache_ignores_stale_stat(
    monkeypatch, settled, cache_path, text_file
):
    path = text_file.fspath
    stale = os.stat(path)
    _poison_cached_hash(cache_path, text_file)
    _rewrite(path, "rewritten elsewhere", stale.st_mtime_ns)
    stat = os.stat
    monkeypatch.setattr(
        os,
        "stat",
        lambda p, *a, **kw: stale if os.fspath(p) == str(path) else stat(p, *a, **kw),
    )
    assert path.stat() is stale
    assert hash_object(text_file, persistent_cache=cache_path) != b"poisoned"


def test_persistent_hash_cache_directory_keyed_on_contents(
    settled, cache_path, tmp_path
):
    root = tmp_path / "dir"
    (root / "sub").mkdir(parents=True)
    nested = root / "sub" / "nested.txt"
    nested.write_text("foo")
    directory = Directory(root)
    root_stat = root.stat()
    _poison_cached_hash(cache_path, directory)
    _rewrite(nested, "longer", nested.stat().st_mtime_ns)
    assert root.stat().st_mtime_ns == root_stat.st_mtime_ns
    assert hash_object(directory, persistent_cache=cache_path) != b"poisoned"
    assert len(list(cache_path.iterdir())) == 2


@pytest.mark.timeout(30)
def test_persistent_hash_cache_ignores_a_stray_lock(settled, cache_path, text_file):
    """A lock file left beside a cache entry by another host (as the earlier
    ``SoftFileLock`` wrote it) does not block hashing: entries are written atomically
    and no lock is taken."""
    hsh = hash_object(text_file, persistent_cache=cache_path)
    (entry,) = cache_path.iterdir()
    entry.unlink()
    entry.with_suffix(".lock").write_text("999999\nsome-other-host.example.org\n")
    assert hash_object(text_file, persistent_cache=cache_path) == hsh
    assert entry.read_bytes() == hsh
    assert not [p for p in cache_path.iterdir() if p.name.endswith(".tmp")]


def test_persistent_hash_cache(settled, cache_path, text_file):
    """
    Test the persistent hash cache with a text file

    The cache is used to store the hash of the text file, and the hash is
    retrieved from the cache when the file is unchanged.
    """
    # Test hash is stable between calls
    hsh = hash_object(text_file, persistent_cache=cache_path)
    assert hsh == hash_object(text_file, persistent_cache=cache_path)

    # Test that cached hash has been used by explicitly modifying it and seeing that the
    # hash is the same as the modified hash
    cache_files = list(cache_path.iterdir())
    assert len(cache_files) == 1
    modified_hash = "modified".encode()
    cache_files[0].write_bytes(modified_hash)
    assert hash_object(text_file, persistent_cache=cache_path) == modified_hash

    # Test that changes to the text file result in new hash
    text_file.fspath.write_text("bar")
    os.utime(
        text_file.fspath, (0, text_file.fspath.stat().st_mtime - 10)
    )  # distinct mtime
    assert hash_object(text_file, persistent_cache=cache_path) != modified_hash
    assert len(list(cache_path.iterdir())) == 2


def test_persistent_hash_cache_cleanup1(settled, cache_path, text_file):
    """
    Test the persistent hash is cleaned up after use if the periods between cleanups
    is greater than the environment variable PYDRA_HASH_CACHE_CLEANUP_PERIOD
    """
    with mock.patch.dict(
        os.environ,
        {
            "PYDRA_HASH_CACHE": str(cache_path),
            "PYDRA_HASH_CACHE_CLEANUP_PERIOD": "-100",
        },
    ):
        persistent_cache = PersistentCache()
    hash_object(text_file, persistent_cache=persistent_cache)
    assert len(list(cache_path.iterdir())) == 1
    persistent_cache.clean_up()
    assert len(list(cache_path.iterdir())) == 0


def test_persistent_hash_cache_cleanup2(settled, cache_path, text_file):
    """
    Test the persistent hash is cleaned up after use if the periods between cleanups
    is greater than the explicitly provided cleanup_period
    """
    persistent_cache = PersistentCache(cache_path, cleanup_period=-100)
    hash_object(text_file, persistent_cache=persistent_cache)
    assert len(list(cache_path.iterdir())) == 1
    persistent_cache.clean_up()
    assert len(list(cache_path.iterdir())) == 0


def test_persistent_hash_cache_not_dir(text_file):
    """
    Test that an error is raised if the provided cache path is not a directory
    """
    with pytest.raises(ValueError, match="not a directory"):
        PersistentCache(text_file.fspath)


def test_unhashable():
    """
    Test that an error is raised if an unhashable object is provided
    """

    class A:
        def __bytes_repr__(self, cache: Cache) -> ty.Generator[bytes, None, None]:
            raise TypeError("unhashable")

        def __repr__(self):
            return "A()"

    # hash_object(A())

    with pytest.raises(
        TypeError,
        match=(
            r"unhashable\nand therefore cannot hash `A\(\)` of type `.*\.test_hash\.A`"
        ),
    ):
        hash_object(A())


def test_hash_task(tmp_path):
    """
    Test that the hash of a task is consistent across runs
    """

    concatenate1 = Concatenate()
    concatenate2 = Concatenate()

    assert hash_function(concatenate1) == hash_function(concatenate2)


def test_bytes_repr_annotated_type():
    """The metadata of annotated types doesn't change the hash"""

    @attrs.define(frozen=True)
    class Marker:
        format: type

    annotated = ty.Annotated[ty.Union[Json, Yaml], Marker(Json)]
    assert hash_function(annotated) == hash_function(ty.Union[Json, Yaml])
    assert hash_function(annotated) == hash_function(
        ty.Annotated[ty.Union[Json, Yaml], Marker(Yaml)]
    )
    assert hash_function(ty.List[annotated]) == hash_function(
        ty.List[ty.Union[Json, Yaml]]
    )
    assert hash_function(annotated) != hash_function(ty.Union[Json, TextFile])


def _adder(k):
    def add(x):
        return x + k

    return add


def test_hash_function_closure():
    """Functions with the same source but different captured values hash differently"""
    assert hash_function(_adder(1)) == hash_function(_adder(1))
    assert hash_function(_adder(1)) != hash_function(_adder(2))
    assert hash_function(_adder(SpecificFuncTask)) != hash_function(
        _adder(OtherSpecificFuncTask)
    )


def test_hash_function_closure_values_hash_by_value():
    """A captured dict or array is hashed by its value, like any input"""
    assert hash_function(_adder({"a": 1})) == hash_function(_adder({"a": 1}))
    assert hash_function(_adder({"a": 1})) != hash_function(_adder({"a": 2}))
    assert hash_function(_adder(numpy.arange(3))) == hash_function(
        _adder(numpy.arange(3))
    )
    assert hash_function(_adder(numpy.arange(3))) != hash_function(
        _adder(numpy.arange(4))
    )


def test_hash_function_unhashable_closure():
    """A captured value that cannot be hashed fails the hash, naming the value"""

    class A:
        def __bytes_repr__(self, cache):
            raise TypeError("unhashable")

    with pytest.raises(TypeError, match=r"unhashable\nin 'k', captured by function"):
        hash_object(_adder(A()))


_HASH_IN_SUBPROCESS = (
    "import sys, cloudpickle; from pydra.utils.hash import hash_function; "
    "print(hash_function(cloudpickle.loads(sys.stdin.buffer.read())))"
)


def test_hash_function_pickled_by_value():
    """A function hashed, then pickled by value, keeps its hash in another process
    that cannot load its module. cloudpickle 3.1.3 sets co_filename to
    '<dynamic-code>' on the code, so the hash comes from the
    encoding carried on the function"""
    func = _adder(3)
    expected = hash_function(func)
    module = sys.modules[func.__module__]
    cloudpickle.register_pickle_by_value(module)
    try:
        payload = cloudpickle.dumps(func)
    finally:
        cloudpickle.unregister_pickle_by_value(module)
    result = subprocess.run(
        [sys.executable, "-c", _HASH_IN_SUBPROCESS],
        input=payload,
        capture_output=True,
        check=True,
        env={**os.environ, "PYTHONHASHSEED": "random"},
    )
    assert result.stdout.decode().strip() == expected


def _define(tmp_path: Path, source: str, name: str = "f"):
    """Load `name` from `source`, written to a new module file under `tmp_path`"""
    module_name = f"_fh_{len(list(tmp_path.iterdir()))}"
    path = tmp_path / f"{module_name}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


_BASE_SOURCE = """
def deco(func):
    return func

@deco
def f(a: int, b: int = 1) -> int:
    @deco
    def g(x):
        return x * 2
    c = a + b
    return g(c)
"""


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param(
            _BASE_SOURCE.replace(
                "    c = a + b", "    # comment\n    c = a + b  # sum"
            ),
            id="comments",
        ),
        pytest.param(
            _BASE_SOURCE.replace("b: int = 1", "b: int=1").replace(
                "c = a + b", "c = (a +\n         b)"
            ),
            id="formatting",
        ),
        pytest.param(
            _BASE_SOURCE.replace("-> int:\n", '-> int:\n    """Doc"""\n'),
            id="docstring",
        ),
        pytest.param(
            _BASE_SOURCE.replace(
                "(a: int, b: int = 1) -> int", '(a: float, b: "str" = 1) -> "float"'
            ),
            id="annotations",
        ),
        pytest.param(
            _BASE_SOURCE.replace("def f(", "def h(") + "f = h\n",
            id="name",
        ),
        pytest.param(
            "import os\n\n\nclass A:\n    pass\n" + _BASE_SOURCE, id="location"
        ),
        pytest.param(
            _BASE_SOURCE.replace("@deco\ndef f", "def f"), id="own-decorators"
        ),
    ],
)
def test_hash_function_unchanged(tmp_path, variant):
    """Comments, formatting, docstrings, signature annotations and the function's own
    name, location and decorators do not change its hash"""
    assert hash_function(_define(tmp_path, variant)) == hash_function(
        _define(tmp_path, _BASE_SOURCE)
    )


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param(_BASE_SOURCE.replace("x * 2", "x * 3"), id="body"),
        pytest.param(_BASE_SOURCE.replace("    @deco\n", ""), id="decorator"),
        pytest.param(_BASE_SOURCE.replace("b: int = 1", "b: int = 2"), id="default"),
        pytest.param(
            _BASE_SOURCE.replace("def g(x):", "def g(x) -> int:"),
            id="nested-annotation",
        ),
        pytest.param(
            _BASE_SOURCE.replace("def g(x):\n", 'def g(x):\n        """Doc"""\n'),
            id="nested-docstring",
        ),
        pytest.param(
            _BASE_SOURCE.replace("c = a", "d = a").replace("g(c)", "g(d)"),
            id="local-name",
        ),
    ],
)
def test_hash_function_changed(tmp_path, variant):
    """The body, default values, local names and the decorators, annotations and
    docstrings of the code a function defines change its hash"""
    assert hash_function(_define(tmp_path, variant)) != hash_function(
        _define(tmp_path, _BASE_SOURCE)
    )


def test_hash_function_lambdas_on_one_line(tmp_path):
    """Lambdas that share a source line are hashed by their own code"""
    source = "f, g, h = (lambda x: x + 1), (lambda x: x + 2), (lambda x: x + 1)\n"
    f, g, h = (_define(tmp_path, source, name) for name in "fgh")
    assert b"ast@1:" in b"".join(bytes_repr(g, Cache()))
    assert hash_function(f) != hash_function(g)
    assert hash_function(f) == hash_function(h)


def test_hash_function_encoding_tagged(tmp_path):
    """The code part is tagged by its encoding, the byte-code fallback by the Python
    version, and by the tier when the function reads references"""
    namespace: dict = {}
    exec("def f(a):\n    return a + 1\n", namespace)
    assert b"function:(ast@1:" in b"".join(
        bytes_repr(_define(tmp_path, "def f(a):\n    return a + 1\n"), Cache())
    )
    assert b"function:(module/ast@1:" in b"".join(
        bytes_repr(_define(tmp_path, _BASE_SOURCE), Cache(code_hash="module"))
    )
    version = f"bytecode@{sys.version_info[0]}.{sys.version_info[1]}:"
    assert f"function:({version}".encode() in b"".join(
        bytes_repr(namespace["f"], Cache())
    )


_CORPUS_SOURCE = '''
async def f(a, /, b, *args, c=None, d: int = 0, **kwargs) -> dict:
    """Docstring"""
    import os.path as osp
    from .. import os
    global_name = os.sep
    x: list[int] = [i * 2 for i in args if i]
    y = {k: v for k, v in kwargs.items()}
    z = {*x} | {1.5, 2j, b"raw", ..., True}
    w = (n async for n in b)
    if (m := len(x)) > 1 and not c or d is None:
        x[1:m:2] = f"{a!r:>{d}}" + f"{b=}" f"{x:{d}}" f"{x:>{d}.{d}}" f"" f"{{}}{a:}"
    try:
        await b
    except* ValueError as e:
        raise RuntimeError() from e
    else:
        pass
    finally:
        del y
    match a:
        case [1, *rest] if rest:
            pass
        case {"k": 1, **others}:
            pass
        case int(real=0) | None:
            pass
        case _:
            pass
    async with c as (p, q), d:
        async for i in b:
            continue
    while False:
        break
    class K(int, metaclass=type):
        """Class docstring"""
        attr = lambda self, *, u=1: u ** -self
    def g(*, e):
        nonlocal x
        yield from e
    return {"x": x, "y": y, "z": z, "w": w, "k": K, "g": g, "v": global_name}
'''


def test_hash_function_same_on_every_python():
    """The `ast@1` encoding of a function using most of the syntax of Python 3.11
    gives the same hash on every supported Python version"""
    encoding = hash_module.encode_ast(ast.parse(_CORPUS_SOURCE).body[0])
    assert blake2b(encoding.encode(), digest_size=16).hexdigest() == (
        "c3c9ce3c2e2549d95a4f97f92d16e554"
    )


def test_lru_cache_holds_most_recently_used():
    cache = hash_module._LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1
    cache.put("c", 3)
    assert len(cache) == 2
    assert (cache.get("a"), cache.get("b"), cache.get("c")) == (1, None, 3)


def test_hash_function_concurrently(tmp_path, monkeypatch):
    """Functions hashed from several threads while the source caches evict get the
    hashes they get serially"""
    funcs = [
        _define(tmp_path, _BASE_SOURCE.replace("x * 2", f"x * {i}")) for i in range(8)
    ]
    expected = [hash_function(f) for f in funcs]
    monkeypatch.setattr(hash_module, "_source_nodes_cache", hash_module._LRUCache(2))
    monkeypatch.setattr(hash_module, "_function_bytes_cache", hash_module._LRUCache(2))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(hash_function, funcs * 50))
    assert results == expected * 50


@pytest.fixture
def load_modules(tmp_path, monkeypatch):
    """Write modules to a new directory and import them by name, replacing those of
    the same names loaded before"""
    loaded = set()
    count = 0

    def load(sources: dict[str, str], directory: str = "") -> list[types.ModuleType]:
        nonlocal count
        count += 1
        root = tmp_path / f"v{count}"
        for name, source in sources.items():
            path = root / directory / Path(*name.split(".")).with_suffix(".py")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(source))
            for package in path.parents[: name.count(".")]:
                (package / "__init__.py").touch()
        for name in loaded:
            sys.modules.pop(name, None)
        for name in sources:
            monkeypatch.delitem(sys.modules, name, raising=False)
        monkeypatch.syspath_prepend(str(root / directory))
        importlib.invalidate_caches()
        loaded.update(n.split(".")[0] for n in sources)
        loaded.update(sources)
        return [importlib.import_module(n) for n in sources]

    yield load
    for name in loaded:
        sys.modules.pop(name, None)


_owner_of = hash_module.owner_of


@pytest.fixture(autouse=True)
def _forget_owners():
    """Modules of the same name are loaded from new directories by each test, so no
    owner is kept between them"""
    _owner_of.cache_clear()
    yield
    _owner_of.cache_clear()


@pytest.fixture
def owned_libpkg(monkeypatch):
    """``libpkg`` is owned by an installed distribution, so it is library code known
    by its name and version, not an unowned module walked as user code"""
    real = hash_module.owner_of
    monkeypatch.setattr(
        hash_module,
        "owner_of",
        lambda module: (
            ("libpkg", "1.0") if module.partition(".")[0] == "libpkg" else real(module)
        ),
    )


def _code_hash(func, code_hash: str) -> str:
    return hash_function(func, cache=Cache(code_hash=code_hash))


_TIERS = ("function", "module", "user")

_MAIN = """
import helper
from helper import g

K = {k}


def h(x):
    return x * {h}


def f(x):
    return h(x) + helper.u(x) + g(x) + K
"""

_HELPER = """
def u(x):
    return x - {u}


def g(x):
    return x + 1
"""


def _main_f(load_modules, k=1, h=2, u=3):
    main, _ = load_modules(
        {"main": _MAIN.format(k=k, h=h), "helper": _HELPER.format(u=u)}
    )
    return main.f


@pytest.mark.parametrize(
    "change,changed_at",
    [
        pytest.param({"k": 5}, _TIERS, id="global-value"),
        pytest.param({"h": 5}, ("module", "user"), id="same-module-helper"),
        pytest.param({"u": 5}, ("user",), id="other-module-helper"),
    ],
)
def test_code_hash_tiers(load_modules, change, changed_at):
    """A global value is hashed at every tier, a helper in the function's module from
    the "module" tier, and one in another user module at the "user" tier"""
    base = {t: _code_hash(_main_f(load_modules), t) for t in _TIERS}
    variant = {t: _code_hash(_main_f(load_modules, **change), t) for t in _TIERS}
    assert {t for t in _TIERS if base[t] != variant[t]} == set(changed_at)


def test_code_hash_tier_tagged(load_modules):
    """Hashes of one function at different tiers differ"""
    f = _main_f(load_modules)
    assert len({_code_hash(f, t) for t in _TIERS}) == 3
    assert b"function:(user/ast@1:" in b"".join(bytes_repr(f, Cache()))


def test_code_hash_default_from_env(load_modules, monkeypatch):
    f = _main_f(load_modules)
    monkeypatch.setenv(hash_module.CODE_HASH_ENV_VAR, "function")
    assert hash_function(f) == _code_hash(f, "function")
    monkeypatch.setenv(hash_module.CODE_HASH_ENV_VAR, "everything")
    with pytest.raises(ValueError, match="code_hash must be one of"):
        hash_function(f)


_LIB = """
def h(x):
    return x * {h}
"""

_USES_LIB = """
from libpkg.core import {name} as h


def f(x):
    return h(x)
"""


def _lib_f(load_modules, h=2, name="h"):
    _, main = load_modules(
        {"libpkg.core": _LIB.format(h=h), "uses_lib": _USES_LIB.format(name=name)},
        directory="site-packages",
    )
    return main.f


@pytest.mark.parametrize("code_hash", _TIERS)
def test_code_hash_library_by_name(load_modules, owned_libpkg, code_hash):
    """Code installed in site-packages is identified by its qualified name, never its
    code"""
    base = _code_hash(_lib_f(load_modules), code_hash)
    assert _code_hash(_lib_f(load_modules, h=5), code_hash) == base
    renamed = _LIB.replace("def h", "def k")
    _, main = load_modules(
        {"libpkg.core": renamed.format(h=2), "uses_lib": _USES_LIB.format(name="k")},
        directory="site-packages",
    )
    assert _code_hash(main.f, code_hash) != base


def test_code_hash_library_objects_by_name():
    """Library modules are referenced by their names, whatever is read from them"""

    def f(x):
        return numpy.add(numpy.mean(x), os.environ)

    numpy_version = hash_module.owner_of("numpy")[1].encode()
    encoded = b"".join(bytes_repr(f, Cache()))
    assert b"global:numpy=module:numpy==%s:numpy" % numpy_version in encoded
    assert b"global:os=module:os" in encoded


def test_code_hash_library_instances_by_name(load_modules, owned_libpkg):
    _, main = load_modules(
        {
            "libpkg.state": "class Config:\n    pass\n\nCONFIG = Config()\n",
            "uses_state": (
                "from libpkg.state import CONFIG\nfrom os import environ\n"
                "from numpy import add\n\n\ndef f(x):\n    return add(x, CONFIG, environ)\n"
            ),
        },
        directory="site-packages",
    )
    numpy_version = hash_module.owner_of("numpy")[1].encode()
    encoded = b"".join(bytes_repr(main.f, Cache()))
    assert b"global:CONFIG=lib:libpkg==1.0:libpkg.state.CONFIG" in encoded
    assert b"global:environ=lib:os.environ" in encoded
    assert b"global:add=lib:numpy==%s:numpy.add" % numpy_version in encoded


@pytest.mark.parametrize(
    "setting,changed", [("", True), ("-helper", False), ("main", True)]
)
def test_code_hash_user_packages_exclude(load_modules, monkeypatch, setting, changed):
    """``PYDRA_USER_PACKAGES`` names a package ``-name`` to make it library code"""
    monkeypatch.setenv(hash_module.USER_PACKAGES_ENV_VAR, setting)
    base = _code_hash(_main_f(load_modules), "user")
    assert (_code_hash(_main_f(load_modules, u=5), "user") != base) is changed


@pytest.mark.parametrize("setting,changed", [("", False), ("libpkg", True)])
def test_code_hash_user_packages_include(
    load_modules, owned_libpkg, monkeypatch, setting, changed
):
    """``PYDRA_USER_PACKAGES`` names an installed package to make it user code"""
    monkeypatch.setenv(hash_module.USER_PACKAGES_ENV_VAR, setting)
    base = _code_hash(_lib_f(load_modules), "user")
    assert (_code_hash(_lib_f(load_modules, h=5), "user") != base) is changed


def test_code_hash_pydra_is_library(monkeypatch):
    """pydra is library code unless named in ``PYDRA_USER_PACKAGES``"""
    from pydra.utils.general import get_fields

    assert hash_module.is_library(hash_module.hash_function)
    assert hash_module.is_library(get_fields)
    monkeypatch.setenv(hash_module.USER_PACKAGES_ENV_VAR, "pydra.utils.general")
    assert hash_module.is_library(hash_module.hash_function)
    assert not hash_module.is_library(get_fields)


def test_code_hash_mutable_global_by_value(load_modules):
    """A dict read as a global is hashed by the value it holds when hashed"""
    (main,) = load_modules(
        {"main": "CFG = {'k': 1}\n\ndef f(x):\n    return CFG['k']\n"}
    )
    before = hash_function(main.f)
    main.CFG["k"] = 2
    assert hash_function(main.f) != before
    main.CFG["k"] = 1
    assert hash_function(main.f) == before


def _notebook():
    """A namespace that runs cells as IPython does, registering their source"""
    namespace = {"__name__": "__main__"}

    def run(source: str):
        filename = f"<cell-{uuid.uuid4().hex}>"
        source = textwrap.dedent(source)
        linecache.cache[filename] = (
            len(source),
            None,
            source.splitlines(True),
            filename,
        )
        exec(compile(source, filename, "exec"), namespace)

    return namespace, run


def test_code_hash_notebook_rebinding():
    """A name a notebook cell rebinds, by assignment, ``global`` or an import fallback,
    is hashed as what it holds when hashed"""
    namespace, run = _notebook()
    run("from json import dumps as enc")
    run("def f(x):\n    return enc(x)\n")
    hashes = [hash_function(namespace["f"])]
    assert b"global:enc=lib:json.dumps" in b"".join(bytes_repr(namespace["f"], Cache()))
    run("enc = {'state': 1}")
    hashes.append(hash_function(namespace["f"]))
    run("def setup():\n    global enc\n    enc = {'state': 2}\n\nsetup()\n")
    hashes.append(hash_function(namespace["f"]))
    run(
        "try:\n    from json import nonexistent as enc\n"
        "except ImportError:\n    from pickle import dumps as enc\n"
    )
    hashes.append(hash_function(namespace["f"]))
    assert len(set(hashes)) == 4


def test_code_hash_notebook_helper():
    """A helper defined in an earlier cell is hashed by its definition"""
    hashes = []
    for body in ("x * 2", "x * 3"):
        namespace, run = _notebook()
        run(f"def h(x):\n    return {body}\n")
        run("def f(x):\n    return h(x)\n")
        hashes.append(hash_function(namespace["f"]))
    assert hashes[0] != hashes[1]


_CLASSES = """
class Base:
    def f(self, x):
        return x * {base}


class Child(Base):
    scale = 1

    def g(self, x):
        return self.f(x)


def use(x):
    return Child().g(x)
"""


@pytest.mark.parametrize("code_hash,changed", [("function", False), ("module", True)])
def test_code_hash_base_classes(load_modules, code_hash, changed):
    """The bases of a class reached are walked"""
    (a,) = load_modules({"classes": _CLASSES.format(base=2)})
    base = _code_hash(a.use, code_hash)
    (b,) = load_modules({"classes": _CLASSES.format(base=3)})
    assert (_code_hash(b.use, code_hash) != base) is changed


def test_code_hash_cycles(load_modules):
    """Mutually recursive functions and self-referencing classes terminate"""
    source = """
    def f(n):
        return g(n - 1) if n else A

    def g(n):
        return f(n - 1) if n else {body}

    class A:
        def me(self):
            return A
    """
    (a,) = load_modules({"cyc": source.format(body="0")})
    (b,) = load_modules({"cyc": source.format(body="1")})
    assert hash_function(a.f) != hash_function(b.f)


def test_code_hash_deep_chain(load_modules):
    """A long chain of calls is walked without recursion"""
    depth = 2000
    source = (
        "".join(f"def f{i}(x):\n    return f{i + 1}(x)\n\n" for i in range(depth))
        + f"def f{depth}(x):\n    return x * {{last}}\n"
    )
    (a,) = load_modules({"chain": source.format(last=2)})
    (b,) = load_modules({"chain": source.format(last=3)})
    assert hash_function(a.f0) != hash_function(b.f0)


def test_code_hash_unhashable_global(load_modules):
    """A global that cannot be hashed fails the hash, naming it"""
    (main,) = load_modules(
        {
            "unhashable": (
                "class A:\n    def __bytes_repr__(self, cache):\n"
                "        raise TypeError('unhashable')\n\n"
                "OBJ = A()\n\ndef f(x):\n    return OBJ\n"
            )
        }
    )
    with pytest.raises(TypeError, match=r"unhashable\nin 'OBJ', read by function 'f'"):
        hash_object(main.f)


def test_code_hash_helper_defaults(load_modules):
    """The defaults of a helper are hashed"""
    source = (
        "K = {k}\n\ndef h(x, k=K):\n    return x * k\n\ndef f(x):\n    return h(x)\n"
    )
    (a,) = load_modules({"defs": source.format(k=1)})
    base = hash_function(a.f)
    (b,) = load_modules({"defs": source.format(k=2)})
    b.K = 1  # the global no longer differs, only the default
    assert hash_function(b.f) != base


_WALK_HELPER = """
import json


def u(x):
    return x - 3


class Base:
    def f(self, x):
        return x * 2
"""

_WALK_MAIN = """
import os.path
import fh2helper
from fh2helper import Base

K = {"a": [1, 2]}


def h(x, k=3):
    return x * k


class Child(Base):
    def g(self, x):
        return super().f(x)


def f(x):
    y = [h(i) for i in range(x) if i not in K]
    z = (fh2helper.u(i) for i in y)

    class Local:
        v = len(y)

    lam = lambda q: q + K["a"][0]
    return os.path.join(
        str(sum(z)), str(Child().g(lam(x))), fh2helper.json.dumps(Local.v)
    )
"""


def test_code_hash_same_on_every_python(load_modules):
    """The hash of a function reading globals, attributes of modules, helpers, classes
    and their bases is the same on every supported Python version (measured on 3.11 to
    3.15)"""
    _, main = load_modules({"fh2helper": _WALK_HELPER, "fh2main": _WALK_MAIN})
    assert [_code_hash(main.f, t) for t in _TIERS] == [
        "fee118d338ef26b41b814deac6fe8b3a",
        "e5ad835c221d7657c1ebf53e177ea243",
        "d0bc4c1bc86bb5cb68d01d8b8280e059",
    ]


@pytest.mark.parametrize("code_hash,changed", [("function", False), ("user", True)])
def test_code_hash_set_by_define(load_modules, code_hash, changed):
    """``define(code_hash=...)`` sets the tier of a task's checksum"""
    from pydra.compose import python, workflow

    checksums = []
    for u in (3, 5):
        f = _main_f(load_modules, u=u)
        checksums.append(python.define(f, code_hash=code_hash)(x=1)._checksum)
    assert (checksums[0] != checksums[1]) is changed
    with pytest.raises(ValueError, match="code_hash must be one of"):
        python.define(f, code_hash="all")
    with pytest.raises(ValueError, match="code_hash must be one of"):
        workflow.define(f, code_hash="all")


_FACTORY = """
def make(k):
    def scaled(x):
        return x * k

    return scaled
"""


@pytest.mark.parametrize("code_hash", _TIERS)
def test_code_hash_library_closures_by_definition(load_modules, code_hash):
    """A library function its module does not hold at its name, such as a closure made
    by a library factory, is hashed by its definition and the values it captures"""
    hashes = []
    for k in (2, 3):
        _, main = load_modules(
            {
                "libfac": _FACTORY,
                "uses_fac": f"from libfac import make\n\nS = make({k})\n\n\n"
                "def f(x):\n    return S(x)\n",
            },
            directory="site-packages",
        )
        hashes.append(_code_hash(main.f, code_hash))
    assert hashes[0] != hashes[1]


def test_code_hash_notebook_under_library_main(monkeypatch):
    """Notebook cells are user code even when ``__main__`` is a module installed in
    site-packages (``python -m pytest``, a console script)"""
    main = types.ModuleType("__main__")
    main.__file__ = "/env/lib/python3/site-packages/runner/__main__.py"
    monkeypatch.setitem(sys.modules, "__main__", main)
    hashes = []
    for body in ("x * 2", "x * 3"):
        namespace, run = _notebook()
        run(f"def h(x):\n    return {body}\n")
        run("def f(x):\n    return h(x)\n")
        assert not hash_module.is_library(namespace["h"])
        hashes.append(_code_hash(namespace["f"], "function"))
    assert hashes[0] != hashes[1]


def test_code_hash_user_module_with_stdlib_name(load_modules):
    """A user module named like a standard library module is user code"""
    source = "class Helper:\n    def f(self, x):\n        return x * {k}\n"
    use = "import calendar\n\n\ndef f(x):\n    return calendar.Helper().f(x)\n"
    hashes = []
    for k in (2, 3):
        calendar, main = load_modules(
            {"calendar": source.format(k=k), "uses_calendar": use}
        )
        assert not hash_module.is_library(calendar)
        assert not hash_module.is_library(calendar.Helper)
        hashes.append(_code_hash(main.f, "user"))
    assert hashes[0] != hashes[1]


def test_code_hash_walk_memoised(load_modules, monkeypatch):
    """A function is walked once per process while what it reads is unchanged; a
    rebound helper, a changed value or an edited source file is still hashed"""
    f = _main_f(load_modules)
    main = sys.modules["main"]
    first = hash_function(f)

    def no_walk(self):
        raise AssertionError("walked again")

    with monkeypatch.context() as m:
        m.setattr(hash_module._CodeWalk, "walk", no_walk)
        assert hash_function(f) == first
    main.K = 7
    assert hash_function(f) != first
    main.K = 1
    assert hash_function(f) == first
    original = main.h
    main.h = lambda x: x * 9
    assert hash_function(f) != first
    main.h = original
    assert hash_function(f) == first
    path = Path(sys.modules["helper"].__file__)
    path.write_text(path.read_text().replace("x - 3", "x - 4"))
    os.utime(path, ns=(time.time_ns() + 10**9,) * 2)
    assert hash_function(f) != first


def test_code_hash_memo_holds_nothing_alive():
    """The memoised walk of a notebook function keeps none of what it read alive"""
    namespace, run = _notebook()
    run(
        "import numpy\n\nBIG = numpy.zeros(10**6)\n\n\nclass Helper:\n"
        "    def f(self, x):\n        return x\n\n\ndef h(x):\n    return BIG\n\n\n"
        "def f(x):\n    return h(x) + Helper().f(x)\n"
    )
    assert hash_function(namespace["f"]) == hash_function(namespace["f"])
    names = ("BIG", "Helper", "h", "f")
    refs = [weakref.ref(namespace[n]) for n in names]
    refs += [weakref.ref(namespace[n].__code__) for n in ("h", "f")]
    del namespace, run
    gc.collect()
    assert [r() for r in refs] == [None] * len(refs)


def test_code_hash_notebook_class(monkeypatch):
    """A class defined in a notebook cell, whose ``__main__`` has no file as in a
    kernel, is hashed by its methods"""
    monkeypatch.setitem(sys.modules, "__main__", types.ModuleType("__main__"))
    hashes = []
    for body in ("x", "x * 2"):
        namespace, run = _notebook()
        run(f"class Helper:\n    def f(self, x):\n        return {body}\n")
        run("def f(x):\n    return Helper().f(x)\n")
        hashes.append(hash_function(namespace["f"]))
    assert hashes[0] != hashes[1]


def test_walk_memo_drop_survives_module_globals_cleared_at_teardown(monkeypatch):
    def helper(x):
        return x

    memo = hash_module._WalkMemo(helper, ("key",))

    class Referent:
        pass

    target = Referent()
    held = memo.ref(target)  # the callback fires only while the weakref itself is alive
    assert held is not None
    seen = []
    monkeypatch.setattr(sys, "unraisablehook", lambda u: seen.append(u.exc_value))
    # finalize_modules sets the module's globals to None before late referents die
    monkeypatch.setattr(hash_module, "_walk_memo_lock", None)
    del target
    gc.collect()
    assert seen == [], f"drop raised at teardown: {seen!r}"


def test_hash_function_stable_after_pickling_by_value(tmp_path: Path, monkeypatch):
    """Functions decorated by ``python.define`` are shadowed by the task class at the
    module level, so cloudpickle pickles them by value, which replaces their
    ``co_filename`` with '<dynamic-code>'. The hash should still match the original."""
    cloudpickle = pytest.importorskip("cloudpickle")
    module_name = "pydra_test_pickle_by_value_mod"
    (tmp_path / f"{module_name}.py").write_text(
        "import typing as ty\n"
        "from pydra.compose import python\n"
        "\n"
        "\n"
        "@python.define(outputs=['a', 'b'])\n"
        "def ToProcess(\n"
        "    x: int, y: ty.Union[ty.List[str], None] = None\n"
        ") -> ty.Tuple[ty.List[str], ty.List[str]]:\n"
        "    # a comment\n"
        "    return [str(x)], []\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = __import__(module_name)
    try:
        func = mod.ToProcess(x=1).function
        unpickled = cloudpickle.loads(cloudpickle.dumps(func))
        assert unpickled is not func
        assert hash_function(unpickled) == hash_function(func)
    finally:
        sys.modules.pop(module_name, None)


def test_hash_lambda_and_nested_function_stable_after_pickling_by_value(
    tmp_path: Path, monkeypatch
):
    """Lambdas and nested functions (e.g. output callables of tasks defined inside
    functions) are always pickled by value by cloudpickle"""
    cloudpickle = pytest.importorskip("cloudpickle")
    module_name = "pydra_test_pickle_by_value_lambda_mod"
    (tmp_path / f"{module_name}.py").write_text(
        "def make():\n"
        "    def nested(a, b=1):\n"
        "        return a + b\n"
        "\n"
        "    return nested, dict(\n"
        "        callable=lambda orig_file: orig_file,\n"
        "    )\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = __import__(module_name)
    try:
        nested, kwargs = mod.make()
        for func in (nested, kwargs["callable"]):
            unpickled = cloudpickle.loads(cloudpickle.dumps(func))
            # NB: cloudpickle >= 3.1 replaces the co_filename with '<dynamic-code>'
            assert unpickled is not func
            assert hash_function(unpickled) == hash_function(func)
    finally:
        sys.modules.pop(module_name, None)


def test_hash_function_stable_after_pickling_when_module_not_loaded(
    tmp_path: Path, monkeypatch
):
    """Simulates unpickling a function in a worker process that hasn't loaded (or
    can't import) the module it was defined in (e.g. 'spawn' start method), where the
    hash bytes stored on the function before it was pickled should be used"""
    cloudpickle = pytest.importorskip("cloudpickle")
    module_name = "pydra_test_pickle_by_value_unloaded_mod"
    (tmp_path / f"{module_name}.py").write_text(
        "def make():\n"
        "    def nested(a, b=1):\n"
        "        return a + b\n"
        "\n"
        "    return nested, lambda orig_file: orig_file\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = __import__(module_name)
    try:
        funcs = mod.make()
        hashes = [hash_function(f) for f in funcs]
        pickled = [cloudpickle.dumps(f) for f in funcs]
    finally:
        sys.modules.pop(module_name, None)
    for pkl, hsh in zip(pickled, hashes):
        assert hash_function(cloudpickle.loads(pkl)) == hsh


_BY_VALUE_SOURCE = """\
import functools


def make_nested():
    def nested(a, b=1):
        return a + b

    return nested


def make_closure(n):
    def closure(a):
        return a * n

    return closure


def make_lambda():
    return lambda a: a - 1


def make_scale():
    return lambda a: a * 1.5


pair = (lambda a: a + 1, lambda a: a * 2)


def target(a):
    return a + 1


def wrap(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)

    return wrapper


def make_member():
    def member(x):
        return x in {"alpha", "beta", "gamma", "delta", "epsilon", "zeta"}

    return member


def make_annotated():
    def annotated(a):
        y: int = a + 1
        return y

    return annotated
"""


def _by_value_module(tmp_path: Path, monkeypatch, source: str = _BY_VALUE_SOURCE):
    """Import `source` as a new module from a file under `tmp_path`, registered in
    ``sys.modules`` until the test ends"""
    name = f"pydra_t1_{uuid.uuid4().hex[:12]}"
    (tmp_path / f"{name}.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(name)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _by_value_functions(module) -> dict[str, types.FunctionType]:
    return {
        "nested": module.make_nested(),
        "closure": module.make_closure(2),
        "lambda": module.make_lambda(),
    }


def _dynamic_code(code: types.CodeType) -> types.CodeType:
    return code.replace(
        co_filename="<dynamic-code>",
        co_consts=tuple(
            _dynamic_code(c) if isinstance(c, types.CodeType) else c
            for c in code.co_consts
        ),
    )


def _loads_by_value(payload: bytes) -> types.FunctionType:
    """Unpickle a function pickled by value, with ``co_filename`` set to
    ``"<dynamic-code>"`` as cloudpickle >= 3.1.3 sets it, also under older versions"""
    func = cloudpickle.loads(payload)
    for f in (func, vars(func).get("__wrapped__")):
        if isinstance(f, types.FunctionType):
            f.__code__ = _dynamic_code(f.__code__)
    return func


@pytest.mark.parametrize("kind", ["nested", "closure", "lambda"])
def test_by_value_function_hashed_first_keeps_its_hash(tmp_path, monkeypatch, kind):
    """A function hashed before it is pickled by value keeps its `ast@1` encoding where
    its module is not loaded: the encoding travels with it"""
    module = _by_value_module(tmp_path, monkeypatch)
    func = _by_value_functions(module)[kind]
    expected = hash_function(func)
    code = hash_module._function_code(func, Cache())
    payload = cloudpickle.dumps(func)
    monkeypatch.delitem(sys.modules, module.__name__)
    unpickled = _loads_by_value(payload)
    assert unpickled.__code__.co_filename != func.__code__.co_filename
    assert code.startswith(b"ast@1:")
    assert hash_module._function_code(unpickled, Cache()) == code
    assert hash_function(unpickled) == expected


@pytest.mark.parametrize("kind", ["nested", "closure", "lambda"])
def test_by_value_function_recovered_from_its_module(tmp_path, monkeypatch, kind):
    """A function pickled by value before it was hashed is matched, by name and
    instruction positions, in the file of its loaded module"""
    module = _by_value_module(tmp_path, monkeypatch)
    func = _by_value_functions(module)[kind]
    unpickled = _loads_by_value(cloudpickle.dumps(func))
    assert unpickled.__code__.co_filename != func.__code__.co_filename
    assert "__pydra_hash_bytes__" not in vars(unpickled)
    assert hash_function(unpickled) == hash_function(func)


def test_by_value_closures_differ_by_captured_value(tmp_path, monkeypatch):
    module = _by_value_module(tmp_path, monkeypatch)
    one, two = module.make_closure(1), module.make_closure(2)
    hashes = [hash_function(one), hash_function(two)]
    assert hashes[0] != hashes[1]
    payloads = [cloudpickle.dumps(one), cloudpickle.dumps(two)]
    monkeypatch.delitem(sys.modules, module.__name__)
    assert [hash_function(_loads_by_value(p)) for p in payloads] == hashes


@pytest.mark.parametrize("hashed_first", [True, False])
def test_by_value_lambdas_on_one_line_hash_differently(
    tmp_path, monkeypatch, hashed_first
):
    """Two lambdas defined on one line keep distinct hashes by value, carried or
    recovered from the module file"""
    module = _by_value_module(tmp_path, monkeypatch)
    cloudpickle.register_pickle_by_value(module)
    try:
        if hashed_first:
            hashes = [hash_function(f) for f in module.pair]
            payloads = [cloudpickle.dumps(f) for f in module.pair]
            monkeypatch.delitem(sys.modules, module.__name__)
        else:
            payloads = [cloudpickle.dumps(f) for f in module.pair]
            hashes = [hash_function(f) for f in module.pair]
    finally:
        cloudpickle.unregister_pickle_by_value(module)
    unpickled = [_loads_by_value(p) for p in payloads]
    assert hashes[0] != hashes[1]
    assert [hash_function(f) for f in unpickled] == hashes


def test_by_value_wraps_wrapper_does_not_inherit_the_target_encoding(
    tmp_path, monkeypatch
):
    """`functools.wraps` copies the target's ``__dict__``, and with it the encoding
    carried on the target; the code stamp keeps the wrapper from taking it as its own"""
    module = _by_value_module(tmp_path, monkeypatch)
    target_code = hash_module._function_code(module.target, Cache())
    hash_function(module.target)
    wrapper = module.wrap(module.target)
    assert "__pydra_hash_bytes__" in vars(wrapper)  # copied by functools.wraps
    cloudpickle.register_pickle_by_value(module)
    try:
        payload = cloudpickle.dumps(wrapper)
    finally:
        cloudpickle.unregister_pickle_by_value(module)
    monkeypatch.delitem(sys.modules, module.__name__)
    unpickled = _loads_by_value(payload)
    assert unpickled.__code__.co_filename == "<dynamic-code>"
    code = hash_module._function_code(unpickled, Cache())
    assert code != target_code
    assert code.startswith(b"bytecode@")
    # the target, pickled with the wrapper, still finds its own encoding
    assert hash_module._function_code(unpickled.__wrapped__, Cache()) == target_code


def test_by_value_wraps_wrapper_hashed_carries_its_own_encoding(tmp_path, monkeypatch):
    module = _by_value_module(tmp_path, monkeypatch)
    hash_function(module.target)
    wrapper = module.wrap(module.target)
    wrapper_code = hash_module._function_code(wrapper, Cache())
    expected = hash_function(wrapper)
    assert wrapper_code != hash_module._function_code(module.target, Cache())
    cloudpickle.register_pickle_by_value(module)
    try:
        payload = cloudpickle.dumps(wrapper)
    finally:
        cloudpickle.unregister_pickle_by_value(module)
    monkeypatch.delitem(sys.modules, module.__name__)
    unpickled = _loads_by_value(payload)
    assert hash_module._function_code(unpickled, Cache()) == wrapper_code
    assert hash_function(unpickled) == expected


def test_by_value_replaced_code_is_not_trusted(tmp_path, monkeypatch):
    """A function whose ``__code__`` was replaced after it was hashed does not take
    the encoding carried for its old code, while an unchanged copy does"""
    module = _by_value_module(tmp_path, monkeypatch)
    func = module.make_nested()
    old = hash_module._function_code(func, Cache())
    control = cloudpickle.dumps(func)
    func.__code__ = (lambda a, b=1: a * b).__code__
    payload = cloudpickle.dumps(func)
    monkeypatch.delitem(sys.modules, module.__name__)
    assert hash_module._function_code(_loads_by_value(control), Cache()) == old
    code = hash_module._function_code(_loads_by_value(payload), Cache())
    assert code != old
    assert code.startswith(b"bytecode@")


def test_by_value_code_differing_in_a_constant_is_not_trusted(tmp_path, monkeypatch):
    """The code stamp covers the constants: code that differs from the hashed code
    only in a constant does not take its carried encoding. A float is loaded from
    ``co_consts`` on every minor (small ints are instruction arguments since 3.14)"""
    module = _by_value_module(tmp_path, monkeypatch)
    func = module.make_scale()
    old = hash_module._function_code(func, Cache())
    control = cloudpickle.dumps(func)
    func.__code__ = func.__code__.replace(
        co_consts=tuple(2.5 if c == 1.5 else c for c in func.__code__.co_consts)
    )
    assert func(2) == 5.0
    payload = cloudpickle.dumps(func)
    monkeypatch.delitem(sys.modules, module.__name__)
    assert hash_module._function_code(_loads_by_value(control), Cache()) == old
    code = hash_module._function_code(_loads_by_value(payload), Cache())
    assert code.startswith(b"bytecode@")


def test_code_stamp_tells_small_int_constants_apart():
    """Code differing only in a small int, an instruction argument since 3.14 rather
    than a member of ``co_consts``, has another code stamp"""
    one, two = (lambda: 1).__code__, (lambda: 2).__code__
    assert hash_module._code_stamp(one) != hash_module._code_stamp(two)


def test_by_value_pickled_before_hashing_without_source_is_bytecode(
    tmp_path, monkeypatch
):
    """A function pickled by value before it was hashed, where its module is not
    loaded, has no source to recover: it hashes as its bytecode, without failing"""
    module = _by_value_module(tmp_path, monkeypatch)
    payload = cloudpickle.dumps(module.make_nested())
    monkeypatch.delitem(sys.modules, module.__name__)
    unpickled = _loads_by_value(payload)
    assert hash_module._function_code(unpickled, Cache()).startswith(b"bytecode@")
    assert hash_function(unpickled)


def test_by_value_code_naming_a_missing_file_is_recovered(tmp_path, monkeypatch):
    """Code pickled by value whose ``co_filename`` names a file that is not there (a
    path on another host) is recovered from the file of its loaded module"""
    module = _by_value_module(tmp_path, monkeypatch)
    func = module.make_nested()
    payload = cloudpickle.dumps(func)
    expected = hash_module._function_code(func, Cache())
    assert expected.startswith(b"ast@1:")
    for relabel in (None, "json"):  # found by its globals, not its __module__
        unpickled = cloudpickle.loads(payload)
        unpickled.__code__ = unpickled.__code__.replace(
            co_filename=str(tmp_path / "elsewhere" / "gone.py")
        )
        if relabel:
            unpickled.__module__ = relabel
        assert hash_module._function_code(unpickled, Cache()) == expected


def test_by_value_code_naming_a_missing_file_is_checked(tmp_path, monkeypatch):
    """Code naming a file that is not there is not matched, unchecked, in the source
    its module's loader gives: a definition of the same name and line that compiles
    to other code is refused"""
    source = "def run(a):\n    return a + 1\n"
    other_source = "def run(a):\n    return a - 1000 * a\n"
    module = _by_value_module(tmp_path, monkeypatch, source)
    other = _by_value_module(tmp_path, monkeypatch, other_source)
    unpickled = types.FunctionType(
        module.run.__code__.replace(co_filename=str(tmp_path / "gone.py")),
        {"__name__": other.__name__},
    )
    unpickled.__module__ = other.__name__
    code = hash_module._function_code(unpickled, Cache())
    assert code != hash_module._function_code(other.run, Cache())
    assert code.startswith(b"bytecode@")


def _edit_module(module, old: str, new: str) -> None:
    """Replace `old` by `new` in the file of `module`, with a newer mtime, and reload
    it"""
    path = Path(module.__file__)
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**10))
    importlib.reload(module)


def test_by_value_recovery_from_an_edited_file_is_refused(tmp_path, monkeypatch):
    """A function pickled by value before it was hashed is not matched to a
    definition that was edited on disk since: the code compiled from the file must
    have its code stamp"""
    module = _by_value_module(tmp_path, monkeypatch)
    payload = cloudpickle.dumps(module.make_nested())
    _edit_module(module, "return a + b", "return a * b")
    unpickled = _loads_by_value(payload)
    assert unpickled(2, 3) == 5
    code = hash_module._function_code(unpickled, Cache())
    assert code != hash_module._function_code(module.make_nested(), Cache())
    assert code.startswith(b"bytecode@")


def test_by_value_recovery_from_another_main_is_refused(tmp_path, monkeypatch):
    """A function pickled by value is not matched to a definition of the same name and
    line in another file loaded under its module name, as the batch script an SGE
    worker runs is another ``__main__``"""
    source = "def run(a):\n    return a + 1\n"
    other_source = "def run(a):\n    return a - 1000 * a\n"
    module = _by_value_module(tmp_path, monkeypatch, source)
    other = _by_value_module(tmp_path, monkeypatch, other_source)
    cloudpickle.register_pickle_by_value(module)
    try:
        payload = cloudpickle.dumps(module.run)
    finally:
        cloudpickle.unregister_pickle_by_value(module)
    monkeypatch.setitem(sys.modules, module.__name__, other)
    unpickled = _loads_by_value(payload)
    code = hash_module._function_code(unpickled, Cache())
    assert code != hash_module._function_code(other.run, Cache())
    assert code.startswith(b"bytecode@")


def test_by_value_carried_encoding_wins_over_an_edited_file(tmp_path, monkeypatch):
    """A function hashed, pickled by value, and loaded after its file was edited
    hashes as the code it runs, whether the unpickled code names the edited file
    (cloudpickle < 3.1.3) or ``"<dynamic-code>"``"""
    module = _by_value_module(tmp_path, monkeypatch)
    func = module.make_nested()
    expected = hash_module._function_code(func, Cache())
    payload = cloudpickle.dumps(func)
    _edit_module(module, "return a + b", "return a * b")
    edited = hash_module._function_code(module.make_nested(), Cache())
    assert edited != expected
    for unpickled in (cloudpickle.loads(payload), _loads_by_value(payload)):
        assert hash_module._function_code(unpickled, Cache()) == expected


def test_by_value_carried_encoding_wins_over_module_recovery(tmp_path, monkeypatch):
    """The carried encoding is taken before the module file, which may have been
    edited without changing the code (a local annotation)"""
    module = _by_value_module(tmp_path, monkeypatch)
    func = module.make_annotated()
    expected = hash_module._function_code(func, Cache())
    payload = cloudpickle.dumps(func)
    _edit_module(module, "y: int = a + 1", "y: str = a + 1")
    edited = hash_module._function_code(module.make_annotated(), Cache())
    assert edited != expected
    assert hash_module._function_code(_loads_by_value(payload), Cache()) == expected


def test_by_value_set_constant_keeps_its_hash_under_other_seeds(tmp_path, monkeypatch):
    """The code stamp of a function holding a frozenset constant (``x in {...}``) is
    the same under every string-hash seed, so its carried encoding is trusted"""
    module = _by_value_module(tmp_path, monkeypatch)
    func = module.make_member()
    assert any(isinstance(c, frozenset) for c in func.__code__.co_consts)
    expected = hash_function(func)
    payload = cloudpickle.dumps(func)
    # the carried encoding is then the only source, under every cloudpickle version
    Path(module.__file__).unlink()
    for seed in ("1", "2", "3"):
        result = subprocess.run(
            [sys.executable, "-c", _HASH_IN_SUBPROCESS],
            input=payload,
            capture_output=True,
            check=True,
            cwd=str(tmp_path.parent),
            env={**os.environ, "PYTHONHASHSEED": seed},
        )
        assert result.stdout.decode().strip() == expected


_ZIP_SOURCE = """\
def helper(x):
    return x + 1


def make():
    def inner(a):
        return a * 2

    return inner
"""


def test_zip_imported_code_keeps_its_encoding(tmp_path, monkeypatch):
    """Code imported from a zip archive (zipapp, egg, PEX) names a path inside the
    archive, which ``os.stat`` cannot read; its source comes through the module's
    loader and it keeps its `ast@1` encoding"""
    plain = _by_value_module(tmp_path, monkeypatch, _ZIP_SOURCE)
    name = f"pydra_t1_zip_{uuid.uuid4().hex[:12]}"
    archive = tmp_path / "lib.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(f"{name}.py", _ZIP_SOURCE)
    monkeypatch.syspath_prepend(str(archive))
    zipped = importlib.import_module(name)
    monkeypatch.setitem(sys.modules, name, zipped)
    assert not os.path.exists(zipped.helper.__code__.co_filename)
    for zip_func, plain_func in (
        (zipped.helper, plain.helper),
        (zipped.make(), plain.make()),
    ):
        code = hash_module._function_code(zip_func, Cache())
        assert code.startswith(b"ast@1:")
        assert code == hash_module._function_code(plain_func, Cache())


def test_generated_code_is_not_recovered_from_the_module(tmp_path, monkeypatch):
    """Code generated into a pseudo-file other than cloudpickle's is never matched in
    the file of the module it names, even where a definition there lines up"""
    source = "def f(a):\n    return a + 1\n"
    module = _by_value_module(tmp_path, monkeypatch, source)
    namespace = {"__name__": module.__name__}
    exec(compile(source, "<string>", "exec"), namespace)
    generated = namespace["f"]
    assert generated.__module__ == module.__name__
    assert hash_module._function_code(generated, Cache()).startswith(b"bytecode@")
    by_value = types.FunctionType(
        generated.__code__.replace(co_filename="<dynamic-code>"), namespace
    )
    assert hash_module._function_code(by_value, Cache()) == (
        hash_module._function_code(module.f, Cache())
    )


_TASK_BY_VALUE_SOURCE = """\
from pydra.compose import python, shell


def make():
    @python.define(outputs=["out"])
    def Scale(x: int, factor: int = 3) -> int:
        return x * factor

    return Scale


Scale = make()


@shell.define
class Count(shell.Task["Count.Outputs"]):
    executable = "wc"
    in_file: str = shell.arg(argstr="")

    class Outputs(shell.Outputs):
        size: int = shell.out(callable=lambda stdout: len(stdout))
"""

_CHECKSUM_IN_SUBPROCESS = (
    "import sys, cloudpickle; "
    "task = cloudpickle.loads(sys.stdin.buffer.read()); "
    "print(task._checksum)"
)


@pytest.mark.parametrize("kind", ["python", "shell"])
def test_task_definition_shipped_by_value_keeps_its_checksum(
    tmp_path, monkeypatch, kind
):
    """A task definition hashed, then pickled by value to a process that cannot load
    its module and submits it, has the checksum it had where it was defined"""
    module = _by_value_module(tmp_path, monkeypatch, _TASK_BY_VALUE_SOURCE)
    task = module.Scale(x=2) if kind == "python" else module.Count(in_file="a")
    expected = task._checksum
    cloudpickle.register_pickle_by_value(module)
    try:
        payload = cloudpickle.dumps(task)
    finally:
        cloudpickle.unregister_pickle_by_value(module)
    result = subprocess.run(
        [sys.executable, "-c", _CHECKSUM_IN_SUBPROCESS],
        input=payload,
        capture_output=True,
        check=True,
        cwd=str(tmp_path.parent),
        env={**os.environ, "PYTHONHASHSEED": "random"},
    )
    assert result.stdout.decode().strip() == expected


def test_by_value_function_hashed_first_keeps_its_hash_in_another_process(
    tmp_path, monkeypatch
):
    """The carried encoding is checked against a code stamp that is the same in a
    process with another string-hash seed"""
    module = _by_value_module(tmp_path, monkeypatch)
    for func in [*_by_value_functions(module).values(), *module.pair]:
        expected = hash_function(func)
        result = subprocess.run(
            [sys.executable, "-c", _HASH_IN_SUBPROCESS],
            input=cloudpickle.dumps(func),
            capture_output=True,
            check=True,
            cwd=str(tmp_path.parent),
            env={**os.environ, "PYTHONHASHSEED": "random"},
        )
        assert result.stdout.decode().strip() == expected


def test_a_cache_key_whose_referent_is_collected_during_the_lookup_is_a_hit_or_a_miss():
    """A key holding a weak reference stops comparing equal once its referent is
    collected; a lookup that sees the referent die midway returns what it found, never
    raises"""
    import gc
    import weakref

    from pydra.utils.hash import _LRUCache

    class Code:
        pass

    held = [Code()]

    class Key:
        """Compares by its referent; the first comparison collects the referent"""

        def __init__(self, ref):
            self.ref = ref

        def __hash__(self):
            return 1

        def __eq__(self, other):
            alive = self.ref() is not None and self.ref() is other.ref()
            if held:
                held.clear()
                gc.collect()
            return alive

    cache = _LRUCache(4)
    cache.put(Key(weakref.ref(held[0])), "stamp")
    key = Key(weakref.ref(held[0]))
    found = cache.get(key)  # outside an assert, which would keep the referent alive
    assert found in ("stamp", None)


_CLASS_BY_VALUE_SOURCE = """\
import dataclasses
import functools

import attrs

from pydra.compose import python

HELP = 3


def deco(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)

    return wrapper


class Obj:
    x = 1

    def __init__(self, n):
        self.n = n

    def __eq__(self, other):
        return isinstance(other, Obj) and other.n == self.n

    @deco
    def w(self):
        return HELP

    @property
    def p(self):
        return self.n


@attrs.define
class Slotted:
    a: int = 1

    def m(self):
        return self.a + HELP


@dataclasses.dataclass
class Params:
    a: int = 1

    def m(self):
        return self.a + HELP


@dataclasses.dataclass
class Fields:
    a: int = 1
    b: str = "x"


@attrs.define
class AttrsFields:
    b: str = "x"


class Const:
    x = 1
    flag = True


class Dup:
    x = 1
    x = 2


def make_counted():
    class Counter:
        n = 0

    class Twice:
        x = 1
        x = 2

    return Counter, Twice


def make_obj(n):
    return Obj(n)


@python.define
def MakeObj(n: int) -> Obj:
    return Obj(n)


def make_cfg(flag):
    if flag:
        class Cfg:
            def scale(self, x):
                return x * 2

    else:
        class Cfg:
            def scale(self, x):
                return x - 100

    return Cfg


def make_wrapped(wrapped):
    if wrapped:
        class M:
            @deco
            def m(self):
                return 1

    else:
        class M:
            def m(self):
                return 1

    return M


def other_scale(self, x):
    return x * 3
"""

# Prints, for each object of a list pickled by value, the digest of a class, the hash
# of a function, or the checksum of a task, and the encoded code of a class. The code
# of the functions of the module file named by argv[1] is renamed "<dynamic-code>", as
# cloudpickle >= 3.1.3 names it, also under older versions. The module named by argv[2],
# if given, is imported first
_DIGESTS_IN_SUBPROCESS = """\
import json, sys, types, cloudpickle
from pydra.utils import hash as H

def dyn(code):
    return code.replace(co_filename="<dynamic-code>", co_consts=tuple(
        dyn(c) if isinstance(c, types.CodeType) else c for c in code.co_consts))

def force(func):
    while isinstance(func, types.FunctionType):
        if func.__code__.co_filename == sys.argv[1]:
            func.__code__ = dyn(func.__code__)
        func = vars(func).get("__wrapped__")

if len(sys.argv) > 2:
    __import__(sys.argv[2])
out = []
for obj in cloudpickle.loads(sys.stdin.buffer.read()):
    if isinstance(obj, type) and not hasattr(obj, "_executor_name"):
        for member in list(vars(obj).values()):
            for f in H._member_functions(member):
                force(f)
        out.append([H.class_digest(obj), H._class_code(obj, H.Cache()).decode("latin-1")])
    elif isinstance(obj, types.FunctionType):
        force(obj)
        out.append([H.hash_function(obj), ""])
    else:
        out.append([obj._checksum, ""])
print(json.dumps(out))
"""


def _digests_in_subprocess(
    tmp_path: Path, module, objects: list, extra_path: Path | None = None
) -> list[list[str]]:
    """The digests `_DIGESTS_IN_SUBPROCESS` prints for `objects`, pickled by value
    with `module` registered, in a process that cannot import `module` (unless
    `extra_path` holds another module of its name, which it imports)"""
    cloudpickle.register_pickle_by_value(module)
    try:
        payload = cloudpickle.dumps(objects)
    finally:
        cloudpickle.unregister_pickle_by_value(module)
    env = {**os.environ, "PYTHONHASHSEED": "random"}
    if extra_path is not None:
        env["PYTHONPATH"] = os.pathsep.join(
            [str(extra_path), *filter(None, [env.get("PYTHONPATH")])]
        )
    args = [sys.executable, "-c", _DIGESTS_IN_SUBPROCESS, module.__file__]
    if extra_path is not None:
        args.append(module.__name__)
    result = subprocess.run(
        args,
        input=payload,
        capture_output=True,
        cwd=str(tmp_path.parent),
        env=env,
    )
    assert result.returncode == 0, result.stderr.decode()
    return json.loads(result.stdout)


def _force_dynamic(klass: type) -> None:
    """Rename the code of the functions of `klass` ``"<dynamic-code>"``, as cloudpickle
    >= 3.1.3 renames the code it unpickles by value, also under older versions"""
    for member in list(vars(klass).values()):
        for f in hash_module._member_functions(member):
            while isinstance(f, types.FunctionType):
                if not f.__code__.co_filename.startswith("<"):
                    f.__code__ = _dynamic_code(f.__code__)
                f = vars(f).get("__wrapped__")


def test_by_value_class_keeps_its_digest_when_its_members_are_replaced(
    tmp_path, monkeypatch
):
    """Unpickling an instance of a class pickled by value replaces the functions of the
    live class with copies whose code is ``"<dynamic-code>"``: the class's members, its
    digest and the checksums that read it do not change"""
    module = _by_value_module(tmp_path, monkeypatch, _CLASS_BY_VALUE_SOURCE)
    classes = [module.Obj, module.Slotted]
    members = [[n for n, _ in hash_module._class_members(k)] for k in classes]
    digests = [hash_module.class_digest(k) for k in classes]
    reader = hash_function(module.make_obj)
    checksum = module.MakeObj(n=3)._checksum
    cloudpickle.register_pickle_by_value(module)
    try:
        for instance in (module.Obj(1), module.Slotted()):
            assert cloudpickle.loads(cloudpickle.dumps(instance)) == instance
    finally:
        cloudpickle.unregister_pickle_by_value(module)
    for klass in classes:
        _force_dynamic(klass)
    assert vars(module.Obj)["__init__"].__code__.co_filename == "<dynamic-code>"
    # the slots accessors attrs makes are closures, unpickled by value too
    assert vars(module.Slotted)["__getstate__"].__code__.co_filename == (
        "<dynamic-code>"
    )
    assert [[n for n, _ in hash_module._class_members(k)] for k in classes] == members
    assert members == [["__eq__", "__init__", "p", "w"], ["m"]]
    assert [hash_module.class_digest(k) for k in classes] == digests
    assert hash_function(module.make_obj) == reader
    assert module.MakeObj(n=3)._checksum == checksum


def test_by_value_class_hashed_first_keeps_its_digest_in_another_process(
    tmp_path, monkeypatch
):
    """A class hashed before it is pickled by value, a local class, dataclass and
    attrs classes, a function and a task that read it keep their digests where the
    module cannot be imported: the class's encoding travels with it"""
    module = _by_value_module(tmp_path, monkeypatch, _CLASS_BY_VALUE_SOURCE)
    classes = [
        module.Obj,
        module.make_cfg(True),
        module.Slotted,
        module.Params,
        module.Fields,
        module.AttrsFields,
    ]
    objects = [*classes, module.make_obj, module.MakeObj(n=3)]
    expected = [
        *(hash_module.class_digest(k) for k in classes),
        hash_function(module.make_obj),
        module.MakeObj(n=3)._checksum,
    ]
    code = hash_module._class_code(module.Obj, Cache())
    assert code.startswith(b"class:ast@1:")
    child = _digests_in_subprocess(tmp_path, module, objects)
    assert [d for d, _ in child] == expected
    assert child[0][1].encode("latin-1") == code


def test_by_value_classes_with_one_qualname_do_not_collide(tmp_path, monkeypatch):
    """Two local classes with one qualified name, with different method bodies or with
    a method wrapped (`functools.wraps`) or not, differ where their source cannot be
    read, whether or not they were hashed first"""
    module = _by_value_module(tmp_path, monkeypatch, _CLASS_BY_VALUE_SOURCE)
    for make in (module.make_cfg, module.make_wrapped):
        pair = [make(True), make(False)]
        assert pair[0].__qualname__ == pair[1].__qualname__
        unhashed = _digests_in_subprocess(tmp_path, module, pair)
        assert unhashed[0][0] != unhashed[1][0]
        assert unhashed[0][1] != unhashed[1][1]
        parent = [hash_module.class_digest(k) for k in pair]
        hashed = _digests_in_subprocess(tmp_path, module, pair)
        assert [d for d, _ in hashed] == parent
        assert parent[0] != parent[1]


@pytest.mark.parametrize("change", ["method", "wrapped", "constant"])
def test_by_value_class_changed_after_hashing_is_not_trusted(
    tmp_path, monkeypatch, change
):
    """The encoding carried on a class is not taken once a method is replaced, the
    function a `functools.wraps` method wraps is replaced, or a constant attribute is
    changed"""
    module = _by_value_module(tmp_path, monkeypatch, _CLASS_BY_VALUE_SOURCE)
    klass = module.Obj
    expected = hash_module.class_digest(klass)
    code = hash_module._class_code(klass, Cache())
    carried = vars(klass)["__pydra_hash_bytes__"]
    assert carried[1] == code
    if change == "method":
        klass.__eq__ = module.other_scale
    elif change == "wrapped":
        wrapper = vars(klass)["w"].__code__
        klass.w = module.deco(module.other_scale)
        assert vars(klass)["w"].__code__ == wrapper
    else:
        klass.x = 2
    assert vars(klass)["__pydra_hash_bytes__"] == carried
    [(digest, child_code)] = _digests_in_subprocess(tmp_path, module, [klass])
    assert not child_code.startswith("class:ast@1:")
    assert digest != expected


@pytest.mark.parametrize(
    "name, edit",
    [
        ("Obj", ("other.n == self.n", "other.n != self.n")),
        (
            "Fields",
            ('    a: int = 1\n    b: str = "x"', '    a: int = 7\n    b: str = "x"'),
        ),
        ("Const", ("class Const:\n    x = 1", "class Const:\n    x = 2")),
        ("Const", ("    flag = True", "    flag = 1")),
    ],
)
def test_by_value_class_is_not_read_from_another_definition(
    tmp_path, monkeypatch, name, edit
):
    """A class pickled by value before it is hashed, unpickled where its module's file
    holds another definition at its name, is not encoded from that file: one whose
    method differs, a dataclass whose default differs, a class whose constant
    differs in value or in type"""
    module = _by_value_module(tmp_path, monkeypatch, _CLASS_BY_VALUE_SOURCE)
    other = tmp_path / "other"
    other.mkdir()
    assert _CLASS_BY_VALUE_SOURCE.count(edit[0]) == 1
    (other / Path(module.__file__).name).write_text(
        _CLASS_BY_VALUE_SOURCE.replace(*edit)
    )
    code = (
        "import importlib; from pydra.utils import hash as H; "
        f"m = importlib.import_module({module.__name__!r}); "
        f"print(H._class_code(m.{name}, H.Cache()).decode('latin-1'))"
    )
    own = (
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            check=True,
            cwd=str(tmp_path.parent),
            env={**os.environ, "PYTHONPATH": str(other)},
        )
        .stdout.decode()
        .strip()
    )
    [(_, copy)] = _digests_in_subprocess(
        tmp_path, module, [getattr(module, name)], extra_path=other
    )
    assert own.startswith("class:ast@1:")
    assert copy != own
    assert not copy.startswith("class:ast@1:")


def test_by_value_code_is_classified_by_the_file_of_its_globals(monkeypatch):
    """A function unpickled by value is library code if the ``__file__`` its globals
    keep is, never by the module of its name loaded here; so is a class its module
    does not hold whose body functions were unpickled by value"""

    def by_value(func, name, file):
        copy = types.FunctionType(
            _dynamic_code(func.__code__),
            {"__name__": name, "__file__": file},
            closure=func.__closure__,
        )
        copy.__module__ = name
        return copy

    klass = attrs.define(type("A", (), {"__annotations__": {"a": int}}))
    getstate = vars(klass)["__getstate__"]
    assert hash_module.is_library(getstate)
    library_file = getstate.__globals__["__file__"]
    assert hash_module.is_library(by_value(getstate, getstate.__module__, library_file))
    library_main = types.ModuleType("__main__")
    library_main.__file__ = json.__file__
    monkeypatch.setitem(sys.modules, "__main__", library_main)
    assert not hash_module.is_library(by_value(getstate, "__main__", __file__))
    assert not hash_module.is_library(by_value(getstate, "__main__", None))

    def m(self):
        return 1

    m.__code__ = m.__code__.replace(co_qualname="Obj.m")
    method = by_value(m, "__main__", __file__)
    by_value_class = type("Obj", (), {"m": method, "__module__": "__main__"})
    assert not hash_module.is_library(by_value_class)
    method.__globals__["__file__"] = library_file
    assert hash_module.is_library(by_value_class)


def test_class_encoded_from_its_file_follows_an_edit(tmp_path, monkeypatch):
    """A class this process encoded from its own source file is encoded from that file
    again once it is edited, not from the encoding carried on it"""
    module = _by_value_module(tmp_path, monkeypatch, _CLASS_BY_VALUE_SOURCE)
    code = hash_module._class_code(module.Obj, Cache())
    path = Path(module.__file__)
    source = path.read_text()
    path.write_text(source.replace("class Obj:\n    x = 1", "class Obj:\n    y = 2"))
    os.utime(path, ns=(time.time_ns() + 10**9,) * 2)
    edited = hash_module._class_code(module.Obj, Cache())
    assert edited.startswith(b"class:ast@1:") and edited != code


# Prints whether each class of a list pickled by value is library code, in a process
# where the module named argv[2] is a library module that does not hold them (as a
# process run from a library's ``__main__``). The code of the functions of the module
# file named by argv[1], or generated from a string, is renamed "<dynamic-code>", as
# cloudpickle >= 3.1.3 names it, also under older versions
_IS_LIBRARY_IN_SUBPROCESS = """\
import json, sys, types, cloudpickle
from pydra.utils import hash as H

library = types.ModuleType(sys.argv[2])
library.__file__ = json.__file__
sys.modules[sys.argv[2]] = library
out = []
for klass in cloudpickle.loads(sys.stdin.buffer.read()):
    for member in list(vars(klass).values()):
        for f in H._member_functions(member):
            if f.__code__.co_filename in (sys.argv[1], "<string>"):
                f.__code__ = f.__code__.replace(co_filename="<dynamic-code>")
    out.append(H.is_library(klass))
print(json.dumps(out))
"""


def test_by_value_class_is_classified_as_its_parent_classified_it(
    tmp_path, monkeypatch
):
    """A class unpickled by value where a library module of its module's name is
    loaded is user code: one with no body functions is classified by the functions
    generated for it, and one with no function of its module at all by the encoding
    it carries"""
    module = _by_value_module(tmp_path, monkeypatch, _CLASS_BY_VALUE_SOURCE)

    def classified(classes: list) -> list[bool]:
        cloudpickle.register_pickle_by_value(module)
        try:
            payload = cloudpickle.dumps(classes)
        finally:
            cloudpickle.unregister_pickle_by_value(module)
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                _IS_LIBRARY_IN_SUBPROCESS,
                module.__file__,
                module.__name__,
            ],
            input=payload,
            capture_output=True,
            cwd=str(tmp_path.parent),
        )
        assert result.returncode == 0, result.stderr.decode()
        return json.loads(result.stdout)

    classes = [module.Fields, module.AttrsFields, module.Const, module.Obj]
    assert not any(hash_module.is_library(k) for k in classes)
    assert classified([module.Fields, module.Obj]) == [False, False]
    for klass in classes:
        hash_module.class_digest(klass)
    assert classified(classes) == [False, False, False, False]


def test_local_class_constants_are_not_checked_where_it_is_defined(
    tmp_path, monkeypatch
):
    """The constants of a local class in the process that defines it are not checked
    against its file: a name assigned twice, or an attribute changed at run time, keeps
    the class's `ast@1` encoding, and the digest ignores the change"""
    module = _by_value_module(tmp_path, monkeypatch, _CLASS_BY_VALUE_SOURCE)
    counter, twice = module.make_counted()
    assert hash_module._class_code(twice, Cache()).startswith(b"class:ast@1:")
    expected = hash_module.class_digest(counter)
    counter.n += 1
    monkeypatch.setattr(hash_module, "_walk_memo", weakref.WeakKeyDictionary())
    monkeypatch.setattr(hash_module, "_function_bytes_cache", hash_module._LRUCache(16))
    assert hash_module._class_code(counter, Cache()).startswith(b"class:ast@1:")
    assert hash_module.class_digest(counter) == expected


def test_by_value_class_constants_are_checked_against_the_last_assignment(
    tmp_path, monkeypatch
):
    """A class pickled by value before it is hashed is checked against the value the
    last assignment of a name in its module file's definition gives"""
    module = _by_value_module(tmp_path, monkeypatch, _CLASS_BY_VALUE_SOURCE)
    other = tmp_path / "other"
    other.mkdir()
    (other / Path(module.__file__).name).write_text(_CLASS_BY_VALUE_SOURCE)
    code = (
        "import importlib; from pydra.utils import hash as H; "
        f"m = importlib.import_module({module.__name__!r}); "
        "print(H._class_code(m.Dup, H.Cache()).decode('latin-1'))"
    )
    own = (
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            check=True,
            cwd=str(tmp_path.parent),
            env={**os.environ, "PYTHONPATH": str(other)},
        )
        .stdout.decode()
        .strip()
    )
    [(_, copy)] = _digests_in_subprocess(
        tmp_path, module, [module.Dup], extra_path=other
    )
    assert own.startswith("class:ast@1:")
    assert copy == own


def test_library_class_carries_no_encoding(monkeypatch):
    """Digesting a library class leaves no carried encoding on it"""
    import string

    monkeypatch.delattr(string.Template, "__pydra_hash_bytes__", raising=False)
    try:
        hash_module.class_digest(string.Template)
        assert "__pydra_hash_bytes__" not in vars(string.Template)
    finally:
        if "__pydra_hash_bytes__" in vars(string.Template):
            delattr(string.Template, "__pydra_hash_bytes__")


_FACTORY_BY_VALUE_SOURCE = """
def make(n):
    class Made:
        offset = n

        def shift(self, x):
            return x + self.offset

    return Made
"""


def test_by_value_factory_classes_keep_their_computed_attributes_in_another_process(
    tmp_path, monkeypatch
):
    """A class made by a factory, hashed before it is pickled by value, keeps the digest
    of its computed attributes where its source cannot be read"""
    module = _by_value_module(tmp_path, monkeypatch, _FACTORY_BY_VALUE_SOURCE)
    classes = [module.make(1), module.make(2)]
    expected = [hash_module.class_digest(k) for k in classes]
    assert expected[0] != expected[1]
    child = _digests_in_subprocess(tmp_path, module, classes)
    assert [d for d, _ in child] == expected


def test_hash_if_set_defaults_are_checked():
    """A ``hash_if_set`` field needs a ``None`` or bool default, refused when it is defined;
    a value equal to but not identical with its default is hashed, and an array value does
    not raise"""
    import attrs
    import numpy as np

    from pydra.compose import python
    from pydra.utils.hash import hash_if_set_field, hashed_attribute

    for bad in ([], attrs.Factory(list), 0, "x"):
        with pytest.raises(TypeError, match="None, True or False"):
            hash_if_set_field(bad)

    @attrs.define
    class Marked:
        flag: ty.Any = hash_if_set_field(None)

    flag = attrs.fields(Marked).flag
    assert not hashed_attribute(flag, None)
    assert hashed_attribute(flag, np.zeros(2))
    assert hashed_attribute(flag, "set")
    # an unprovided field takes the identity path: it hashes as it did before
    provided = attrs.fields(python.arg).provided
    assert not hashed_attribute(provided, None)
    assert hash_object(python.arg(name="a", type=int, default=1)).hex() == (
        "3d3e614168326913d3e945971056b186"
    )

    @attrs.define
    class Legacy:
        items: list = attrs.field(factory=list, metadata={"hash_if_set": True})

    with pytest.raises(TypeError, match="None, True or False"):
        hashed_attribute(attrs.fields(Legacy).items, [])
