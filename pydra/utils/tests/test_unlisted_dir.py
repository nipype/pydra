import os
import sys

import pytest
from fileformats.generic import Directory

from pydra.compose import python
from pydra.utils import fastio
from pydra.utils import hash as hash_mod
from pydra.utils.digest import digest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="needs directory permissions",
)

# A time in the past, so that every file is settled and its key may be cached
SETTLED = 1_600_000_000


@python.define
def ReadDir(in_dir: Directory) -> int:
    return 1


@pytest.fixture
def tree(tmp_path, monkeypatch):
    monkeypatch.setenv("PYDRA_HASH_CACHE", str(tmp_path / "hash-cache"))
    monkeypatch.setattr(hash_mod, "_fileset_memory", hash_mod._LRUCache(8))
    root = tmp_path / "tree"
    (root / "locked").mkdir(parents=True)
    (root / "top.txt").write_text("top")
    return root


def _write_locked(root, content):
    locked = root / "locked"
    locked.chmod(0o700)
    (locked / "inner.txt").write_text(content)
    for path in (locked / "inner.txt", root / "top.txt"):
        os.utime(path, (SETTLED, SETTLED))
    locked.chmod(0)


def _checksum(root):
    try:
        return ReadDir(in_dir=Directory(root))._checksum
    except OSError as error:
        return error


@pytest.mark.parametrize("threads", ["1", "8"])
def test_change_under_unlisted_dir_is_not_served_from_cache(tree, monkeypatch, threads):
    monkeypatch.setenv(fastio.IO_THREADS_ENV_VAR, threads)
    try:
        _write_locked(tree, "first")
        first = _checksum(tree)
        _write_locked(tree, "second")
        second = _checksum(tree)
    finally:
        (tree / "locked").chmod(0o700)
    assert not (isinstance(first, str) and first == second)


def test_unlisted_dir_gives_no_key_and_file_digest_raises(tree, tmp_path):
    _write_locked(tree, "x")
    try:
        assert hash_mod._fileset_stat_key([tree]) == (None, False)
        assert hash_mod.fileset_cache_key([tree]) is None
        with pytest.raises(fastio.WalkError):
            digest(Directory(tree), hash_mod.Cache(persistent=tmp_path / "c"))
    finally:
        (tree / "locked").chmod(0o700)


def test_dir_unlisted_during_read_caches_nothing(tree, tmp_path, monkeypatch):
    _write_locked(tree, "inner")
    (tree / "locked").chmod(0o700)
    byte_chunks = Directory.byte_chunks

    def lock_then_read(self, **kwargs):
        (tree / "locked").chmod(0)
        yield from byte_chunks(self, **kwargs)

    location = tmp_path / "members-cache"
    monkeypatch.setattr(Directory, "byte_chunks", lock_then_read)
    try:
        with pytest.raises(hash_mod.FileSetChangedError):
            digest(Directory(tree), hash_mod.Cache(persistent=location))
    finally:
        (tree / "locked").chmod(0o700)
    monkeypatch.setattr(Directory, "byte_chunks", byte_chunks)
    assert len(hash_mod._fileset_memory) == 0
    assert not location.exists() or not any(location.iterdir())
