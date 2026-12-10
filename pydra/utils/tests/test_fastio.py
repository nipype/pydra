import hashlib
import os
import sys
import threading
from pathlib import Path

import pytest
from fileformats.generic import Directory, File

from pydra.utils import fastio
from pydra.utils import hash as hash_mod
from pydra.utils.digest import _read_fileset_members, digest

# Generous cap on a barrier wait: a serial walk never fills the barrier and fails here
BARRIER_TIMEOUT = 30


def serial_stat_key(fspaths):
    """The stat-key entries of the serial ``os.walk`` implementation."""

    def entry(path, name):
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        except OSError:
            return None
        try:
            st = os.fstat(fd)
        finally:
            os.close(fd)
        return (name, st.st_mtime_ns, st.st_size, st.st_ino, st.st_ctime_ns)

    entries = []
    for fspath in fspaths:
        if not fspath.is_dir():
            entries.append(entry(str(fspath), repr(fspath)))
            continue
        entries.append((repr(fspath),))
        for root, dirs, files in os.walk(fspath):
            dirs.sort()
            rel_root = os.path.relpath(root, fspath)
            entries.extend((os.path.join(rel_root, d),) for d in dirs)
            entries.extend(
                entry(os.path.join(root, f), os.path.join(rel_root, f))
                for f in sorted(files)
            )
    return None if any(e is None for e in entries) else tuple(entries)


def serial_members(fileset):
    members = []
    for key, chunks in fileset.byte_chunks(
        ignore_hidden_files=False, ignore_hidden_dirs=False
    ):
        h = hashlib.sha256()
        for chunk in chunks:
            h.update(chunk)
        members.append((key.replace(os.sep, "/"), h.hexdigest()))
    return members


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "tree"
    for i in range(120):
        sub = root / f"d{i % 5}" / f"e{i % 3}"
        if i % 7 == 0:
            sub = sub / ".hidden_dir"
        sub.mkdir(parents=True, exist_ok=True)
        (sub / f"f{i:03d}.dat").write_bytes(bytes([i % 256]) * (i * 97))
        (sub / f".h{i:03d}").write_text(str(i))
    (root / "empty" / "nested_empty").mkdir(parents=True)
    (root / "top.txt").write_text("top")
    os.symlink(root / "top.txt", root / "link_to_file")
    os.symlink(root / "d0", root / "link_to_dir")
    return root


@pytest.fixture
def threads(monkeypatch, request):
    monkeypatch.setenv(fastio.IO_THREADS_ENV_VAR, str(request.param))
    return request.param


@pytest.mark.parametrize("threads", [1, 2, 8, 64], indirect=True)
def test_stat_key_equals_serial(tree, threads):
    key, _ = hash_mod._fileset_stat_key([tree])
    assert tuple(key) == serial_stat_key([tree])


@pytest.mark.parametrize("threads", [1, 2, 8, 64], indirect=True)
def test_members_equal_serial(tree, threads):
    fileset = Directory(tree)
    assert _read_fileset_members(fileset) == serial_members(fileset)


def test_digest_and_hash_equal_across_thread_counts(tree, monkeypatch, tmp_path):
    results = set()
    for n in (1, 16):
        monkeypatch.setenv(fastio.IO_THREADS_ENV_VAR, str(n))
        monkeypatch.setattr(hash_mod, "_fileset_memory", hash_mod._LRUCache(8))
        cache = hash_mod.Cache(persistent=tmp_path / f"cache{n}")
        results.add(
            (
                digest(Directory(tree), cache),
                hash_mod.hash_function(
                    Directory(tree), persistent_cache=tmp_path / f"p{n}"
                ),
            )
        )
    assert len(results) == 1


@pytest.mark.parametrize("threads", [1, 8], indirect=True)
def test_broken_symlink_gives_no_key(tree, threads):
    os.symlink(tree / "missing", tree / "d1" / "broken")
    assert hash_mod._fileset_stat_key([tree]) == (None, False)


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="needs file permissions"
)
@pytest.mark.parametrize("threads", [1, 8], indirect=True)
def test_unreadable_file_gives_no_key(tree, threads):
    locked = tree / "d2" / "e1" / "locked.dat"
    locked.write_text("x")
    locked.chmod(0)
    try:
        assert hash_mod._fileset_stat_key([tree]) == (None, False)
    finally:
        locked.chmod(0o600)


def test_one_thread_walks_in_the_calling_thread(tree):
    seen = set()

    def per_file(path):
        seen.add(threading.current_thread())
        return path

    walked = fastio.walk(tree, per_file, threads=1)
    assert seen == {threading.current_thread()}
    expected = [
        (root, sorted(dirs), [(f, os.path.join(root, f)) for f in sorted(files)])
        for root, dirs, files in _sorted_os_walk(tree)
    ]
    assert walked == expected


def _sorted_os_walk(top):
    for root, dirs, files in os.walk(top):
        dirs.sort()
        yield root, dirs, files


@pytest.mark.parametrize("n", [1, 3, 32])
def test_walk_order_equals_os_walk(tree, n):
    walked = fastio.walk(tree, len, threads=n)
    assert [(r, d, [f for f, _ in fs]) for r, d, fs in walked] == [
        (r, d, sorted(f)) for r, d, f in _sorted_os_walk(tree)
    ]


def test_stat_key_stats_files_concurrently(tmp_path, monkeypatch):
    n = 4
    for i in range(n):
        (tmp_path / f"f{i}").write_text(str(i))
    monkeypatch.setenv(fastio.IO_THREADS_ENV_VAR, str(n))
    barrier = threading.Barrier(n, timeout=BARRIER_TIMEOUT)
    stat = hash_mod._file_stat

    def slow_stat(path):
        barrier.wait()
        return stat(path)

    monkeypatch.setattr(hash_mod, "_file_stat", slow_stat)
    key, _ = hash_mod._fileset_stat_key([tmp_path])
    assert len(key) == n + 1


def test_walk_lists_directories_concurrently(tmp_path, monkeypatch):
    n = 4
    for i in range(n):
        (tmp_path / f"d{i}").mkdir()
    barrier = threading.Barrier(n, timeout=BARRIER_TIMEOUT)
    scandir = os.scandir

    def slow_scandir(path):
        if os.fspath(path) != os.fspath(tmp_path):
            barrier.wait()
        return scandir(path)

    monkeypatch.setattr(fastio.os, "scandir", slow_scandir)
    walked = fastio.walk(tmp_path, len, threads=n)
    assert [r for r, _, _ in walked] == [str(tmp_path)] + [
        str(tmp_path / f"d{i}") for i in range(n)
    ]


def test_members_digest_files_concurrently(tmp_path, monkeypatch):
    n = 4
    for i in range(n):
        (tmp_path / f"f{i}").write_text(str(i))
    monkeypatch.setenv(fastio.IO_THREADS_ENV_VAR, str(n))
    barrier = threading.Barrier(n, timeout=BARRIER_TIMEOUT)
    byte_chunks = Directory.byte_chunks

    def gated(chunks):
        barrier.wait()
        yield from chunks

    def slow_byte_chunks(self, **kwargs):
        for key, chunks in byte_chunks(self, **kwargs):
            yield key, gated(chunks)

    fileset = Directory(tmp_path)
    expected = serial_members(fileset)
    monkeypatch.setattr(Directory, "byte_chunks", slow_byte_chunks)
    assert _read_fileset_members(fileset) == expected


def test_listing_errors_are_raised(tmp_path, monkeypatch):
    (tmp_path / "bad").mkdir()
    scandir = os.scandir

    def failing(path):
        if os.fspath(path).endswith("bad"):
            raise PermissionError(13, "denied", os.fspath(path))
        return scandir(path)

    monkeypatch.setattr(fastio.os, "scandir", failing)
    with pytest.raises(fastio.WalkError) as err:
        fastio.walk(tmp_path, len, threads=2)
    assert [p for p, _ in err.value.errors] == [str(tmp_path / "bad")]
    seen = []
    walked = fastio.walk(tmp_path, len, threads=2, on_error=lambda p, e: seen.append(p))
    assert seen == [str(tmp_path / "bad")]
    assert [r for r, _, _ in walked] == [str(tmp_path)]


def test_per_file_error_is_raised(tree):
    def boom(path):
        raise ValueError(path)

    with pytest.raises(ValueError):
        fastio.walk(tree, boom, threads=4)


def test_ordered_map_keeps_order_and_raises():
    items = list(range(50))
    assert list(fastio.ordered_map(lambda x: x * x, items, threads=7)) == [
        x * x for x in items
    ]

    def fail_at(x):
        if x == 10:
            raise KeyError(x)
        return x

    with pytest.raises(KeyError):
        list(fastio.ordered_map(fail_at, items, threads=3))


@pytest.mark.parametrize("value", ["0", "-2", "many"])
def test_bad_thread_setting_is_rejected(monkeypatch, value):
    monkeypatch.setenv(fastio.IO_THREADS_ENV_VAR, value)
    with pytest.raises(ValueError, match=fastio.IO_THREADS_ENV_VAR):
        fastio.io_threads()


def test_default_thread_count_is_positive(monkeypatch):
    monkeypatch.delenv(fastio.IO_THREADS_ENV_VAR, raising=False)
    assert fastio.io_threads() >= 1


def test_walk_of_a_file_is_empty(tmp_path):
    path = Path(tmp_path / "f")
    path.write_text("x")
    assert fastio.walk(path, len, threads=2) == []


@pytest.fixture
def thread_starts(monkeypatch):
    starts = []
    start = threading.Thread.start

    def counting_start(self):
        starts.append(self.name)
        start(self)

    monkeypatch.setattr(threading.Thread, "start", counting_start)
    return starts


def test_one_file_starts_no_threads(tmp_path, monkeypatch, thread_starts):
    monkeypatch.setenv(fastio.IO_THREADS_ENV_VAR, "8")
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "only.txt").write_text("x")
    (tmp_path / "f.txt").write_text("y")
    hash_mod._fileset_stat_key([tmp_path / "d"])
    _read_fileset_members(Directory(tmp_path / "d"))
    _read_fileset_members(File(tmp_path / "f.txt"))
    digest(File(tmp_path / "f.txt"), hash_mod.Cache(persistent=tmp_path / "c"))
    assert thread_starts == []


@pytest.mark.parametrize("n_files", [2, 3, 50])
def test_threads_started_never_exceed_outstanding_work(
    tmp_path, monkeypatch, thread_starts, n_files
):
    size = 8
    for i in range(n_files):
        (tmp_path / f"f{i}").write_text(str(i))
    monkeypatch.setenv(fastio.IO_THREADS_ENV_VAR, str(size))
    hash_mod._fileset_stat_key([tmp_path])
    assert len(thread_starts) <= min(n_files, size) - 1
    thread_starts.clear()
    _read_fileset_members(Directory(tmp_path))
    assert len(thread_starts) <= min(n_files, size)


def test_default_reads_usable_cpus(monkeypatch):
    monkeypatch.delenv(fastio.IO_THREADS_ENV_VAR, raising=False)
    monkeypatch.setattr(
        fastio.os, "sched_getaffinity", lambda pid: {0, 1}, raising=False
    )
    monkeypatch.setattr(fastio.os, "cpu_count", lambda: 512)
    assert fastio.io_threads() == 6
