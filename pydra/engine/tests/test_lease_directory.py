"""A named lease relative to an open directory (`DirectoryLease.at(..., directory=)`)."""

import json
import os
import re
import stat
import sys
import time
from pathlib import Path

import pytest

from pydra.engine.lease import (
    HOLDER_FILE,
    DirectoryLease,
    LeaseSettings,
    LeaseTimeout,
    newest_mark,
)
from pydra.utils import storage, storagedir
from pydra.utils.storage import PlatformUnsupported
from pydra.utils.storagedir import DESCRIPTORS_SUPPORTED, StorageDir, StorePolicy

# beats every 0.05 s, stale after 0.5 s; a wait gives up after 10 s
FAST = LeaseSettings(stale_after=0.5, timeout=10, attribute_delay=0)
# a wait behind a live holder gives up at once
IMPATIENT = LeaseSettings(stale_after=0.5, timeout=10, attribute_delay=0, max_wait=0.2)
BOUND = 30.0  # seconds a condition-polling wait may take before the test fails
TOKEN = re.compile(r"^[0-9a-f]{32}$")
POSIX = sys.platform != "win32"
# a wait behind a live holder ends in LeaseTimeout after 2 s; a dead one is taken over first
BOUNDED = LeaseSettings(stale_after=0.5, timeout=10, attribute_delay=0, max_wait=2.0)
DESCRIPTORS = pytest.mark.skipif(
    not DESCRIPTORS_SUPPORTED, reason="needs descriptor-relative calls"
)


def _open(path: Path) -> StorageDir:
    return StorageDir.open_root(path, StorePolicy(), trust="trusted")


def _wait(predicate, what: str) -> None:
    deadline = time.monotonic() + BOUND
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.02)


def _token(lockfile: Path) -> Path:
    [token] = [p for p in lockfile.iterdir() if TOKEN.match(p.name)]
    return token


def test_named_lease_under_an_open_directory(tmp_path):
    """A lease taken under an open directory has the path form's layout and record, and
    excludes a path lease of the same directory"""
    with _open(tmp_path) as root:
        lease = DirectoryLease.at("abc.lock", FAST, directory=root)
        with lease:
            assert lease.held
            token = _token(tmp_path / "abc.lock")
            record = json.loads((token / HOLDER_FILE).read_text())
            assert set(record) == {
                "owner",
                "host",
                "pid",
                "started",
                "token",
                "stale_after",
            }
            assert lease.holder() == record
            assert lease.prove()
            with pytest.raises(LeaseTimeout):
                with DirectoryLease.at(tmp_path / "abc.lock", IMPATIENT):
                    pass
        assert not lease.held
        assert list(tmp_path.iterdir()) == []


def test_path_lease_excludes_a_directory_lease(tmp_path):
    """A lease under an open directory waits behind a path lease of the same directory"""
    with _open(tmp_path) as root:
        with DirectoryLease.at(tmp_path / "abc.lock", FAST):
            with pytest.raises(LeaseTimeout):
                with DirectoryLease.at("abc.lock", IMPATIENT, directory=root):
                    pass


@pytest.mark.skipif(not POSIX, reason="symlinks need privileges on Windows")
def test_lease_never_follows_a_symlink_at_its_name(tmp_path):
    """A symlink at the lease's name is judged as a stale legacy lock and removed, never
    followed: its target is left as it was"""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "abc.lock").symlink_to(elsewhere, target_is_directory=True)
    with _open(tmp_path) as root:
        later = time.time() + 100  # the link is long stale on this clock
        with DirectoryLease.at("abc.lock", FAST, directory=root, clock=lambda: later):
            assert not (tmp_path / "abc.lock").is_symlink()
            assert (tmp_path / "abc.lock").is_dir()
            assert list(elsewhere.iterdir()) == []
    assert list(elsewhere.iterdir()) == []


@pytest.mark.skipif(not DESCRIPTORS_SUPPORTED, reason="needs descriptor-relative calls")
def test_lease_survives_a_renamed_parent(tmp_path):
    """The descriptor still names the directory after its path is renamed: the lease
    beats, proves and releases there"""
    parent = tmp_path / "parent"
    parent.mkdir()
    moved = tmp_path / "moved"
    with _open(parent) as root:
        with DirectoryLease.at("abc.lock", FAST, directory=root) as lease:
            parent.rename(moved)
            token = _token(moved / "abc.lock")
            _wait(
                lambda: any(p.name.startswith("beat-") for p in token.iterdir()),
                "a beat after the rename",
            )
            assert lease.prove()
            assert lease.held
        assert lease.lost is None
    assert list(moved.iterdir()) == []


@pytest.mark.skipif(not POSIX, reason="POSIX modes")
@pytest.mark.parametrize("form", ["directory", "path"])
def test_lease_directories_have_the_given_mode(tmp_path, form):
    """The lease and token directories are made with ``mode``, whatever the umask"""
    old = os.umask(0o077)
    try:
        with _open(tmp_path) as root:
            lease = (
                DirectoryLease.at("abc.lock", FAST, directory=root, mode=0o750)
                if form == "directory"
                else DirectoryLease.at(tmp_path / "abc.lock", FAST, mode=0o750)
            )
            with lease:
                lockfile = tmp_path / "abc.lock"
                assert stat.S_IMODE(lockfile.stat().st_mode) == 0o750
                assert stat.S_IMODE(_token(lockfile).stat().st_mode) == 0o750
    finally:
        os.umask(old)


@pytest.mark.skipif(
    not POSIX or os.geteuid() == 0, reason="needs POSIX permissions, not root"
)
def test_lease_refused_when_the_directory_is_not_writable(tmp_path):
    """A lease under a directory this user cannot write is refused as a path lease of it
    is"""
    locked = tmp_path / "locked"
    locked.mkdir()
    with _open(locked) as root:
        locked.chmod(0o555)
        try:
            with pytest.raises(OSError) as by_path:
                with DirectoryLease.at(locked / "abc.lock", FAST):
                    pass
            with pytest.raises(OSError) as by_descriptor:
                with DirectoryLease.at("abc.lock", FAST, directory=root):
                    pass
        finally:
            locked.chmod(0o755)
    assert type(by_descriptor.value) is type(by_path.value)
    assert list(locked.iterdir()) == []


def test_lease_beats_and_expires_as_usual(tmp_path):
    """A lease under an open directory beats on its own thread, and takes over a holder
    that stopped beating once it is stale"""
    lockfile = tmp_path / "abc.lock"
    with _open(tmp_path) as root:
        with DirectoryLease.at("abc.lock", FAST, directory=root):
            first = newest_mark(lockfile)
            _wait(lambda: newest_mark(lockfile) > first, "a beat")
        # a holder with no beater stops renewing once taken
        silent = DirectoryLease.at(lockfile, FAST, beat="external")
        silent.__enter__()
        try:
            taker = DirectoryLease.at("abc.lock", FAST, directory=root)
            with taker:
                assert len(taker.broke) == 1
            assert not silent.prove()
        finally:
            silent.__exit__(None, None, None)


def test_a_directory_lease_has_its_own_beat(tmp_path):
    """A lease under an open directory cannot be beaten by another process"""
    with _open(tmp_path) as root:
        with pytest.raises(ValueError, match="thread"):
            DirectoryLease.at("abc.lock", FAST, directory=root, beat="external")
        with pytest.raises(ValueError, match="one path component"):
            DirectoryLease.at("a/b.lock", FAST, directory=root)


def test_path_form_unchanged(tmp_path):
    """A lease made as before has the same layout, record and fields"""
    job = DirectoryLease("abc", tmp_path, tmp_path / "job.lock", FAST)
    assert (job.checksum, job.lockfile, job.settings) == (
        "abc",
        tmp_path / "job.lock",
        FAST,
    )
    lease = DirectoryLease.at(tmp_path / "abc.lock", FAST)
    assert lease.lockfile == tmp_path / "abc.lock"
    with lease:
        token = _token(tmp_path / "abc.lock")
        assert [p.name for p in (tmp_path / "abc.lock").iterdir()] == [token.name]
        record = json.loads((token / HOLDER_FILE).read_text())
        assert set(record) == {
            "owner",
            "host",
            "pid",
            "started",
            "token",
            "stale_after",
        }
        assert record["token"] == token.name
    assert list(tmp_path.iterdir()) == []


@DESCRIPTORS
def test_closing_the_callers_directory_does_not_affect_the_lease(tmp_path):
    """The lease keeps a handle of its own: after the caller closes its directory the
    lease still beats, so another process cannot take it over"""
    root = _open(tmp_path)
    with DirectoryLease.at("abc.lock", FAST, directory=root) as lease:
        root.close()
        with pytest.raises(LeaseTimeout):
            with DirectoryLease.at(tmp_path / "abc.lock", BOUNDED):
                pass
        assert lease.held and lease.lost is None
        assert lease.prove()
    assert list(tmp_path.iterdir()) == []


@DESCRIPTORS
def test_a_beat_that_fails_otherwise_is_a_loss(tmp_path, monkeypatch):
    """A beat that raises anything but an ``OSError`` loses the lease, as a removed
    holder directory does"""
    with _open(tmp_path) as root:
        with DirectoryLease.at("abc.lock", FAST, directory=root) as lease:

            def broken(path, mode=None):
                raise ValueError("a broken handle")

            monkeypatch.setattr(lease._files, "mkdir", broken)
            _wait(lambda: not lease.held, "the loss")
            assert "heartbeat failed" in lease.lost


@DESCRIPTORS
@pytest.mark.skipif(not POSIX, reason="symlinks need privileges on Windows")
def test_the_storage_probe_goes_through_the_handle(tmp_path, monkeypatch):
    """The storage probe runs through the lease's handle and is remembered by the
    directory's inode, so a symlink put at the renamed directory's old path is not
    probed"""
    monkeypatch.setattr(storage, "_REQUIRED", {})
    probed = []
    real = storage.probe_capabilities

    def recording(root):
        probed.append(root)
        return real(root)

    monkeypatch.setattr(storage, "probe_capabilities", recording)
    parent, moved, trap = tmp_path / "parent", tmp_path / "moved", tmp_path / "trap"
    parent.mkdir()
    trap.mkdir()
    with _open(parent) as root:
        parent.rename(moved)
        parent.symlink_to(trap, target_is_directory=True)
        with DirectoryLease.at("abc.lock", FAST, directory=root):
            pass
    [handle] = probed
    assert isinstance(handle, StorageDir)
    st = moved.stat()
    assert list(storage._REQUIRED) == [("directory", st.st_dev, st.st_ino)]
    assert list(trap.iterdir()) == []


def test_a_path_backed_directory_is_refused(tmp_path, monkeypatch):
    """The rename and no-follow guarantees need descriptors: a path-backed directory is
    refused, naming why"""
    monkeypatch.setattr(storagedir, "DESCRIPTORS_SUPPORTED", False)
    with _open(tmp_path) as root:
        with pytest.raises(PlatformUnsupported, match="descriptor-relative"):
            DirectoryLease.at("abc.lock", FAST, directory=root)


@DESCRIPTORS
def test_the_lease_must_be_directly_in_its_directory(tmp_path):
    """A lease built directly must name a lease directly in its open directory"""
    with _open(tmp_path) as root:
        with pytest.raises(ValueError, match="not directly in"):
            DirectoryLease(None, None, tmp_path / "a" / "b.lock", directory=root)
        with pytest.raises(TypeError, match="StorageDir"):
            DirectoryLease(None, None, tmp_path / "b.lock", directory=str(tmp_path))


@DESCRIPTORS
@pytest.mark.skipif(not POSIX, reason="symlinks need privileges on Windows")
def test_a_symlink_at_a_token_name_is_cleared(tmp_path):
    """A symlink where a holder's token directory should be is never followed: it is
    taken over as stale remains, leaves no ``gone-`` entry and its target untouched"""
    trap = tmp_path / "trap"
    trap.mkdir()
    (trap / HOLDER_FILE).write_text(json.dumps({"stale_after": 10_000}))
    parent = tmp_path / "parent"
    (parent / "abc.lock").mkdir(parents=True)
    (parent / "abc.lock" / ("0" * 32)).symlink_to(trap, target_is_directory=True)
    with _open(parent) as root:
        later = time.time() + 100
        with DirectoryLease.at(
            "abc.lock", BOUNDED, directory=root, clock=lambda: later
        ):
            entries = [p.name for p in (parent / "abc.lock").iterdir()]
            assert len(entries) == 1 and TOKEN.match(entries[0])
            assert entries[0] != "0" * 32
    assert sorted(p.name for p in trap.iterdir()) == [HOLDER_FILE]


@pytest.mark.skipif(
    not POSIX or os.geteuid() == 0, reason="needs POSIX permissions, not root"
)
def test_path_lease_under_a_write_only_directory(tmp_path, monkeypatch):
    """A path lease needs write and search on its directory, not read, as before"""
    monkeypatch.setattr(storage, "_REQUIRED", {})
    dropbox = tmp_path / "dropbox"
    dropbox.mkdir()
    dropbox.chmod(0o300)
    try:
        with DirectoryLease.at(dropbox / "abc.lock", FAST) as lease:
            assert lease.held
    finally:
        dropbox.chmod(0o755)
    assert list(dropbox.iterdir()) == []


def test_a_file_at_a_token_name_is_cleared_by_the_path_form(tmp_path):
    """A regular file where a holder's token directory should be is taken over and
    cleared by a path lease as by a directory lease, leaving no ``gone-`` entry"""
    lockfile = tmp_path / "abc.lock"
    lockfile.mkdir()
    (lockfile / ("0" * 32)).write_text("not a holder")
    later = time.time() + 100
    with DirectoryLease.at(lockfile, BOUNDED, clock=lambda: later):
        entries = [p.name for p in lockfile.iterdir()]
        assert len(entries) == 1 and TOKEN.match(entries[0])
        assert entries[0] != "0" * 32
    assert list(tmp_path.iterdir()) == []


def _open_fds() -> int:
    return len(os.listdir("/dev/fd"))


@DESCRIPTORS
@pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="needs /dev/fd")
def test_a_lease_holds_its_handle_only_while_taken(tmp_path):
    """The lease's own handle is made when it is taken and closed at release, so one
    lease object is entered twice and holds no descriptor between"""
    with _open(tmp_path) as root:
        before = _open_fds()
        lease = DirectoryLease.at("abc.lock", FAST, directory=root)
        assert _open_fds() == before
        with lease:
            assert lease.held
        assert _open_fds() == before
        with lease:
            assert lease.held and lease.prove()
        assert _open_fds() == before
        assert lease.lost is None
    assert list(tmp_path.iterdir()) == []


@DESCRIPTORS
@pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="needs /dev/fd")
def test_a_beat_still_running_at_release_closes_the_handle_itself(tmp_path):
    """A release that does not wait for a beat blocked in the storage hands the take's
    handle to the heartbeat, which closes it after its last operation, not before"""
    import threading

    with _open(tmp_path) as root:
        before = _open_fds()
        lease = DirectoryLease.at("abc.lock", FAST, directory=root)
        lease.__enter__()
        files, beat = lease._files, lease._heartbeat
        real_mkdir, gate, blocked = files.mkdir, threading.Event(), threading.Event()

        def gated(path, mode=None):
            if path.name.startswith("beat-") and not gate.is_set():
                blocked.set()
                gate.wait(BOUND)
            return real_mkdir(path, mode)

        files.mkdir = gated
        _wait(blocked.is_set, "a beat blocked in the storage")
        lease.__exit__(None, None, None)
        assert beat.is_alive()  # the release did not wait for it
        gate.set()
        beat.join(BOUND)
        assert not beat.is_alive()
        # the blocked beat found its token gone, not a closed handle
        assert "closed" not in (lease.lost or "")
        assert _open_fds() == before


@DESCRIPTORS
@pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="needs /dev/fd")
def test_a_failed_take_closes_its_handle(tmp_path, monkeypatch):
    """A take whose storage probe fails keeps no descriptor"""
    from pydra.engine import lease as lease_module

    def unsupported(directory):
        raise storage.StorageUnsupported(95, "no lease here", "x")

    monkeypatch.setattr(lease_module, "require_lease_storage", unsupported)
    with _open(tmp_path) as root:
        before = _open_fds()
        lease = DirectoryLease.at("abc.lock", FAST, directory=root)
        with pytest.raises(storage.StorageUnsupported):
            with lease:
                pass
        assert _open_fds() == before
