"""A named lease relative to an open directory (`DirectoryLease.under`)."""

import errno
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


@DESCRIPTORS
def test_named_lease_under_an_open_directory(tmp_path):
    """A lease taken under an open directory has the path form's layout and record, and
    excludes a path lease of the same directory"""
    with _open(tmp_path) as root:
        lease = DirectoryLease.under(root, "abc.lock", FAST)
        with lease:
            assert lease.held
            token = _token(tmp_path / "abc.lock")
            record = json.loads((token / HOLDER_FILE).read_text())
            assert set(record) >= {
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


@DESCRIPTORS
def test_path_lease_excludes_a_directory_lease(tmp_path):
    """A lease under an open directory waits behind a path lease of the same directory"""
    with _open(tmp_path) as root:
        with DirectoryLease.at(tmp_path / "abc.lock", FAST):
            with pytest.raises(LeaseTimeout):
                with DirectoryLease.under(root, "abc.lock", IMPATIENT):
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
        with DirectoryLease.under(root, "abc.lock", FAST, clock=lambda: later):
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
        with DirectoryLease.under(root, "abc.lock", FAST) as lease:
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
                DirectoryLease.under(root, "abc.lock", FAST, mode=0o750)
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
                with DirectoryLease.under(root, "abc.lock", FAST):
                    pass
        finally:
            locked.chmod(0o755)
    assert type(by_descriptor.value) is type(by_path.value)
    assert list(locked.iterdir()) == []


@DESCRIPTORS
def test_lease_beats_and_expires_as_usual(tmp_path):
    """A lease under an open directory beats on its own thread, and takes over a holder
    that stopped beating once it is stale"""
    lockfile = tmp_path / "abc.lock"
    with _open(tmp_path) as root:
        with DirectoryLease.under(root, "abc.lock", FAST):
            first = newest_mark(lockfile)
            _wait(lambda: newest_mark(lockfile) > first, "a beat")
        # a holder with no beater stops renewing once taken
        silent = DirectoryLease.at(lockfile, FAST, beat="external")
        silent.__enter__()
        try:
            taker = DirectoryLease.under(root, "abc.lock", FAST)
            with taker:
                assert len(taker.broke) == 1
            assert not silent.prove()
        finally:
            silent.__exit__(None, None, None)


@DESCRIPTORS
def test_a_directory_lease_has_its_own_beat(tmp_path):
    """A lease under an open directory cannot be beaten by another process"""
    with _open(tmp_path) as root:
        with pytest.raises(ValueError, match="thread"):
            DirectoryLease(
                None, None, tmp_path / "abc.lock", beat="external", directory=root
            )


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
        assert set(record) >= {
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
    with DirectoryLease.under(root, "abc.lock", FAST) as lease:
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
        with DirectoryLease.under(root, "abc.lock", FAST) as lease:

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
        with DirectoryLease.under(root, "abc.lock", FAST):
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
            DirectoryLease.under(root, "abc.lock", FAST)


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
        with DirectoryLease.under(root, "abc.lock", BOUNDED, clock=lambda: later):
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
        lease = DirectoryLease.under(root, "abc.lock", FAST)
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
        lease = DirectoryLease.under(root, "abc.lock", FAST)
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
        assert lease.lost is None
        lease.__enter__()  # taken again while the old beat is still blocked
        gate.set()
        beat.join(BOUND)
        assert not beat.is_alive()
        # the old beat found its token gone: no loss of the new take
        assert lease.held and lease.lost is None
        lease.__exit__(None, None, None)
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
        lease = DirectoryLease.under(root, "abc.lock", FAST)
        with pytest.raises(storage.StorageUnsupported):
            with lease:
                pass
        assert _open_fds() == before


@pytest.mark.skipif(not POSIX, reason="symlinks need privileges on Windows")
def test_a_symlink_at_a_token_name_is_cleared_by_the_path_form(tmp_path):
    """A path lease never follows a symlink where a holder's token directory should be:
    it is removed as stale remains, and its target is left untouched"""
    trap = tmp_path / "trap"
    (trap / "sub").mkdir(parents=True)
    (trap / "file").write_text("keep")
    lockfile = tmp_path / "abc.lock"
    lockfile.mkdir()
    (lockfile / ("0" * 32)).symlink_to(trap, target_is_directory=True)
    later = time.time() + 100
    with DirectoryLease.at(lockfile, BOUNDED, clock=lambda: later):
        entries = [p.name for p in lockfile.iterdir()]
        assert len(entries) == 1 and TOKEN.match(entries[0])
    assert sorted(p.name for p in trap.iterdir()) == ["file", "sub"]
    assert (trap / "file").read_text() == "keep"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["trap"]


@DESCRIPTORS
@pytest.mark.timeout(60)
def test_a_removed_directory_fails_the_take_at_once(tmp_path):
    """A take under an open directory that was removed raises `FileNotFoundError`, not a
    `LeaseTimeout` after the whole wait"""
    parent = tmp_path / "parent"
    parent.mkdir()
    patient = LeaseSettings(stale_after=0.5, timeout=3600, attribute_delay=0)
    with _open(parent) as root:
        lease = DirectoryLease.under(root, "abc.lock", patient)
        with lease:
            pass
        parent.rmdir()
        with pytest.raises(FileNotFoundError, match="removed"):
            with lease:
                pass


def _stale(*args, **kwargs):
    """What an NFS client answers for an operation through a handle of a removed directory"""
    raise OSError(errno.ESTALE, os.strerror(errno.ESTALE))


@DESCRIPTORS
@pytest.mark.timeout(60)
def test_a_stale_handle_of_a_removed_directory_fails_the_take_at_once(
    tmp_path, monkeypatch
):
    """A take under an open directory removed on an NFS server, whose handle then answers
    ``ESTALE``, raises the `FileNotFoundError` a local file system gives"""
    parent = tmp_path / "parent"
    parent.mkdir()
    patient = LeaseSettings(stale_after=0.5, timeout=3600, attribute_delay=0)
    with _open(parent) as root:
        lease = DirectoryLease.under(root, "abc.lock", patient)
        with lease:
            pass
        parent.rmdir()
        monkeypatch.setattr(StorageDir, "fstat", _stale)
        with pytest.raises(FileNotFoundError, match="removed"):
            with lease:
                pass


@DESCRIPTORS
def test_a_lease_directory_removed_on_nfs_while_listed_reads_as_absent(
    tmp_path, monkeypatch
):
    """A lease directory its holder removes between its opening and its listing, which
    then answers ``ESTALE`` on NFS, reads as absent, as ``ENOENT`` does"""
    from pydra.engine.lease import _DirectoryFiles

    lockfile = tmp_path / "abc.lock"
    lockfile.mkdir()

    def removed_then_stale(self):
        lockfile.rmdir()
        _stale()

    with _open(tmp_path) as root:
        files = _DirectoryFiles(root)
        monkeypatch.setattr(StorageDir, "names", removed_then_stale)
        with pytest.raises(FileNotFoundError, match="removed"):
            files.listdir(lockfile)


@DESCRIPTORS
def test_a_lease_directory_replaced_on_nfs_while_listed_reads_as_absent(
    tmp_path, monkeypatch
):
    """A lease directory renamed aside and made again by another process between its
    opening and its listing, which then answers ``ESTALE`` on NFS, reads as absent: the
    directory listed is gone, though one is again at its path"""
    from pydra.engine.lease import _DirectoryFiles

    lockfile = tmp_path / "abc.lock"
    lockfile.mkdir()

    def replaced_then_stale(self):
        lockfile.rename(tmp_path / "aside")
        lockfile.mkdir()
        _stale()

    with _open(tmp_path) as root:
        files = _DirectoryFiles(root)
        monkeypatch.setattr(StorageDir, "names", replaced_then_stale)
        with pytest.raises(FileNotFoundError, match="removed"):
            files.listdir(lockfile)


@DESCRIPTORS
def test_a_stale_listing_of_a_lease_directory_that_exists_is_not_read_as_absent(
    tmp_path, monkeypatch
):
    """An ``ESTALE`` listing of a lease directory that is still there is raised as it is,
    not read as a removal"""
    from pydra.engine.lease import _DirectoryFiles

    lockfile = tmp_path / "abc.lock"
    lockfile.mkdir()
    with _open(tmp_path) as root:
        files = _DirectoryFiles(root)
        monkeypatch.setattr(StorageDir, "names", _stale)
        with pytest.raises(OSError) as info:
            files.listdir(lockfile)
    assert info.value.errno == errno.ESTALE
    assert not isinstance(info.value, FileNotFoundError)


@DESCRIPTORS
def test_a_stale_holder_record_read_is_unreadable_and_judged_by_the_cap(
    tmp_path, monkeypatch
):
    """An ``ESTALE`` read of a live holder's record counts as an unreadable record, so
    the holder is judged by ``max_honoured_stale_after``, not the taker's own window"""
    from pydra.engine.lease import holder_stale_after

    held = LeaseSettings(stale_after=600, timeout=3600, attribute_delay=0)
    taker = LeaseSettings(
        stale_after=600, timeout=3600, attribute_delay=0, max_honoured_stale_after=1200
    )
    with _open(tmp_path) as root:
        holder = DirectoryLease.under(root, "abc.lock", held)
        contender = DirectoryLease.under(root, "abc.lock", taker)
        with holder:
            monkeypatch.setattr(StorageDir, "open_read", _stale)
            record, entries = contender._read_holder()
            monkeypatch.undo()
            assert entries
            assert record is None
            assert contender._record_unreadable
            assert (
                holder_stale_after(
                    record, taker, unreadable=contender._record_unreadable
                )
                == 1200
            )


@DESCRIPTORS
def test_a_held_lease_listed_as_removed_is_neither_taken_over_nor_moved(tmp_path):
    """A contender whose listing of a live holder's lease directory raises
    `FileNotFoundError` (a stale handle read as a removal) and whose clock shows the lease
    long stale neither takes the lease nor renames the holder's token"""
    with _open(tmp_path) as root:
        holder = DirectoryLease.under(root, "abc.lock", FAST)
        contender = DirectoryLease.under(
            root, "abc.lock", FAST, clock=lambda: time.time() + 3600
        )

        def removed(path):
            raise FileNotFoundError(errno.ENOENT, "removed", str(path))

        with holder:
            token = holder.token_dir
            contender._idle.listdir = removed
            assert not contender._attempt()
            assert not contender.held
            assert holder.held
            assert token.is_dir()
            assert [p.name for p in (tmp_path / "abc.lock").iterdir()] == [token.name]


@DESCRIPTORS
@pytest.mark.timeout(60)
def test_a_lease_removed_right_after_it_was_made_is_a_lost_take(tmp_path, monkeypatch):
    """A lease directory removed by another party (a releasing holder's last ``rmdir``)
    between its ``mkdir`` and its ``fchmod`` loses that take, and the next take holds it;
    the open directory is not reported removed"""
    real_mkdir = os.mkdir
    removed = []

    def made_then_removed_once(path, mode=0o777, *, dir_fd=None):
        real_mkdir(path, mode, dir_fd=dir_fd)
        if path == "abc.lock" and not removed:
            os.rmdir(path, dir_fd=dir_fd)
            removed.append(path)

    with _open(tmp_path) as root:
        lease = DirectoryLease.under(root, "abc.lock", FAST, mode=0o750)
        monkeypatch.setattr(os, "mkdir", made_then_removed_once)
        with lease:
            assert removed == ["abc.lock"]
            assert _token(tmp_path / "abc.lock").is_dir()


@DESCRIPTORS
def test_the_directory_form_reads_a_legacy_lock_file(tmp_path):
    """A regular file at the lease's name, an earlier pydra's lock, is read for its
    holder through the directory as through a path"""
    (tmp_path / "abc.lock").write_text("123\nsomehost\n")
    with _open(tmp_path) as root:
        lease = DirectoryLease.under(root, "abc.lock", FAST)
        assert lease.holder() == {"pid": 123, "host": "somehost"}


@DESCRIPTORS
def test_under_names_one_component_and_at_takes_a_path(tmp_path):
    with _open(tmp_path) as root:
        for name in ("a/b.lock", "", ".", ".."):
            with pytest.raises(ValueError, match="one path component"):
                DirectoryLease.under(root, name, FAST)
        with pytest.raises(TypeError):
            DirectoryLease.at("abc.lock", FAST, directory=root)


@pytest.mark.parametrize("mode", [0o10000, -1])
def test_a_mode_beyond_the_permission_bits_is_refused_by_both_forms(tmp_path, mode):
    with pytest.raises(ValueError, match="mode"):
        DirectoryLease.at(tmp_path / "abc.lock", FAST, mode=mode)
    if DESCRIPTORS_SUPPORTED:
        with _open(tmp_path) as root:
            with pytest.raises(ValueError, match="mode"):
                DirectoryLease.under(root, "abc.lock", FAST, mode=mode)


def test_a_beat_that_ended_hands_the_handle_back():
    """The release hands its handle to a heartbeat still running, which closes it; one
    that has ended refuses it, so the release closes it"""
    from pydra.engine.lease import _Heartbeat

    lease = DirectoryLease.at(Path("unused.lock"), FAST)
    beat = _Heartbeat(lease, Path("unused.lock") / ("0" * 32))
    closed = []

    class Files:
        def close(self):
            closed.append(True)

    assert beat.hand_over(Files()) is True  # not ended: it will close it
    beat.stopped.set()
    beat.run()
    assert closed == [True]
    assert beat.hand_over(Files()) is False


RACER = """
import os, sys, time
from pathlib import Path
from pydra.engine.lease import DirectoryLease, LeaseSettings
from pydra.utils.storagedir import StorageDir, StorePolicy

parent, form, go = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
settings = LeaseSettings(stale_after=2, timeout=60, attribute_delay=0)
while not go.exists():
    time.sleep(0.005)
root = StorageDir.open_root(parent, StorePolicy(), trust="trusted")
for _ in range(5):
    lease = (
        DirectoryLease.under(root, "abc.lock", settings)
        if form == "directory"
        else DirectoryLease.at(parent / "abc.lock", settings)
    )
    with lease:
        os.mkdir(parent / "inside")  # fails if another holder is inside
        time.sleep(0.01)
        os.rmdir(parent / "inside")
"""


@DESCRIPTORS
@pytest.mark.timeout(120)
def test_path_and_directory_leases_exclude_each_other_across_processes(tmp_path):
    """Six processes, three of each form, take one lease five times each: no two are
    ever inside it at once"""
    import subprocess

    script, go = tmp_path / "racer.py", tmp_path / "go"
    script.write_text(RACER)
    parent = tmp_path / "parent"
    parent.mkdir()
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), str(parent), form, str(go)],
            stderr=subprocess.PIPE,
            text=True,
        )
        for form in ("path", "directory") * 3
    ]
    go.touch()
    for proc in procs:
        _, err = proc.communicate(timeout=100)
        assert proc.returncode == 0, err
    assert list(parent.iterdir()) == []
