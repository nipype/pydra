"""A taker that dies, or stalls until it is itself taken over, before each of its file operations.

``X`` is the dead holder, ``T`` the taker, ``R`` a later one. Losses go to a pool's ``losses/``.
"""

import contextlib
import errno
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from pydra.engine.lease import HOLDER_FILE, DirectoryLease, LeaseSettings, _aside
from pydra.workers.pool.storage import PoolRoot

SETTINGS = LeaseSettings(stale_after=600, timeout=3600, attribute_delay=0)
DIGEST = "d" * 64
OPERATIONS = ("mkdir", "rename", "replace", "link", "rmdir", "unlink")


class Died(BaseException):
    pass


class Claim:
    """The lease of one ticket, whose holder ``X`` stopped long ago"""

    def __init__(self, tmp_path):
        self.pool = PoolRoot.open(tmp_path / "pool", SETTINGS, probe=False)
        self.queue = self.pool.queue("cpu")
        self.path = self.queue.path / "claims" / f"{DIGEST}.lease"
        self.dead = self.lease()
        assert self.dead.try_take() is None
        self.x = self.dead.token_dir.name
        for path in (*self.path.rglob("*"), self.path):
            os.utime(path, (1, 1))

    def lease(self, later: float = 0.0) -> DirectoryLease:
        """A lease on it whose clock is ``later`` seconds ahead"""
        return DirectoryLease.at(
            self.path,
            SETTINGS,
            beat="external",
            clock=lambda: time.time() + later,
            took=lambda broke: self.pool._record_loss(self.queue, DIGEST, broke),
        )

    def losses(self) -> list[str]:
        records = self.pool.losses("cpu", DIGEST)
        return [b["token"] for record in records for b in record["broke"]]

    def entries(self) -> set[str]:
        return {p.name for p in self.path.iterdir()} if self.path.exists() else set()

    def record(self, entry: str) -> dict:
        path = self.path / entry / HOLDER_FILE
        return json.loads(path.read_text()) if path.exists() else {}

    def contents(self) -> set[str]:
        return {str(p.relative_to(self.path)) for p in self.path.rglob("*")}


LATE = 2 * SETTINGS.stale_after


@pytest.fixture
def claim(tmp_path):
    made = Claim(tmp_path)
    yield made
    made.pool.close()


@contextlib.contextmanager
def before_operation(step: int, act):
    """Call ``act`` before the ``step``-th file operation of the block; yields what was called.
    Those of other threads, such as another test's heartbeat, do not count."""
    seen, inside, me = [], [], threading.get_ident()

    def wrapped(real):
        def operation(*args, **kwargs):
            if not inside and threading.get_ident() == me:
                seen.append((real.__name__, *map(str, args[:2])))
                if len(seen) >= step:
                    inside.append(True)
                    try:
                        act(len(seen))
                    finally:
                        inside.clear()
            return real(*args, **kwargs)

        return operation

    with pytest.MonkeyPatch.context() as patch:
        for name in OPERATIONS:
            patch.setattr(os, name, wrapped(getattr(os, name)))
        yield seen


def die(step):
    raise Died


def each_step(run):
    """``run(step)`` for each operation of a takeover, until one is not reached"""
    step = 1
    while run(step):
        step += 1
    assert step > 8  # token, move, mark, record, loss, counted, removal


def test_a_taker_that_dies_at_any_step_leaves_one_holder_and_one_loss(tmp_path):
    """A taker of the dead holder, one that comes at once and one that comes once ``T`` is stale:
    the first leaves a takeover that ``T`` won, the second never waits for more"""

    def run(step):
        claim = Claim(tmp_path / str(step))
        taker = claim.lease()
        with before_operation(step, die):
            try:
                assert taker.try_take() is None
                died = False
            except Died:
                died = True
        if died:
            left = claim.entries()
            tokens = {claim.record(e).get("token") for e in left - {claim.x}} - {None}
            own = {_aside("making", t) for t in tokens} | tokens
            won = claim.x not in left and bool(own & left)
            at_once = claim.lease()
            taken = at_once.try_take() is None
            assert taken is not won, left
            holder = at_once
            if not taken:
                assert claim.entries() == left  # a fresh takeover is left as it is
                holder = claim.lease(later=LATE)
                assert holder.try_take() is None
            assert holder.prove()
            holder.__exit__(None, None, None)
            assert not claim.path.exists()
        else:
            taker.__exit__(None, None, None)
        assert claim.losses().count(claim.x) == 1
        assert len(claim.losses()) <= 2  # and the taker's own, once it held
        claim.pool.close()
        return died

    each_step(run)


@pytest.mark.parametrize("released", [False, True])
def test_a_taker_that_stalls_at_any_step_finds_that_it_lost(tmp_path, released):
    """It wakes after another took the lease, and changes nothing of that one's"""

    def run(step):
        claim = Claim(tmp_path / str(step))
        taker, other = claim.lease(), claim.lease(later=LATE)
        after = []

        def stall(at):
            if at == step:
                assert other.try_take() is None
                if released:
                    other.__exit__(None, None, None)
                after.append((claim.contents() if claim.path.exists() else None))

        with before_operation(step, stall) as seen:
            taken = taker.try_take() is None
        if not after:
            assert taken and taker.prove()
            claim.pool.close()
            return False
        if released:
            # stalled before it judged the holder, it finds the lease free
            assert not taken or taker.broke == [] or not taker.prove()
            taker.__exit__(None, None, None)
            assert not claim.path.exists()
        else:
            if taken:  # stalled after its last look, it finds out as any holder does
                assert any("proof-" in path for _, path, *_ in seen[: step - 1])
                assert not taker.prove()
            assert other.prove() and claim.contents() == after[0]
            other.__exit__(None, None, None)
        assert claim.losses().count(claim.x) == 1
        assert len(set(claim.losses())) == len(claim.losses())
        claim.pool.close()
        return True

    each_step(run)


@pytest.mark.parametrize("act", ["prove", "release"])
def test_a_slow_holder_acts_at_any_step_of_its_takeover(tmp_path, act):
    """It holds until its directory is moved, and not after; released before that, nothing is lost,
    and one that renews before it is judged keeps the lease"""

    def run(step):
        claim = Claim(tmp_path / str(step))
        slow, taker = claim.dead, claim.lease()
        reached = []

        def wake(at):
            if at == step:
                held = claim.x in claim.entries()
                reached.append(held)
                assert slow.prove() is held
                if act == "release":
                    slow.__exit__(None, None, None)

        with before_operation(step, wake):
            taken = taker.try_take() is None
        if not reached:
            claim.pool.close()
            return False
        gave_up = act == "release" and reached[0]
        if gave_up:
            assert taken or claim.lease().try_take() is None
        elif taken:
            assert taker.prove() and not slow.prove()
        else:  # it renewed before it was judged
            assert slow.prove()
        assert claim.losses() == ([claim.x] if taken and not gave_up else [])
        claim.pool.close()
        return True

    each_step(run)


def test_a_loss_that_cannot_be_recorded_is_left_to_the_next_taker(claim):
    def full(broke):
        raise OSError(28, "No space left on device")

    taker = claim.lease()
    taker.took = full
    with pytest.raises(OSError, match="No space"):
        taker.try_take()
    assert not taker.held and claim.losses() == []
    after = claim.lease()
    assert after.try_take() is None
    assert claim.losses() == [claim.x]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
def test_a_lease_with_unreadable_records_is_taken_over(tmp_path):
    """Those of ``X`` and of a taker that died at any step, as another user leaves them"""

    def run(step):
        claim = Claim(tmp_path / str(step))
        (claim.path / claim.x / HOLDER_FILE).chmod(0)
        if os.access(claim.path / claim.x / HOLDER_FILE, os.R_OK):
            pytest.skip("the record stays readable (running as root)")
        taker = claim.lease(later=2 * SETTINGS.max_honoured_stale_after)
        with before_operation(step, die):
            try:
                assert taker.try_take() is None
                died = False
            except Died:
                died = True
        if died:
            for record in claim.path.rglob(HOLDER_FILE):
                record.chmod(0)
            after = claim.lease(later=4 * SETTINGS.max_honoured_stale_after)
            assert after.try_take() is None and after.prove()
            after.__exit__(None, None, None)
            assert not claim.path.exists()
        else:
            assert claim.losses() == [claim.x]
        claim.pool.close()
        return died

    each_step(run)


def test_a_listing_from_before_a_takeover_takes_nothing(claim, monkeypatch):
    """On a network file system a listing may be older than the takeover: the move by name fails"""
    record = claim.dead.holder()
    taker = claim.lease()
    assert taker.try_take() is None
    held = claim.contents()
    late = claim.lease(later=LATE)
    late._prepare()
    monkeypatch.setattr(
        DirectoryLease, "_holding", lambda self, entries: (record, [claim.x])
    )
    monkeypatch.setattr(DirectoryLease, "_newest_mtime", lambda *args: (1.0, None))
    real_lstat, x = os.lstat, claim.path / claim.x
    monkeypatch.setattr(  # its attributes are cached as well
        os, "lstat", lambda p, **k: real_lstat(claim.path if Path(p) == x else p, **k)
    )
    assert late._judge() is False
    monkeypatch.undo()
    assert taker.prove() and claim.contents() == held
    assert claim.losses() == [claim.x]


def test_what_a_listing_does_not_show_yet_is_counted_by_the_next_taker(
    claim, monkeypatch
):
    """``T`` died before it counted ``X``, and the next taker's listing does not show ``X``"""
    taker = claim.lease()

    def dead(broke):
        raise Died

    taker.took = dead
    with monkeypatch.context() as patch:
        patch.setattr(DirectoryLease, "_withdraw", lambda self, *names: None)
        patch.setattr(DirectoryLease, "_release", lambda self: None)
        with pytest.raises(Died):
            taker.try_take()
    [token] = [e for e in claim.entries() if not e.startswith("gone-")]
    hidden, real = _aside("taken", token), os.listdir
    monkeypatch.setattr(
        os, "listdir", lambda path=".": [e for e in real(path) if e != hidden]
    )
    second = claim.lease(later=LATE)
    assert second.try_take() is None
    monkeypatch.undo()
    second.__exit__(None, None, None)
    assert claim.losses() == [token]
    third = claim.lease()
    assert third.try_take() is None
    assert claim.losses() == [token, claim.x]
    assert (third.token_dir / HOLDER_FILE).exists()


def killed_after_moving_the_holder(claim, monkeypatch) -> str:
    """The token of a taker that died before its own directory had its name"""
    real = DirectoryLease._claim

    def claimed(self, source, target):
        if source != claim.x:
            raise Died
        return real(self, source, target)

    with monkeypatch.context() as patch:
        patch.setattr(DirectoryLease, "_claim", claimed)
        patch.setattr(DirectoryLease, "_withdraw", lambda self, *names: None)
        with pytest.raises(Died):
            claim.lease().try_take()
    [token] = {claim.record(e)["token"] for e in claim.entries()} - {claim.x}
    return token


def test_a_rival_that_read_the_lease_during_a_rename_does_not_hold_it_too(
    claim, monkeypatch
):
    """It lists ``T``'s directory under its first name, which is gone when it reads the record,
    so ``X`` seems left by a taker that gave up"""
    taker, rival, results = claim.lease(), claim.lease(), []
    real, inside = DirectoryLease._holding, []

    def holding(self, entries):
        if self is rival and not inside:
            inside.append(True)
            assert taker._claim(making, token)
        return real(self, entries)

    record = claim.record(claim.x)
    token = killed_after_moving_the_holder(claim, monkeypatch)
    making = _aside("making", token)
    monkeypatch.setattr(DirectoryLease, "_holding", holding)
    results.append(rival.try_take() is None)
    results.append(taker._hold_taken(token, claim.x, record, 1.0, False))
    assert inside and results == [False, False]  # each saw the other
    taker._withdraw(making, token)
    assert claim.lease().try_take() is None
    assert claim.losses() == [claim.x]


def test_a_directory_being_made_is_swept_whole(claim, monkeypatch):
    """``T`` stalls before it moves ``X``, which releases; what another clears cannot be held"""
    taker = claim.lease()
    real = DirectoryLease._claim

    def claimed(self, source, target):
        if self is taker and source == claim.x:
            claim.dead.__exit__(None, None, None)
            other = claim.lease()
            assert other.try_take() is None
            assert claim.entries() == {other.token_dir.name}
            other.__exit__(None, None, None)
        return real(self, source, target)

    monkeypatch.setattr(DirectoryLease, "_claim", claimed)
    assert taker.try_take() is not None or taker.prove()
    assert claim.losses() == []


def test_a_counted_entry_a_rival_moved_goes_with_the_release(claim):
    """The rival moves it just before the winner clears it, and gives up"""
    taker = claim.lease()
    record = taker.took

    def took(broke):
        record(broke)
        [entry] = [e for e in claim.entries() if claim.record(e)["token"] == claim.x]
        os.rename(claim.path / entry, claim.path / f"gone-{'0' * 32}")

    def moved_again(source, target, *args):
        if Path(target).name == f"gone-{claim.x}":
            raise FileNotFoundError(2, "moved", str(source))
        return real(source, target, *args)

    taker.took, real = took, os.rename
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "rename", moved_again)
        assert taker.try_take() is None
    taker.__exit__(None, None, None)
    assert not claim.path.exists() and claim.losses() == [claim.x]


@pytest.mark.parametrize("recorded", [True, False])
def test_a_directory_being_removed_cannot_become_the_holders(
    claim, monkeypatch, recorded
):
    """``T`` gives its directory its name while another removes what is in it, having looked at
    the record before or after ``T`` wrote it"""
    token = killed_after_moving_the_holder(claim, monkeypatch)
    making, real, renamed = _aside("making", token), os.unlink, []
    if not recorded:
        record = claim.path / making / HOLDER_FILE
        data, look = record.read_text(), DirectoryLease._gone
        record.unlink()

        def looked(self, entries):
            seen = look(self, entries)
            record.write_text(data)
            return seen

        monkeypatch.setattr(DirectoryLease, "_gone", looked)

    def unlink(path, *args, **kwargs):
        if not renamed:
            with contextlib.suppress(OSError):
                os.rename(claim.path / making, claim.path / token)
            renamed.append((claim.path / token).exists())
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink)
    claim.lease()._sweep([making])
    assert renamed == [False]


def test_a_loser_leaves_the_directory_of_a_taker_about_to_hold(claim, monkeypatch):
    killed_after_moving_the_holder(claim, monkeypatch)
    left = claim.contents()
    claim.lease()._remove(claim.path / f"gone-{'0' * 32}")
    assert claim.contents() == left


def test_a_taker_whose_record_was_removed_does_not_hold(claim):
    """A worker of an earlier version can remove it while ``T`` renames its directory"""
    taker = claim.lease()
    record = taker.took

    def took(broke):
        record(broke)
        [holder] = [e for e in claim.entries() if not e.startswith("gone-")]
        (claim.path / holder / HOLDER_FILE).unlink()

    taker.took = took
    assert taker.try_take() is not None and not taker.held
    after = claim.lease()
    assert after.try_take() is None
    assert claim.record(after.token_dir.name) and claim.losses() == [claim.x]


@pytest.mark.parametrize("free", [True, False])
def test_a_lost_reply_to_a_mkdir_is_no_error(claim, monkeypatch, free):
    """NFS sends the request again and answers that the directory exists"""
    if free:
        claim.dead.__exit__(None, None, None)
    real, lost = os.mkdir, []

    def mkdir(path, *args, **kwargs):
        real(path, *args, **kwargs)
        if Path(path).parent == claim.path and not lost:
            lost.append(path)
            raise FileExistsError(17, "File exists", str(path))

    monkeypatch.setattr(os, "mkdir", mkdir)
    taker = claim.lease()
    assert taker.try_take() is None and taker.prove() and lost
    assert claim.losses() == ([] if free else [claim.x])


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no ESTALE")
def test_a_lease_removed_while_it_is_listed_is_no_error(claim, monkeypatch):
    """NFS answers ESTALE for a directory that another host removed after it was opened"""
    real, stale = os.listdir, []

    def listdir(path="."):
        if Path(path) == claim.path and not stale:
            stale.append(path)
            claim.dead.__exit__(None, None, None)
            raise OSError(errno.ESTALE, "Stale file handle", str(path))
        return real(path)

    monkeypatch.setattr(os, "listdir", listdir)
    taker = claim.lease()
    if taker.try_take() is not None:
        assert taker.try_take() is None
    assert stale and taker.prove() and claim.losses() == []


def test_a_loser_whose_directory_cannot_be_removed_does_not_hold(claim, monkeypatch):
    """NFS keeps a file that another process of the host has open, and so its directory"""
    real = os.rmdir

    def rmdir(path, *args, **kwargs):
        if Path(path) != claim.path:
            raise OSError(errno.ENOTEMPTY, "Directory not empty", str(path))
        return real(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "rmdir", rmdir)
        patch.setattr(DirectoryLease, "_hold_taken", lambda self, *args: False)
        assert claim.lease().try_take() is not None
    after = claim.lease()
    assert after.try_take() is None and claim.losses() == [claim.x]
    after.__exit__(None, None, None)
    assert not claim.path.exists()


def test_a_directory_removed_while_its_record_is_written_is_a_lost_takeover(
    claim, monkeypatch
):
    def removed(self, *args):
        raise OSError(22, "Invalid argument")  # APFS

    monkeypatch.setattr(DirectoryLease, "_write_holder", removed)
    assert claim.lease().try_take() is not None
    assert claim.entries() == {claim.x}


RACER = """
import json, sys
from pathlib import Path
from pydra.engine.lease import DirectoryLease, LeaseSettings
print(json.dumps("ready"), flush=True)
for line in sys.stdin:
    lease = DirectoryLease.at(
        Path(line.strip()), LeaseSettings(), beat="external", ended=lambda n: n == "dead"
    )
    # until one has it: on Windows an open file of one makes another's rename fail
    taken = Path(line.strip() + ".taken")
    while not (won := lease.try_take() is None) and not taken.exists():
        pass
    taken.touch()
    for _ in range(0 if won else 20):
        won = won or lease.try_take() is None
    print(json.dumps([b["token"] for b in lease.broke] if won else None), flush=True)
    sys.stdin.readline()
    lease.__exit__(None, None, None)
    print(json.dumps("released"), flush=True)
"""


def test_each_win_among_8_processes_has_its_loss(tmp_path):
    racers = [
        subprocess.Popen(
            [sys.executable, "-c", RACER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        for _ in range(8)
    ]

    def tell(line):
        for racer in racers:
            racer.stdin.write(f"{line}\n")
            racer.stdin.flush()
        return hear()

    def hear():
        return [json.loads(racer.stdout.readline()) for racer in racers]

    try:
        hear()
        for n in range(20):
            path = tmp_path / str(n)
            dead = DirectoryLease.at(path, SETTINGS, beat="external", name="dead")
            assert dead.try_take() is None
            token = dead.token_dir.name
            # one holder a round, with the one loss; the others try 20 times more
            assert [won for won in tell(path) if won is not None] == [[token]]
            tell("release")
    finally:
        for racer in racers:
            racer.kill()
            racer.communicate()
