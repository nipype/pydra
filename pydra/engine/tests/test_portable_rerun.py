"""`read_succeeded` through the reuse hook, and rerun as evict-and-replace, for a
`PortableStore` (RFC 0003 sections 5.2, 7.3 and 10, P6)."""

import errno
import os
import sys
import time
import types
import uuid

import cloudpickle
from pydra.engine.lease import LeaseSettings
from pydra.engine.portable.identity import PydraIdentityV1
import pytest

from pydra.compose import python, workflow
from pydra.engine.portable.reuse import Miss, Replace, Verdict
from pydra.engine.portable.store import StoreNotWritable
from pydra.engine.submitter import Submitter
from pydra.utils.storagedir import StorageDir
from pydra.workers.pool.pool import _never_reusable

from .test_portable_quarantine import quarantined
from .test_portable_reuse import Scripted, jobfor, licences, put
from .test_portable_store import make
from .test_portable_workdirs import job_in

cloudpickle.register_pickle_by_value(sys.modules[__name__])


@python.define
def _Tick(log: str) -> int:
    """Not deterministic: the number of times it has run."""
    with open(log, "a") as f:
        f.write("ran\n")
    with open(log) as f:
        return len(f.readlines())


@python.define
def _Const(log: str) -> int:
    """Deterministic: logs each run, always returns 7."""
    with open(log, "a") as f:
        f.write("ran\n")
    return 7


@workflow.define
def _Inner(log: str) -> int:
    tick = workflow.add(_Tick(log=log), name="tick")
    return tick.out


@workflow.define
def _Outer(log: str) -> int:
    inner = workflow.add(_Inner(log=log), name="inner")
    return inner.out


class _Calls:
    """Counts the os-level metadata calls a read makes."""

    def __init__(self, monkeypatch):
        self.n = 0
        for name in ("lstat", "stat", "open", "fstat", "scandir"):
            monkeypatch.setattr(os, name, self._counting(getattr(os, name)))
        self.n = 0  # patching itself may stat

    def _counting(self, real):
        def counting(*a, **kw):
            self.n += 1
            return real(*a, **kw)

        return counting


def _store_and_job(tmp_path, **kw):
    store = make(tmp_path, **kw)
    return store, jobfor(tmp_path, store)


# -- read_succeeded --------------------------------------------------------------------------------


def test_read_succeeded_one_lstat_on_miss(tmp_path, monkeypatch):
    hook = Scripted()
    store, job = _store_and_job(tmp_path, reuse=hook)
    put(
        store, job, "other", out=7
    )  # the checksum has a directory; the job's own entry is absent
    args = (
        job.checksum,
        job.context,
        job.task,
    )  # computed lazily: not part of the read
    calls = _Calls(monkeypatch)
    got = store.read_succeeded(*args)
    n, calls.n = calls.n, 0  # read before an assertion runs, which may stat for itself
    assert (
        got is None and n == 1
    )  # one os.lstat of the joined path: no directory is opened
    assert hook.log == []  # no ranking, no verdict, no read: one existence check
    absent = jobfor(tmp_path, store, a=2)  # no directory for its checksum at all
    args = (absent.checksum, absent.context, absent.task)
    calls.n = 0
    got = store.read_succeeded(*args)
    n, calls.n = calls.n, 0
    assert got is None and n == 1
    monkeypatch.undo()
    put(store, job, None, out=5)
    got = store.read_succeeded(job.checksum, job.context, job.task)
    assert got.outputs.out == 5
    assert hook.calls("served") == [("served", None)]


def test_read_succeeded_none_on_verify_or_refuse(tmp_path):
    hook = Scripted()
    store, job = _store_and_job(tmp_path, reuse=hook)
    put(store, job, None, out=5)
    read = lambda: store.read_succeeded(
        job.checksum, job.context, job.task
    )  # noqa: E731
    for verdict in (Verdict.VERIFY, Verdict.REFUSE, Verdict.SKIP):
        hook.verdicts = {None: verdict}
        hook.log.clear()
        assert read() is None, verdict
        assert hook.calls("served") == []
    hook.verdicts = {}
    assert read().outputs.out == 5
    # an entry that does not verify is not served either
    victim = store.entry_path(job.checksum, job.context)
    victim.chmod(0o755)
    (victim / "entry.json").chmod(0o644)
    (victim / "entry.json").write_text("{")
    assert read() is None


# -- rerun -------------------------------------------------------------------------------------------


def _run(tmp_path, store, log, rerun=False):
    with Submitter(worker="debug", store=store, cache_root=tmp_path / "pc") as sub:
        job = job_in(sub, _Tick(log=str(log)))
        return job, job.run(rerun=rerun)


def test_rerun_evicts_and_replaces(tmp_path):
    log = tmp_path / "log"
    store = make(tmp_path)
    first_job, first = _run(tmp_path, store, log)
    assert first.outputs.out == 1
    again_job, again = _run(tmp_path, store, log)  # no rerun: served
    assert again.outputs.out == 1 and log.read_text() == "ran\n"
    job, fresh = _run(tmp_path, store, log, rerun=True)
    assert fresh.outputs.out == 2 and log.read_text() == "ran\nran\n"
    assert fresh.committed.won and fresh.committed.stored and not fresh.committed.served
    assert store.read_own(job).outputs.out == 2  # the stored result is the fresh one
    assert len(quarantined(store.path)) == 1  # the replaced entry, for collect
    _, served = _run(tmp_path, store, log)
    assert served.outputs.out == 2 and log.read_text() == "ran\nran\n"


def test_rerun_loses_race_returns_fresh(tmp_path, monkeypatch):
    log = tmp_path / "log"
    hook = Scripted()
    store = make(tmp_path, reuse=hook)
    _run(tmp_path, store, log)
    real = store._evict

    def evict_then_another_commits(root, ref, expected):
        real(root, ref, expected)  # our eviction takes, then a fresh result lands
        store.publish(
            job_ref.checksum, None, dict(job_ref.context), {"out": 99}, job_ref.task,
            None,
        )  # fmt: skip

    with Submitter(worker="debug", store=store, cache_root=tmp_path / "pc") as sub:
        job_ref = job_in(sub, _Tick(log=str(log)))
        monkeypatch.setattr(store, "_evict", evict_then_another_commits)
        fresh = job_ref.run(rerun=True)
    # the rerun never serves the occupant and never overwrites it
    assert fresh.outputs.out == 2 and log.read_text() == "ran\nran\n"
    assert fresh.stored is False and fresh.committed.won is False
    assert fresh.committed.served is False and fresh.committed.kept is not None
    assert hook.calls("served") == []
    assert (
        store.read_own(job_ref).outputs.out == 99
    )  # the concurrent fresh result stands


def test_rerun_non_owner_cannot_evict_keeps_stored_false(tmp_path, monkeypatch):
    log = tmp_path / "log"
    hook = Scripted()
    store = make(tmp_path, reuse=hook)
    _run(tmp_path, store, log)

    def refuse(root, ref, expected):
        raise StoreNotWritable(errno.EACCES, "not the owner", str(ref.cdir))

    with Submitter(worker="debug", store=store, cache_root=tmp_path / "pc") as sub:
        job = job_in(sub, _Tick(log=str(log)))
        monkeypatch.setattr(store, "_evict", refuse)
        fresh = job.run(rerun=True)
    assert fresh.outputs.out == 2 and fresh.stored is False  # a fresh computation
    assert fresh.committed.served is False and hook.calls("served") == []
    assert store.read_own(job).outputs.out == 1  # the old entry is still the stored one
    assert quarantined(store.path) == []


# -- a REPLACE verdict commits over the entry it refuses ----------------------------------------------


def test_replace_verdict_commits_over_the_refused_entry(tmp_path):
    log = tmp_path / "log"
    hook = Scripted()
    store = make(tmp_path, reuse=hook)
    _run(tmp_path, store, log)
    hook.default = Verdict.REPLACE
    job, fresh = _run(tmp_path, store, log)
    assert fresh.outputs.out == 2 and log.read_text() == "ran\nran\n"
    assert fresh.committed.won and fresh.stored and not fresh.committed.served
    assert store.read_own(job).outputs.out == 2
    assert len(quarantined(store.path)) == 1  # the replaced entry, as after a rerun
    hook.default = Verdict.SERVE
    _, served = _run(tmp_path, store, log)
    assert served.outputs.out == 2 and log.read_text() == "ran\nran\n"
    assert hook.calls("served") == [("served", None)]


@pytest.mark.parametrize("dedupe", [True, False])
@pytest.mark.parametrize("worker", ["debug", "cf"])
def test_replace_through_the_submitter(tmp_path, worker, dedupe):
    """Without de-duplication the lease excludes nobody and the run keeps the mark of the
    submitter's lookup, made before it gave the job its attempt."""
    log = tmp_path / "log"
    hook = Scripted()
    store = make(tmp_path, reuse=hook, dedupe=dedupe)
    _run(tmp_path, store, log)
    hook.default = Verdict.REPLACE
    with Submitter(worker=worker, store=store, cache_root=tmp_path / "pc") as sub:
        fresh = sub(_Tick(log=str(log)))
    assert fresh.outputs.out == 2 and fresh.stored
    hook.default = Verdict.SERVE
    _, served = _run(tmp_path, store, log)
    assert served.outputs.out == 2 and log.read_text() == "ran\nran\n"


def _recheck(job):
    """Run a copy of ``job`` as the pool's cold re-check does: decoded after the job ran, a
    fresh attempt, never served."""
    copy = cloudpickle.loads(cloudpickle.dumps(job))
    copy.attempt = f"recheck-{uuid.uuid4().hex}"
    copy._work_dir_memo = None
    copy.looked_up = False
    copy._reusable = types.MethodType(_never_reusable, copy)
    return copy.run()


@pytest.mark.parametrize("how", ["replace", "rerun"])
def test_the_mark_lasts_one_attempt(tmp_path, how):
    log = tmp_path / "log"
    hook = Scripted()
    store = make(tmp_path, reuse=hook)
    with Submitter(worker="debug", store=store, cache_root=tmp_path / "pc") as sub:
        job_in(sub, _Const(log=str(log))).run()
        if how == "replace":
            hook.default = Verdict.REPLACE
        job = job_in(sub, _Const(log=str(log)))
        fresh = job.run(rerun=how == "rerun")
        assert fresh.stored and len(quarantined(store.path)) == 1
        hook.default = Verdict.SERVE
        again = _recheck(job)
    assert again.outputs.out == 7 and log.read_text() == "ran\n" * 3
    assert len(quarantined(store.path)) == 1  # the committed entry was not evicted


@pytest.mark.parametrize("how", ["replace", "rerun"])
def test_a_recheck_of_the_coordinators_job_never_evicts(tmp_path, how):
    """The pool re-checks the job object its coordinator holds, which was marked before
    dispatch and never commits: a worker's decoded copy does."""
    log = tmp_path / "log"
    hook = Scripted()
    store = make(tmp_path, reuse=hook)
    with Submitter(worker="debug", store=store, cache_root=tmp_path / "pc") as sub:
        job_in(sub, _Const(log=str(log))).run()
        held = job_in(sub, _Const(log=str(log)))
        if how == "replace":
            hook.default = Verdict.REPLACE
            held.accept_found(store.find(held), complete=True)
        else:
            store.begin_rerun(held)
        assert held.replace
        worker = cloudpickle.loads(cloudpickle.dumps(held))
        worker.attempt = uuid.uuid4().hex
        fresh = worker.run(rerun=how == "rerun")
        assert fresh.stored and len(quarantined(store.path)) == 1
        hook.default = Verdict.SERVE
        again = _recheck(held)
    assert again.outputs.out == 7 and log.read_text() == "ran\n" * 3
    assert len(quarantined(store.path)) == 1  # the committed entry was not evicted


def test_replace_commits_over_a_nested_workflow_job(tmp_path):
    log = tmp_path / "log"
    hook = Scripted()
    store = make(tmp_path, reuse=hook)

    def run():
        with Submitter(worker="debug", store=store, cache_root=tmp_path / "pc") as sub:
            return sub(_Outer(log=str(log)))

    assert run().outputs.out == 1
    hook.default = Verdict.REPLACE
    fresh = run()
    assert fresh.outputs.out == 2 and fresh.stored
    assert len(quarantined(store.path)) == 3  # the outer, inner and tick entries
    hook.default = Verdict.SERVE
    assert run().outputs.out == 2 and log.read_text() == "ran\n" * 2


def test_replace_over_a_corrupt_own_entry_commits_into_the_empty_address(tmp_path):
    log = tmp_path / "log"
    hook = Scripted()
    store = make(tmp_path, reuse=hook)
    first, _ = _run(tmp_path, store, log)
    victim = store.entry_path(first.checksum, first.context)
    victim.chmod(0o755)
    (victim / "entry.json").chmod(0o644)
    (victim / "entry.json").write_text("{")
    hook.default = Verdict.REPLACE
    with Submitter(worker="debug", store=store, cache_root=tmp_path / "pc") as sub:
        job = job_in(sub, _Tick(log=str(log)))
        found = store.find(job)
        assert isinstance(found, Replace) and found.replaces is None
        assert len(quarantined(store.path)) == 1  # the corrupt entry, set aside
        fresh = job.run()
    assert fresh.outputs.out == 2 and fresh.stored
    assert store.read_own(job).outputs.out == 2


def test_an_entry_changed_before_the_replace_read_is_ranked_again(tmp_path):
    hook = Scripted({None: Verdict.REPLACE})
    store = make(tmp_path, identity=PydraIdentityV1(recorded_only={"host"}), reuse=hook)
    job = jobfor(tmp_path, store)
    first = put(store, job, None, out=5, host="one")

    def swap(_ranked):
        store.evict(first.entry, first.own_digest)
        hook.second = put(store, job, None, out=6, host="two")

    hook.on_rank = swap
    found = store.find(job)
    assert isinstance(found, Replace)
    assert len(hook.calls("rank")) == 2
    assert found.replaces == hook.second.own_digest != first.own_digest


def test_an_unreadable_store_clears_the_mark(tmp_path):
    hook = Scripted({None: Verdict.REPLACE})
    store, job = _store_and_job(tmp_path, reuse=hook)
    put(store, job, None, out=5)
    job.accept_found(store.find(job))
    assert job.replace
    assert job.accept_found(None) is None
    assert job.replace is False and job.replaces is None


def test_refuse_recomputes_every_run_and_commits_nothing(tmp_path):
    log = tmp_path / "log"
    hook = Scripted()
    store = make(tmp_path, reuse=hook)
    _run(tmp_path, store, log)
    hook.default = Verdict.REFUSE
    for n in (2, 3):
        job, fresh = _run(tmp_path, store, log)
        assert fresh.outputs.out == n and fresh.stored is False
    assert store.read_own(job).outputs.out == 1
    assert quarantined(store.path) == []


def test_find_answers_replace_with_the_digest_it_read(tmp_path):
    hook = Scripted({None: Verdict.REPLACE})
    store, job = _store_and_job(tmp_path, reuse=hook)
    committed = put(store, job, None, out=5)
    found = store.find(job)
    assert isinstance(found, Replace)
    assert found.replaces == committed.committed_digest
    assert found.result is None and found.candidate is None
    assert job.accept_found(found) is None
    assert job.replace and job.replaces == committed.committed_digest
    assert job.verify is None and hook.calls("served") == []
    hook.verdicts = {}
    assert job.accept_found(store.find(job)).outputs.out == 5
    assert job.replace is False and job.replaces is None


def test_replace_of_another_address_ends_the_lookup_as_refuse(tmp_path):
    hook = Scripted()
    store, job = _store_and_job(tmp_path, reuse=hook)
    for licence in ("a", "b"):
        put(store, job, licence)
    first = licences(store, job)[0]
    hook.verdicts = {first: Verdict.REPLACE}
    hook.log.clear()
    found = store.find(job)
    assert isinstance(found, Miss)
    assert hook.calls("verdict") == [("verdict", first)]
    job.accept_found(found)
    assert job.replace is False


def test_replace_evicts_only_the_entry_it_refused(tmp_path, monkeypatch):
    log = tmp_path / "log"
    hook = Scripted()
    store = make(tmp_path, reuse=hook)
    _run(tmp_path, store, log)
    hook.default = Verdict.REPLACE
    real = store._evict_for_rerun

    def another_digest_first(root, ref, expected):
        store._evict(root, ref, expected)  # the refused entry goes ...
        store.publish(  # ... and another writer commits a different one in its place
            job.checksum, None, dict(job.context), {"out": 99}, job.task, None
        )
        real(root, ref, expected)

    with Submitter(worker="debug", store=store, cache_root=tmp_path / "pc") as sub:
        job = job_in(sub, _Tick(log=str(log)))
        monkeypatch.setattr(store, "_evict_for_rerun", another_digest_first)
        fresh = job.run()
    assert fresh.outputs.out == 2 and fresh.stored is False
    assert fresh.committed.served is False and fresh.committed.kept is not None
    assert store.read_own(job).outputs.out == 99  # the concurrent commit stands
    assert len(quarantined(store.path)) == 1  # only the entry the job refused


def test_two_replacers_of_one_entry_commit_once(tmp_path, monkeypatch):
    log = tmp_path / "log"
    hook = Scripted()
    store = make(
        tmp_path, reuse=hook, dedupe=False
    )  # writers that do not exclude each other
    _run(tmp_path, store, log)
    hook.default = Verdict.REPLACE
    real = store._evict_for_rerun

    def the_second_runs_first(root, ref, expected):
        monkeypatch.setattr(store, "_evict_for_rerun", real)
        won.append(second.run())  # looked up the same entry, commits in between
        real(root, ref, expected)

    won = []
    with Submitter(worker="debug", store=store, cache_root=tmp_path / "pc") as sub:
        first, second = (job_in(sub, _Tick(log=str(log))) for _ in range(2))
        monkeypatch.setattr(store, "_evict_for_rerun", the_second_runs_first)
        lost = first.run()
    assert won[0].outputs.out == 3 and won[0].stored
    assert lost.outputs.out == 2 and lost.stored is False
    assert lost.committed.kept is not None
    assert store.read_own(first).outputs.out == 3
    assert len(quarantined(store.path)) == 1


# -- the own address, records of replaced entries -------------------------------------------------


def test_read_succeeded_serves_only_the_own_address(tmp_path):
    hook = Scripted()
    store, job = _store_and_job(tmp_path, reuse=hook)
    put(store, job, "other", out=7)
    put(store, job, None, out=5)
    read = lambda: store.read_succeeded(
        job.checksum, job.context, job.task
    )  # noqa: E731
    hook.verdicts = {
        None: Verdict.SKIP
    }  # the hook skips the own entry, takes the other
    hook.log.clear()
    assert read() is None
    assert hook.calls("served") == []  # nothing was recorded as served
    hook.verdicts = {}
    assert read().outputs.out == 5
    # the own entry is corrupt and the default policy would take the other context
    victim = store.entry_path(job.checksum, job.context)
    victim.chmod(0o755)
    (victim / "entry.json").chmod(0o644)
    (victim / "entry.json").write_text("{")
    hook.log.clear()
    assert read() is None
    assert hook.calls("served") == []


def test_read_succeeded_hook_exception_is_none(tmp_path):
    class Raising(Scripted):
        def verdict(self, candidate, current, task):
            raise RuntimeError("the hook is broken")

    store, job = _store_and_job(tmp_path, reuse=Raising())
    put(store, job, None, out=5)
    assert store.read_succeeded(job.checksum, job.context, job.task) is None


def test_a_record_of_a_replaced_entry_is_a_failure(tmp_path, monkeypatch):
    log = tmp_path / "log"
    monkeypatch.setattr(LeaseSettings, "visibility_timeout", property(lambda s: 0.05))
    store = make(tmp_path)
    first_job, first = _run(tmp_path, store, log)
    reader = cloudpickle.loads(cloudpickle.dumps(first_job))
    assert reader.result(settled=True).outputs.out == 1
    _, fresh = _run(tmp_path, store, log, rerun=True)
    assert fresh.outputs.out == 2
    got = reader.result(
        settled=True
    )  # a fresh Job: it reads the record of the first run
    assert got.errored and got.outputs is None
    assert "replaced" in got.failure


def test_rerun_evicts_only_the_entry_it_read(tmp_path, monkeypatch):
    log = tmp_path / "log"
    store = make(tmp_path)
    _run(tmp_path, store, log)
    real = store._evict_for_rerun

    def another_digest_first(root, ref, expected):
        store._evict(root, ref, expected)  # the entry the job read goes ...
        store.publish(  # ... and a different one is committed in its place
            job.checksum, None, dict(job.context), {"out": 99}, job.task, None
        )
        real(root, ref, expected)

    with Submitter(worker="debug", store=store, cache_root=tmp_path / "pc") as sub:
        job = job_in(sub, _Tick(log=str(log)))
        monkeypatch.setattr(store, "_evict_for_rerun", another_digest_first)
        fresh = job.run(rerun=True)
    assert store.read_own(job).outputs.out == 99  # it was not evicted
    assert fresh.stored is False and fresh.committed.kept is not None
    assert len(quarantined(store.path)) == 1  # only the one the job read


def test_an_unsettled_read_of_a_replaced_entry_never_sleeps(tmp_path, monkeypatch):
    log = tmp_path / "log"
    store = make(tmp_path)
    first_job, _ = _run(tmp_path, store, log)
    reader = cloudpickle.loads(cloudpickle.dumps(first_job))
    _run(tmp_path, store, log, rerun=True)
    sleeps = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    got = reader.result()  # unsettled: called from an event loop, which polls itself
    assert got.errored and "replaced" in got.failure
    assert sleeps == []
    clock = [0.0]
    sleeps.clear()

    class FakeTime:
        """The store's clock: it advances only when the store sleeps."""

        def __getattr__(self, name):
            return getattr(time, name)

        @staticmethod
        def monotonic():
            return clock[0]

        @staticmethod
        def sleep(s):
            sleeps.append(s)
            clock[0] += s

    monkeypatch.setattr("pydra.utils.retry.time", FakeTime())
    got = cloudpickle.loads(cloudpickle.dumps(first_job)).result(settled=True)
    assert sleeps  # a settled read retries before it fails
    assert got.errored and "replaced" in got.failure


def test_the_digest_a_rerun_or_replace_evicts_is_read_from_the_context(
    tmp_path, monkeypatch
):
    """`begin_rerun` and a ``REPLACE`` read the occupant's output digest with ``outputs=()``:
    no output is read."""
    hook = Scripted({None: Verdict.REPLACE})
    store, job = _store_and_job(tmp_path, reuse=hook)
    committed = put(store, job, None, out=5)
    seen = []
    real = store._read_entry

    def spy(*args, **kw):
        seen.append(kw.get("outputs"))
        return real(*args, **kw)

    monkeypatch.setattr(store, "_read_entry", spy)
    assert store.find(job).replaces == committed.committed_digest
    store.begin_rerun(job)
    assert job.replaces == committed.committed_digest
    assert seen == [frozenset(), frozenset()]
