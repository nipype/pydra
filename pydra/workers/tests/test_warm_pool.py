"""The warm pool executor and the local substrate (RFC 0005 sections 4.1, 4.2, 4.5, 5.5, 7, W6).

The tests drive a `GraphRunner` with the asynchronous driver and a `WarmPool`, as an external driver
does (RFC 0005 section 7.2). Workers are real processes: started by a `LocalSubstrate`, or by hand.
Tasks live in a module written to a temporary directory and put on ``sys.path`` and ``PYTHONPATH``, so
a worker in another process imports them as this one does.
"""

import asyncio
import errno
import json
import logging
import os
import signal
import stat
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import attrs
import pytest

from pydra.engine.drivers import drive
from pydra.engine.job import Job
from pydra.engine.lease import LeaseSettings
from pydra.engine.runner import Failed, GraphRunner, NotRun
from pydra.engine.submitter import RunIncomplete, Submitter, run_incomplete
from pydra.workers.pool.faults import FaultBudgets

POSIX = sys.platform != "win32"
LEASE = LeaseSettings(
    stale_after=4.0, renew_fraction=0.4, attribute_delay=0.0, timeout=10.0
)
BOUND = 120.0  # seconds any wait on another process may take before the test fails

TASKS = """
import json
import os
import sys
import time
from pathlib import Path
from uuid import uuid4
from pydra.compose import python, workflow
from pydra.engine.procgroup import ProcessProvider
from pydra.engine.resident import Provided
from pydra.utils.resources import ComputeResources


@python.define
def Echo(x: int) -> int:
    return x


class EchoJson:
    # a JSON codec of Echo jobs: the task's input and job_fields, no pickle
    name = "echo-json@1"

    def encode(self, job):
        from pydra.workers.pool.codec import job_fields

        data = {"x": job.task.x, "fields": job_fields(job)}
        return json.dumps(data).encode(), "application/json"

    def decode(self, data, store):
        from pydra.workers.pool.codec import worker_job

        data = json.loads(data)
        return worker_job(Echo(x=data["x"]), data["fields"], store)


@python.define
def Mark(x: int, where: str) -> int:
    # one file per execution, so a test counts how often each job ran
    Path(where, f"{x}-{uuid4().hex}").touch()
    return x


@python.define
def Gate(where: str) -> str:
    # the first execution waits for "go"; any later one returns at once
    d = Path(where)
    if not (d / "first").exists():
        (d / "first").touch()
        while not (d / "go").exists():
            time.sleep(0.05)
        return "first"
    return "later"


@python.define
def Crash(where: str) -> str:
    # the first execution ends its worker's process
    import signal

    d = Path(where)
    if not (d / "first").exists():
        (d / "first").touch()
        os.kill(os.getpid(), signal.SIGKILL)
    return "later"


class Stubborn(ProcessProvider):
    # its server ignores SIGTERM and writes its pid
    name = "stubborn"

    def argv(self, spec, device):
        code = (
            "import os, signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "f = open(sys.argv[1] + '.part', 'w'); f.write(str(os.getpid())); f.close(); "
            "os.rename(sys.argv[1] + '.part', sys.argv[1]); time.sleep(600)"
        )
        return [sys.executable, "-c", code, os.path.join(spec, "server")]


@python.define
def CrashWithServer(server: Provided[str, "stubborn"], where: str) -> str:
    import signal

    d = Path(where)
    if not (d / "first").exists():
        while not (d / "server").exists():
            time.sleep(0.01)
        (d / "first").touch()
        os.kill(os.getpid(), signal.SIGKILL)
    return "later"


@workflow.define
def OneCrash(where: str) -> str:
    return workflow.add(Crash(where=where), name="C").out


@python.define
def Fail(x: int) -> int:
    raise RuntimeError("this task always fails")


@workflow.define
def Fails(xs: list) -> list:
    return workflow.add(Fail().split(x=xs), name="F").out


@workflow.define(outputs=["a", "b"])
def TwoNodes(xs: list):
    a = workflow.add(Echo().split(x=xs), name="A")
    b = workflow.add(Mark(where="unused").split(x=xs), name="B")
    return a.out, b.out


@workflow.define
def Many(xs: list) -> list:
    return workflow.add(Echo().split(x=xs), name="E").out


@python.define
def Forget(where: str) -> str:
    # removes a directory from inside a pool job, once the outer job has started
    import shutil

    shutil.rmtree(where, ignore_errors=True)
    return where


@python.define
def EchoAfter(x: int, after: str) -> int:
    return x


@workflow.define
def ForgetThenMany(where: str, xs: list) -> list:
    gone = workflow.add(Forget(where=where), name="F")
    return workflow.add(EchoAfter(after=gone.out).split(x=xs), name="E").out


@workflow.define
def Marks(xs: list, where: str) -> list:
    return workflow.add(Mark(where=where).split(x=xs), name="M").out


@workflow.define
def OneGate(where: str) -> str:
    return workflow.add(Gate(where=where), name="G").out


@python.define
def IsPos(x: int) -> bool:
    return x > 0


@python.define
def Twice(x: int) -> int:
    return 2 * x


@workflow.define
def GatedTwins(xs: list) -> list:
    a = workflow.add(Echo().split(x=xs), name="A")
    c = workflow.add(IsPos(x=a.out), name="C")
    return workflow.add(Twice(x=a.out), name="D", when=c.out).out


@workflow.define
def GpuMany(xs: list) -> list:
    gpu = ComputeResources(gpus=1, gpu_type="h100")
    return workflow.add(Echo().split(x=xs), name="E", resources=gpu).out


@workflow.define
def BigGpuMark(x: int, where: str) -> int:
    need = ComputeResources(gpus=1, gpu_mem="100G")
    return workflow.add(Mark(x=x, where=where), name="M", resources=need).out


@python.define
def DeviceHold(x: int, where: str, devices: int) -> str:
    # announce this worker's device, then hold until ``devices`` workers have announced theirs, so
    # no worker can drain the queue before the others start; the bound only stops a hang
    d = Path(where)
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "none")
    (d / f"device-{device}").touch()
    deadline = time.monotonic() + 120
    while len(list(d.glob("device-*"))) < devices:
        if time.monotonic() > deadline:
            raise RuntimeError("the other workers never ran a job")
        time.sleep(0.05)
    return device


@workflow.define
def GpuHolds(xs: list, where: str, devices: int) -> list:
    gpu = ComputeResources(gpus=1)
    node = DeviceHold(where=where, devices=devices).split(x=xs)
    return workflow.add(node, name="H", resources=gpu).out
"""

FAKE_NVIDIA_SMI = """#!{python}
import os, sys
args = " ".join(sys.argv[1:])
gpus = {gpus!r}
if "--query-gpu=index,uuid,name" in args:
    for i, gpu in enumerate(gpus):
        name, mib = gpu if isinstance(gpu, (list, tuple)) else (gpu, 81559)
        print(f"{{i}}, GPU-fake-{{i}}, {{name}}, {{mib}}, 9.0")
elif "--query-gpu=index,name" in args:
    for i, gpu in enumerate(gpus):
        name, mib = gpu if isinstance(gpu, (list, tuple)) else (gpu, 81559)
        print(f"{{i}}, {{name}}, {{mib}}, 9.0")
elif "--query-gpu=index" in args:
    for i, _ in enumerate(gpus):
        print(i)
"""


@pytest.fixture(scope="session")
def tasks(tmp_path_factory):
    """The task module, importable here and in workers started from here."""
    where = tmp_path_factory.mktemp("warm_pool_tasks")
    (where / "_pydra_warm_pool_tasks.py").write_text(TASKS)
    sys.path.insert(0, str(where))
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(where), *filter(None, [os.environ.get("PYTHONPATH")])]
    )
    import _pydra_warm_pool_tasks

    return _pydra_warm_pool_tasks


@pytest.fixture
def processes():
    """Processes a test starts by hand, each in its own session; killed with their group at the end."""
    started: list[subprocess.Popen] = []
    yield started
    for proc in started:
        _kill_group(proc)


@pytest.fixture
def pools():
    """Every `WarmPool` a test makes is closed, and every worker its substrate started is killed."""
    made = []
    yield made
    for pool in made:
        try:
            pool.close()
        finally:
            for handle in getattr(pool.substrate, "handles", []):
                if handle.process is not None:
                    _kill_group(handle.process)


def _kill_group(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        try:
            if POSIX:
                os.killpg(proc.pid, signal.SIGCONT)
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except (ProcessLookupError, PermissionError):
            pass
    try:
        proc.wait(BOUND)
    except subprocess.TimeoutExpired:
        pass


def _settings(**kwargs):
    from pydra.workers.pool.settings import PoolSettings

    fields = dict(lease=LEASE, poll_s=0.05, idle_polls=40, timeout_grace=60.0)
    fields.update(kwargs)
    return PoolSettings(**fields)


def _class(name="cpu", **kwargs):
    from pydra.workers.pool.classes import WorkerClass

    fields = dict(name=name, device="cpu", quantum_jobs=8, quantum_s=600.0)
    fields.update(kwargs)
    return WorkerClass(**fields)


def _warm(tmp_path, pools, sub, classes=None, substrate=None, **kwargs):
    from pydra.workers.pool.pool import WarmPool
    from pydra.workers.pool.substrate import LocalSubstrate

    kwargs.setdefault("settings", _settings())
    pool = WarmPool(
        tmp_path / "pool",
        classes or [_class()],
        substrate if substrate is not None else LocalSubstrate(),
        store=sub.store,
        **kwargs,
    )
    pools.append(pool)
    return pool


def _submitter(tmp_path):
    return Submitter(cache_root=tmp_path / "store", worker="debug")


def _drive(sub, task, executor, check=True, rerun=False, **kwargs):
    """Run ``task``'s nodes on ``executor`` through the asynchronous driver, as an external driver
    that owns the executor does: it closes the executor after the run (``drive`` never does). Raise as
    `Submitter` does when jobs did not run."""
    runner = GraphRunner(
        task, sub.store, on_error="raise_at_end", submitter=sub, rerun=rerun
    )
    limits = []
    ready = runner.ready

    def recording(limit=None):
        limits.append(limit)
        return ready(limit)

    runner.ready = recording
    reported = []
    bind = executor.bind

    def recording_bind(report):
        def recorded(job, outcome):
            reported.append((job, outcome))
            report(job, outcome)

        bind(recorded)

    executor.bind = recording_bind
    try:
        asyncio.run(
            drive(
                runner,
                {"pool": executor},
                lambda job: "pool",
                on_error="raise_at_end",
                **kwargs,
            )
        )
    finally:
        executor.close()
    runner.limits, runner.reported = limits, reported
    if not check:
        return runner
    if runner.errors:
        raise AssertionError("\n".join(runner.errors))
    if runner.not_run:
        raise run_incomplete(runner.job or task, runner.not_run)
    return runner


def _wait(predicate, what: str, bound: float = BOUND) -> None:
    import time

    deadline = time.monotonic() + bound
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.05)


def _tickets(root: Path, queue: str = "cpu") -> list[dict]:
    from pydra.workers.pool.storage import queue_label

    d = root / "queues" / queue_label(queue) / "tickets"
    return (
        [json.loads(p.read_bytes()) for p in sorted(d.glob("*.json"))]
        if d.exists()
        else []
    )


def _all_tickets(root: Path) -> list[dict]:
    d = root / "queues"
    return [json.loads(p.read_bytes()) for p in sorted(d.glob("*/tickets/*.json"))]


def _key(sub, job):
    return job.checksum, sub.store.identity.fingerprint(job.context)


def _raw(root: Path):
    """The pool at ``root``, opened afresh: `_drive` closes its executor, and with it the pool's."""
    return _raw_as(root, LEASE)


def _raw_as(root: Path, lease: LeaseSettings):
    from pydra.workers.pool.storage import PoolRoot

    return PoolRoot.open(root, lease, create=False, probe=False)


def _generations(root: Path, sub, job) -> list[dict]:
    with _raw(root) as raw:
        return [r for _, r in raw.generations(*_key(sub, job))]


def _hand_worker(root: Path, cls, processes, tmp_path, settings=None, substrate=False):
    """``python -m pydra.workers.pool.worker`` on the pool, started by hand, in its own session."""
    from pydra.workers.pool.storage import PoolRoot
    from pydra.workers.pool.worker import class_record

    with PoolRoot.open(root, LEASE, probe=False) as pool:
        pool.put_class(cls.name, class_record(cls))
    path = tmp_path / f"hand-settings-{len(processes)}.json"
    path.write_text(json.dumps((settings or _settings()).to_json()))
    argv = [
        sys.executable,
        "-m",
        "pydra.workers.pool.worker",
        "--root",
        str(root),
        "--class",
        cls.name,
        "--settings",
        str(path),
    ]
    if substrate:
        argv.append("--substrate")
    proc = subprocess.Popen(argv, start_new_session=POSIX)
    processes.append(proc)
    return proc


def _ready_marks(root: Path) -> list[dict]:
    return [
        json.loads(p.read_bytes()) for p in sorted(root.glob("workers/*/ready.json"))
    ]


@pytest.fixture
def fake_nvidia_smi(tmp_path, monkeypatch):
    """Put an ``nvidia-smi`` on PATH that lists the GPUs a test names."""

    def install(*names):
        where = tmp_path / "fakebin"
        where.mkdir(exist_ok=True)
        exe = where / "nvidia-smi"
        exe.write_text(FAKE_NVIDIA_SMI.format(python=sys.executable, gpus=list(names)))
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
        monkeypatch.setenv("PATH", f"{where}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        return exe

    return install


class Recording:
    """A substrate that starts nothing and records what it is asked to stop."""

    def __init__(self, live=()):
        self.handles = []
        self._live = list(live)
        self.stopped = []

    def attach(self, attachment):
        pass

    def check_root(self, root):
        pass

    def start(self, cls, n):
        return []

    def live(self):
        return list(self._live)

    def stop(self, workers):
        self.stopped.extend(workers)

    def can_start(self, cls):
        return True


# -- tickets and placement -----------------------------------------------------------------------


def test_local_substrate_sets_class_env_over_inherited(tmp_path, monkeypatch):
    """A local worker's environment is this process's with the class's ``env`` over it, and
    ``CUDA_VISIBLE_DEVICES`` from its devices; it is given no allocation share."""
    from pydra.workers.pool import substrate as substrate_module
    from pydra.workers.pool.substrate import Attachment, LocalSubstrate

    started = []

    class Spy:
        pid = 1

        def __init__(self, argv, env, **kwargs):
            assert "--share" not in argv
            started.append(env)

        def poll(self):
            return None

    monkeypatch.setattr(substrate_module.subprocess, "Popen", Spy)
    monkeypatch.setenv("KEPT", "inherited")
    monkeypatch.setenv("SHADOWED", "inherited")
    root = tmp_path / "pool"
    (root / "private").mkdir(parents=True)
    sub = LocalSubstrate(devices=[3])
    sub.attach(Attachment(root, root / "s.json", pool_settings=_settings()))
    env = {"SHADOWED": "class", "ADDED": "class"}
    sub.start(_class(env=env), 1)
    sub.start(_class("gpu", device="cuda", env=env), 1)
    for got in started:
        assert got["KEPT"] == "inherited"
        assert got["SHADOWED"] == got["ADDED"] == "class"
    assert started[1]["CUDA_VISIBLE_DEVICES"] == "3"


def test_round_of_100_becomes_tickets_of_quantum(tmp_path, tasks, pools):
    """A 100-element round of one node becomes two tickets of 50 jobs on one queue, cut in node order,
    each a JSON document naming every job's payload (never a pickle)."""
    from pydra.workers.pool.substrate import ExternalSubstrate

    sub = _submitter(tmp_path)
    pool = _warm(
        tmp_path, pools, sub, [_class(quantum_jobs=50)], substrate=ExternalSubstrate()
    )
    runner = GraphRunner(
        tasks.Many(xs=list(range(100))),
        sub.store,
        on_error="raise_at_end",
        submitter=sub,
    )
    jobs = runner.ready().dispatch
    assert len(jobs) == 100
    pool.bind(lambda job, outcome: None)
    pool.submit(jobs)
    _wait(
        lambda: sum(len(t["jobs"]) for t in _tickets(pool.root)) == 100,
        "the round's tickets",
    )
    tickets = _tickets(pool.root)
    assert len(tickets) == 2 and [len(t["jobs"]) for t in tickets] == [50, 50]
    assert {t["queue"] for t in tickets} == {"cpu"} and {
        t["node"] for t in tickets
    } == {"E"}
    order = {j.checksum: j.state_index for j in jobs}
    for t in tickets:
        indices = [order[j["checksum"]] for j in t["jobs"]]
        assert indices == sorted(indices)
        assert all(set(j["payload"]) == {"codec", "path", "sha256"} for j in t["jobs"])
    assert _all_tickets(pool.root) == tickets  # nothing on any other queue


def test_resubmission_follows_live_tickets(tmp_path, tasks, pools, processes):
    """A resubmitted run finds its predecessor's live tickets and follows them: it puts no ticket
    again, and every job runs once."""
    from pydra.workers.pool.substrate import ExternalSubstrate

    marks = tmp_path / "marks"
    marks.mkdir()
    sub = _submitter(tmp_path)
    first = _warm(tmp_path, pools, sub, substrate=ExternalSubstrate())
    runner = GraphRunner(
        tasks.Marks(xs=list(range(6)), where=str(marks)),
        sub.store,
        on_error="raise_at_end",
        submitter=sub,
    )
    first.bind(lambda job, outcome: None)
    first.submit(runner.ready().dispatch)
    _wait(lambda: sum(len(t["jobs"]) for t in _tickets(first.root)) == 6, "tickets")
    put = _tickets(first.root)
    first.close()  # the first coordinator is gone; no worker has run anything

    _hand_worker(first.root, _class(), processes, tmp_path)
    second = _warm(tmp_path, pools, sub, substrate=ExternalSubstrate())
    resumed = _drive(sub, tasks.Marks(xs=list(range(6)), where=str(marks)), second)
    assert resumed.done and not resumed.failed
    assert _tickets(second.root) == put  # followed: no ticket was put again
    ran = sorted(p.name.split("-")[0] for p in marks.iterdir())
    assert ran == [str(i) for i in range(6)]  # each job ran once
    for ticket in put:
        for entry in ticket["jobs"]:
            with _raw(second.root) as raw:
                gens = raw.generations(entry["checksum"], entry["fingerprint"])
            assert [g["cause"] for _, g in gens] == ["put"]


def test_live_ticket_of_unstarted_class_withdrawn_and_replaced(tmp_path, tasks, pools):
    """An unclaimed ticket of a class the resumed coordinator does not start is taken by `try_take`,
    its jobs moved to a ticket of a class it starts under fresh attempts (``withdrawn``, reason
    ``replaced``), and run there once."""
    from pydra.workers.pool.substrate import ExternalSubstrate, LocalSubstrate

    marks = tmp_path / "marks"
    marks.mkdir()
    sub = _submitter(tmp_path)
    first = _warm(
        tmp_path, pools, sub, [_class("cpu-a")], substrate=ExternalSubstrate()
    )
    runner = GraphRunner(
        tasks.Marks(xs=[1, 2, 3], where=str(marks)),
        sub.store,
        on_error="raise_at_end",
        submitter=sub,
    )
    jobs = runner.ready().dispatch
    first.bind(lambda job, outcome: None)
    first.submit(jobs)
    _wait(lambda: len(_tickets(first.root, "cpu-a")) == 1, "the cpu-a ticket")
    first.close()

    second = _warm(tmp_path, pools, sub, [_class("cpu-b")], substrate=LocalSubstrate())
    resumed = _drive(sub, tasks.Marks(xs=[1, 2, 3], where=str(marks)), second)
    assert resumed.done and not resumed.failed
    assert sorted(p.name.split("-")[0] for p in marks.iterdir()) == ["1", "2", "3"]
    (old,) = _tickets(second.root, "cpu-a")
    (new,) = _tickets(second.root, "cpu-b")
    for job in jobs:
        gens = _generations(second.root, sub, job)
        assert [g["cause"] for g in gens] == ["put", "replaced"]
        assert gens[1]["prior"] == gens[0]["attempt"] != gens[1]["attempt"]
    with _raw(second.root) as raw:
        outcomes = raw.outcomes("cpu-a", _digest(old))
    assert {o["outcome"] for o in outcomes.values()} == {"withdrawn"}
    assert {o["reason"] for o in outcomes.values()} == {"replaced"}
    assert {o["by"] for o in outcomes.values()} == {_digest(new)}


def _digest(ticket: dict) -> str:
    import hashlib

    from pydra.utils.digest import jcs

    return hashlib.sha256(jcs(ticket)).hexdigest()


# -- recovery ------------------------------------------------------------------------------------


def _children(pid: int) -> list[int]:
    out = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True)
    return [int(p) for p in out.stdout.split()]


@pytest.mark.skipif(not POSIX, reason="stops the beater with SIGSTOP")
def test_job_outlives_stale_after(tmp_path, tasks, pools, processes):
    """A job runs past ``stale_after`` while its worker's beater is stopped: the worker finds its
    beater dead and stops proving, so the claim goes stale; a second worker takes it over under a new
    attempt, in its own work directory, and publishes; the loser's ``publish`` is refused by its
    failed proof, so the store holds one entry and the run reports the taker's result.
    """
    import threading

    from pydra.workers.pool.storage import queue_label
    from pydra.workers.pool.substrate import LocalSubstrate

    gate = tmp_path / "gate"
    gate.mkdir()
    sub = _submitter(tmp_path)
    settings = _settings(idle_polls=400)
    pool = _warm(tmp_path, pools, sub, substrate=LocalSubstrate(), settings=settings)
    box = {}

    def run():
        try:
            box["runner"] = _drive(sub, tasks.OneGate(where=str(gate)), pool)
        except BaseException as exc:  # noqa: B036 - re-raised by the test
            box["error"] = exc

    driver = threading.Thread(target=run)
    driver.start()
    losses = pool.root / "queues" / queue_label("cpu") / "losses"
    try:
        _wait(lambda: (gate / "first").exists(), "the first execution to start")
        (loser,) = pool.substrate.live()
        beaters = _children(loser.process.pid)
        assert beaters, "the worker has a beater"
        for pid in beaters:
            os.kill(pid, signal.SIGSTOP)
        _hand_worker(pool.root, _class(), processes, tmp_path, settings=settings)
        _wait(lambda: any(losses.glob("*/*")), "the takeover of the stale claim")
    finally:
        (gate / "go").touch()
        driver.join(BOUND)
    assert not driver.is_alive(), "the run did not end"
    if "error" in box:
        raise box["error"]
    runner = box["runner"]
    assert runner.done and not runner.failed
    assert (
        loser.process.poll() is not None
    )  # recycled, or stopped by the coordinator's close

    (ticket,) = _tickets(pool.root)
    entry = ticket["jobs"][0]
    with _raw(pool.root) as raw:
        gens = [r for _, r in raw.generations(entry["checksum"], entry["fingerprint"])]
        outcomes = raw.outcomes("cpu", _digest(ticket))
    assert [g["cause"] for g in gens] == ["put", "takeover"]
    assert gens[1]["prior"] == gens[0]["attempt"]
    loser_dir = sub.store._work_path(
        entry["checksum"], entry["fingerprint"], gens[0]["attempt"]
    )
    taker_dir = sub.store._work_path(
        entry["checksum"], entry["fingerprint"], gens[1]["attempt"]
    )
    assert loser_dir != taker_dir
    # the loser ran in its own directory and its publish was refused
    assert loser_dir.exists() and not (loser_dir / "_committed.json").exists()
    assert "was lost" in loser.log.read_text()
    assert [(o["outcome"], o["attempt"]) for o in outcomes.values()] == [
        ("done", gens[1]["attempt"])
    ]
    ((_, result),) = runner.reported
    assert result.outputs.out == "later" and not result.errored  # the taker's
    slots = list(Path(sub.store.path).glob(f"results@1/*/{entry['checksum']}/*"))
    assert len(slots) == 1 and (slots[0] / "entry.json").exists()  # one entry
    assert json.loads((slots[0] / "entry.json").read_bytes())["outputs"] == {
        "out": "later"
    }


# -- the follower --------------------------------------------------------------------------------


def test_follower_cost_10k_jobs(tmp_path, tasks, pools, monkeypatch):
    """Following 10 000 jobs in 200 tickets on two queues lists three directories per queue per poll
    (the settled marks, and the hold marks and live claims while a ticket has not been seen claimed),
    plus the epoch fence; a ticket's outcomes (and its jobs' newest generations) are
    listed only when its settled count moved."""
    import hashlib

    from pydra.workers.pool import storage
    from pydra.workers.pool.substrate import ExternalSubstrate

    sub = _submitter(tmp_path)
    pool = _warm(
        tmp_path,
        pools,
        sub,
        [_class("cpu"), _class("cpu2")],
        substrate=ExternalSubstrate(),
        settings=_settings(max_queued_jobs=20000),
    )
    for q in ("cpu", "cpu2"):
        for t in range(100):
            digest = hashlib.sha256(f"{q}-{t}".encode()).hexdigest()
            for j in range(50):
                key = (f"{q}{t:03d}{j:02d}".ljust(64, "0"), "f" * 64)
                pool._follow_key(q, digest, key, None)
    # one real ticket of three jobs on cpu, whose settled count moves
    runner = GraphRunner(
        tasks.Many(xs=[7, 8, 9]), sub.store, on_error="raise_at_end", submitter=sub
    )
    jobs = runner.ready().dispatch
    reported = []
    pool.bind(lambda j, outcome: reported.append((j, outcome)))
    pool._queue_jobs(jobs, handle=None)
    pool._write()
    (ticket,) = _tickets(pool.root)
    digest = _digest(ticket)

    listed, entries = [], []
    names = storage._names

    def counting(d):
        listed.append(d)
        found = names(d)
        entries.append(len(found))
        return found

    monkeypatch.setattr(storage, "_names", counting)
    for _ in range(3):
        listed.clear()
        entries.clear()
        pool._poll()
        settled = [
            e for d, e in zip(listed, entries) if Path(d.path).name == "settled" and e
        ]
        # each queue's own directory, its settled/ and its claims/, and coordinator/ for the fence
        assert len(listed) == 6 + 1 and settled == []
    claim = pool.pool.take("cpu", digest)
    entry = [e for e in claim.ticket.jobs if e.checksum == jobs[0].checksum][0]
    claim.outcome(
        entry, claim.current(entry)[1]["attempt"], "failed", fault={"kind": "x"}
    )
    claim.release()
    listed.clear()
    pool._poll()
    # and, once, that ticket's outcome directory and the settled job's follow directory (not
    # its two open neighbours')
    assert len(listed) == 6 + 1 + 2
    assert [j for j, _ in reported] == [jobs[0]]
    listed.clear()
    pool._poll()
    assert len(listed) == 6 + 1
    for t in pool._tickets.values():
        t.claimed = True
    listed.clear()
    pool._poll(scale=False)
    assert len(listed) == 2 + 1  # every ticket was seen claimed


# -- substrates, scaling and failed starts -------------------------------------------------------


@pytest.mark.skipif(not POSIX, reason="the fake nvidia-smi is a shebang script")
def test_pool_never_starting_holds_jobs(tmp_path, tasks, pools, fake_nvidia_smi):
    """A class whose workers never start (an A100 granted to an H100 class) backs off and, after
    ``start_failures`` consecutive failed starts, is broken: its jobs are ``NotRun(held=True)``
    naming the class, the count and the latest cause, and the run ends `RunIncomplete`.
    """
    from pydra.workers.pool.substrate import LocalSubstrate

    fake_nvidia_smi("NVIDIA A100-SXM4-40GB")
    sub = _submitter(tmp_path)
    gpu = _class("gpu", device="cuda", gpus=1, gpu_type="h100", gpu_mem="80G")
    substrate = LocalSubstrate()
    pool = _warm(
        tmp_path,
        pools,
        sub,
        [gpu],
        substrate=substrate,
        faults=FaultBudgets(start_failures=2),
    )
    with pytest.raises(RunIncomplete) as info:
        _drive(sub, tasks.GpuMany(xs=[1, 2]), pool)
    not_run = info.value.not_run
    assert len(not_run) == 2
    for _, outcome in not_run:
        assert isinstance(outcome, NotRun) and outcome.held
        assert "'gpu'" in outcome.reason and "2 consecutive" in outcome.reason
        assert "exit code 4" in outcome.reason
    assert len(substrate.handles) == 2
    assert _ready_marks(pool.root) == []


@pytest.mark.skipif(not POSIX, reason="the fake nvidia-smi is a shebang script")
def test_one_worker_per_gpu_local(tmp_path, tasks, pools, fake_nvidia_smi):
    """On a host whose ``nvidia-smi`` lists two GPUs, a one-GPU class runs one worker per device,
    each given its device through ``CUDA_VISIBLE_DEVICES``; a third cannot start. Every job holds
    until both workers have run one, so the placement is asserted, not a race between the first
    worker draining the queue and the second marking ready."""
    from pydra.workers.pool.substrate import LocalSubstrate

    fake_nvidia_smi("NVIDIA H100 80GB HBM3", "NVIDIA H100 80GB HBM3")
    marks = tmp_path / "marks"
    marks.mkdir()
    sub = _submitter(tmp_path)
    gpu = _class("gpu", device="cuda", gpus=1, max_workers=4, quantum_jobs=1)
    substrate = LocalSubstrate()
    pool = _warm(
        tmp_path,
        pools,
        sub,
        [gpu],
        substrate=substrate,
        settings=_settings(unmeasured_workers=4),
    )
    holds = tasks.GpuHolds(xs=list(range(4)), where=str(marks), devices=2)
    runner = _drive(sub, holds, pool)
    assert runner.done and not runner.failed
    assert sorted(p.name for p in marks.iterdir()) == ["device-0", "device-1"]
    assert len(substrate.handles) == 2
    assert sorted(h.devices for h in substrate.handles) == [("0",), ("1",)]
    assert substrate.can_start(gpu) is not True or not substrate.live()
    # the run may end before the second worker writes its ready mark; it is still running
    _wait(lambda: len(_ready_marks(pool.root)) == 2, "both workers' ready marks")
    ready = _ready_marks(pool.root)
    assert all(len(r["hardware"]["gpus"]) == 1 for r in ready)


def test_drive_hands_the_pool_every_ready_job(tmp_path, tasks, pools):
    """``drive`` asks the runner for every ready job of a round routed to the pool: one round,
    one ticket"""
    sub = _submitter(tmp_path)
    pool = _warm(tmp_path, pools, sub)
    assert pool.batches is True and pool.checks_store is True and pool.inline is False
    runner = _drive(sub, tasks.Many(xs=list(range(4))), pool)
    assert runner.done and not runner.failed
    assert runner.limits and set(runner.limits) == {None}
    assert len(_tickets(pool.root)) == 1


def test_gated_and_shared_elements_never_reach_the_pool(tmp_path, tasks, pools):
    """Through ``drive`` and a ``WarmPool``: a gated-off element and a shared twin are settled by the
    runner and never handed to the pool, and the run is done only after both are reported (RFC 0002
    R7, R10b)"""
    from pydra.engine.absent import Absent

    sub = _submitter(tmp_path)
    pool = _warm(tmp_path, pools, sub)
    runner = _drive(sub, tasks.GatedTwins(xs=[5, 5, -1]), pool)
    assert runner.done and not runner.failed
    ran = sorted((j.name, j.state_index) for j, _ in runner.reported)
    assert ran == [("A", 0), ("A", 2), ("C", 0), ("C", 2), ("D", 0)]
    assert not any(j._propagated_absent is not None for j, _ in runner.reported)
    result = sub(tasks.GatedTwins(xs=[5, 5, -1]))
    assert result.outputs.out[:2] == [10, 10]
    assert isinstance(result.outputs.out[2], Absent)


# -- coordinators and lifecycle ------------------------------------------------------------------


def test_close_with_second_live_coordinator_stops_nothing(tmp_path, tasks, pools):
    """A coordinator fenced by a newer epoch writes its ``ended`` mark on ``close`` and stops no
    worker, since they serve the newer one; one that holds the newest epoch stops the workers its
    substrate lists."""
    from pydra.workers.pool.substrate import WorkerHandle

    sub = _submitter(tmp_path)
    live = [WorkerHandle(token="a" * 32, worker_class="cpu")]
    older = _warm(tmp_path, pools, sub, substrate=Recording(live))
    epoch = older.pool.take_epoch()  # a second coordinator raced for the free pool
    newer = older.pool.coordinator_lease(epoch)
    newer.__enter__()
    try:
        older.close()
        assert older.substrate.stopped == []
        assert (older.root / "coordinator" / str(older.epoch) / "ended").exists()
    finally:
        newer.__exit__(None, None, None)
    sole = _warm(tmp_path / "other", pools, sub, substrate=Recording(live))
    sole.close()
    assert sole.substrate.stopped == live


def test_hand_started_worker_survives_no_coordinator(tmp_path, tasks, pools, processes):
    """A worker started by hand serves the pool before any coordinator exists, through a run, and after
    that coordinator ends; it is not stopped by ``close`` and exits only on idle."""
    from pydra.workers.pool.storage import PoolRoot, Ticket, TicketJob
    from pydra.workers.pool.substrate import ExternalSubstrate

    marks = tmp_path / "marks"
    marks.mkdir()
    root = tmp_path / "pool"
    PoolRoot.open(root, LEASE, probe=False).close()
    settings = _settings(idle_polls=100000, orphan_after_s=0.1)
    worker = _hand_worker(root, _class(), processes, tmp_path, settings=settings)
    _wait(lambda: len(_ready_marks(root)) == 1, "the hand-started worker to be ready")

    sub = _submitter(tmp_path)
    pool = _warm(tmp_path, pools, sub, substrate=ExternalSubstrate(), settings=settings)
    runner = _drive(sub, tasks.Marks(xs=[1, 2], where=str(marks)), pool)
    assert runner.done and not runner.failed
    pool.close()
    assert worker.poll() is None

    # after the coordinator ended, the worker still serves the pool
    job_runner = GraphRunner(
        tasks.Marks(xs=[3], where=str(marks)),
        sub.store,
        on_error="raise_at_end",
        submitter=sub,
    )
    (job,) = job_runner.ready().dispatch
    from pydra.workers.pool.codec import PrivatePickle, write_payload

    with PoolRoot.open(root, LEASE, probe=False) as raw:
        fingerprint = sub.store.identity.fingerprint(job.context)
        entry = TicketJob(
            checksum=job.checksum,
            fingerprint=fingerprint,
            payload=write_payload(PrivatePickle(), job, root),
        )
        raw.put("cpu", Ticket(queue="cpu", node="M", jobs=[entry]))
    _wait(
        lambda: len(list(marks.glob("3-*"))) == 1,
        "the job put after the coordinator ended",
    )
    assert worker.poll() is None
    assert sorted(p.name.split("-")[0] for p in marks.iterdir()) == ["1", "2", "3"]


def test_plain_workflow_untouched(tmp_path):
    """``import pydra`` and a ``cf`` run import nothing of the pool and write nothing outside the cache
    root."""
    script = textwrap.dedent("""
        import json, os, sys, threading
        import pydra
        from pydra.compose import python, workflow
        from pydra.engine.submitter import Submitter

        @python.define
        def Add(x: int) -> int:
            return x + 1

        @workflow.define
        def Wf(xs: list) -> list:
            return workflow.add(Add().split(x=xs), name="A").out

        def _orphaned(parent=os.getppid()):
            # exit with the test, however it ends (a timeout kills pytest, not this script)
            while os.getppid() == parent:
                threading.Event().wait(1.0)
            os._exit(3)

        if __name__ == "__main__":
            threading.Thread(target=_orphaned, daemon=True).start()
            with Submitter(worker="cf", cache_root=sys.argv[1]) as sub:
                out = sub(Wf(xs=[1, 2, 3])).outputs.out
            pool = [m for m in sys.modules if m.startswith("pydra.workers.pool")]
            print(json.dumps({"out": out, "pool": pool}))
        """)
    work = tmp_path / "cwd"
    work.mkdir()
    (tmp_path / "run.py").write_text(script)
    before = sorted(p.name for p in work.iterdir())
    proc = subprocess.Popen(
        [sys.executable, str(tmp_path / "run.py"), str(tmp_path / "cache")],
        cwd=work,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=POSIX,
    )
    try:
        stdout, stderr = proc.communicate(timeout=BOUND)
    finally:
        _kill_group(proc)  # the cf worker's processes go with the script's group
    assert proc.returncode == 0, stderr
    if POSIX:
        left = subprocess.run(
            ["pgrep", "-g", str(proc.pid)], capture_output=True, text=True
        )
        assert left.stdout.strip() == "", "the cf run left processes behind"
    out = subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)
    record = json.loads(out.stdout.strip().splitlines()[-1])
    assert record == {"out": [2, 3, 4], "pool": []}
    assert sorted(p.name for p in work.iterdir()) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache", "cwd", "run.py"]
    cache = tmp_path / "cache"
    assert not list(cache.rglob("pool.json")) and not list(cache.rglob("payloads"))


def test_second_coordinator_waits_then_pool_busy(tmp_path, tasks, pools):
    """A second coordinator on a pool whose coordinator is live waits; with ``coordinator_wait`` it
    raises `PoolBusy` naming the live one; once that one closes, a waiting one takes the next epoch.
    """
    import threading

    from pydra.workers.pool.pool import PoolBusy
    from pydra.workers.pool.substrate import ExternalSubstrate

    sub = _submitter(tmp_path)
    first = _warm(tmp_path, pools, sub, substrate=ExternalSubstrate())
    with pytest.raises(PoolBusy, match="epoch 1"):
        _warm(
            tmp_path,
            pools,
            sub,
            substrate=ExternalSubstrate(),
            settings=_settings(coordinator_wait=0.2),
        )
    made = {}
    waiting = threading.Thread(
        target=lambda: made.update(
            pool=_warm(tmp_path, pools, sub, substrate=ExternalSubstrate())
        )
    )
    waiting.start()
    first.close()
    waiting.join(BOUND)
    assert not waiting.is_alive()
    assert made["pool"].epoch == 2


def test_fenced_coordinator_ends_run_incomplete(tmp_path, tasks, pools):
    """A coordinator that sees a newer epoch writes nothing more and reports its open jobs
    ``NotRun(held=True)`` naming `PoolFenced`: the run ends `RunIncomplete`, and nothing ran.
    """
    from pydra.workers.pool.substrate import ExternalSubstrate

    marks = tmp_path / "marks"
    marks.mkdir()
    sub = _submitter(tmp_path)
    pool = _warm(tmp_path, pools, sub, substrate=ExternalSubstrate())
    pool.pool.take_epoch()  # a coordinator that started on the free pool at the same time
    with pytest.raises(RunIncomplete) as info:
        _drive(sub, tasks.Marks(xs=[1, 2], where=str(marks)), pool)
    reasons = [o.reason for _, o in info.value.not_run]
    assert len(reasons) == 2 and all(r.startswith("PoolFenced") for r in reasons)
    assert all(o.held for _, o in info.value.not_run)
    assert list(marks.iterdir()) == [] and _all_tickets(pool.root) == []


def test_cancel_withdraws_only_unclaimed_tickets(tmp_path, tasks, pools):
    """``cancel`` withdraws (reason ``cancel``) the jobs of a ticket whose claim it can take and leaves
    a ticket under a live claim to its holder; every cancelled job is reported ``NotRun``.
    """
    from pydra.workers.pool.substrate import ExternalSubstrate

    sub = _submitter(tmp_path)
    pool = _warm(
        tmp_path, pools, sub, [_class(quantum_jobs=1)], substrate=ExternalSubstrate()
    )
    runner = GraphRunner(
        tasks.Many(xs=[1, 2]), sub.store, on_error="raise_at_end", submitter=sub
    )
    reported = []
    pool.bind(lambda job, outcome: reported.append((job, outcome)))
    handle = pool.submit(runner.ready().dispatch)
    _wait(lambda: len(_tickets(pool.root)) == 2, "two tickets")
    held, free = sorted(_tickets(pool.root), key=lambda t: t["jobs"][0]["checksum"])
    claim = pool.pool.take("cpu", _digest(held))
    try:
        pool.cancel(handle)
        assert handle.open == set()
        assert len(reported) == 2
        assert all(o == NotRun("cancelled", held=False) for _, o in reported)
        with _raw(pool.root) as raw:
            assert raw.outcomes("cpu", _digest(held)) == {}
            (withdrawn,) = raw.outcomes("cpu", _digest(free)).values()
        assert (withdrawn["outcome"], withdrawn["reason"]) == ("withdrawn", "cancel")
    finally:
        claim.release()


@pytest.mark.skipif(not POSIX, reason="the fake nvidia-smi is a shebang script")
def test_refused_ticket_replaced_one_class_up(tmp_path, tasks, pools, fake_nvidia_smi):
    """A worker of a class whose device memory was unknown at placement reads less than the job
    declares and refuses the ticket; the follower re-places the job on the next class of the ladder,
    under a fresh attempt, where it runs."""
    from pydra.workers.pool.substrate import LocalSubstrate

    fake_nvidia_smi(("NVIDIA H100", 40960), ("NVIDIA H100", 163840))
    marks = tmp_path / "marks"
    marks.mkdir()
    sub = _submitter(tmp_path)
    small = _class("small", device="cuda", gpus=1, mem="1G")
    large = _class("large", device="cuda", gpus=1, mem="2G")
    pool = _warm(
        tmp_path,
        pools,
        sub,
        [small, large],
        substrate=LocalSubstrate(),
        settings=_settings(idle_polls=400),
    )
    runner = _drive(sub, tasks.BigGpuMark(x=1, where=str(marks)), pool)
    assert runner.done and not runner.failed
    assert len(list(marks.iterdir())) == 1
    (refused,) = _tickets(pool.root, "small")
    (ran,) = _tickets(pool.root, "large")
    assert refused["ladder"] == ["large"]
    entry = refused["jobs"][0]
    with _raw(pool.root) as raw:
        gens = [g for _, g in raw.generations(entry["checksum"], entry["fingerprint"])]
        (withdrawn,) = raw.outcomes("small", _digest(refused)).values()
    assert (withdrawn["outcome"], withdrawn["reason"]) == ("withdrawn", "refused")
    assert [g["ticket"] for g in gens] == [_digest(refused), _digest(ran)]
    assert gens[0]["attempt"] != gens[1]["attempt"]


def test_pydracli_pool_status_release_hold_collect(tmp_path, tasks, pools):
    """``pydracli pool status`` reports epochs, queues and holds; ``release-hold`` lifts a queue's
    holds; ``collect`` removes ended coordinators below the newest epoch and keeps a payload an
    unsettled ticket names."""
    from click.testing import CliRunner

    from pydra.scripts.cli import cli
    from pydra.workers.pool.substrate import ExternalSubstrate

    sub = _submitter(tmp_path)
    first = _warm(tmp_path, pools, sub, substrate=ExternalSubstrate())
    runner = GraphRunner(
        tasks.Many(xs=[5]), sub.store, on_error="raise_at_end", submitter=sub
    )
    first.bind(lambda job, outcome: None)
    first.submit(runner.ready().dispatch)
    _wait(lambda: len(_tickets(first.root)) == 1, "the ticket")
    label = "ab" * 32
    first.pool.hold("cpu", 1, label)
    first.close()
    _warm(tmp_path, pools, sub, substrate=ExternalSubstrate()).close()
    root = str(first.root)
    cli_runner = CliRunner()

    status = json.loads(cli_runner.invoke(cli, ["pool", "status", root]).output)
    assert status["epochs"] == [
        {"epoch": 1, "ended": True},
        {"epoch": 2, "ended": True},
    ]
    assert status["queues"]["cpu"]["waiting_tickets"] == 1
    assert status["queues"]["cpu"]["holds"] == {label: 1}

    out = cli_runner.invoke(cli, ["pool", "release-hold", root, "--queue", "cpu"])
    assert out.exit_code == 0 and "released" in out.output
    status = json.loads(cli_runner.invoke(cli, ["pool", "status", root]).output)
    assert status["queues"]["cpu"]["holds"] == {}

    out = cli_runner.invoke(cli, ["pool", "collect", root, "--payload-age", "0"])
    assert out.exit_code == 0 and "1 ended coordinator(s)" in out.output
    assert sorted(p.name for p in (first.root / "coordinator").iterdir()) == ["2"]
    assert (
        len(list((first.root / "payloads").iterdir())) == 1
    )  # its ticket is unsettled


# -- releasing a hold ------------------------------------------------------------------------


FAULT = {"kind": "infrastructure", "type": "Probe", "message": "a probe"}


def _held_runs(tmp_path, tasks, pools, xs):
    """A coordinator whose follower the test drives, following one ticket for each of ``xs``, with
    the jobs, the outcomes reported and the jobs' residency label"""
    from pydra.workers.pool.pool import _label

    sub = _submitter(tmp_path)
    pool = _polling_pool(tmp_path, pools, sub, classes=[_class(quantum_jobs=1)])
    reported = {}
    pool.bind(reported.__setitem__)
    jobs = _round(sub, tasks, xs)
    pool.submit(jobs)
    pool._write()
    assert len(pool._tickets) == len(xs)
    return pool, jobs, reported, _label(())


def _hold(pool, label, epoch=1, ticket=None):
    """Hold ``label`` on ``cpu`` as a worker does at its budget"""
    pool.pool.infrastructure_fault(
        "cpu", epoch, label, {"fault": FAULT, "phase": "load", "ticket": ticket}
    )
    pool.pool.hold("cpu", epoch, label)


def _held(outcome):
    return isinstance(outcome, NotRun) and outcome.held


def test_a_run_on_a_queue_held_by_anothers_ticket_is_told(tmp_path, tasks, pools):
    """No outcome of a followed ticket says that the residency is held: the mark does. A job that
    finished before the hold is reported with its result."""
    pool, jobs, reported, label = _held_runs(tmp_path, tasks, pools, [1, 2])
    first = pool._by_key[next(k for k, j in pool._by_key.items() if j.job is jobs[0])]
    _settle_ticket(pool.root, "cpu", first.ticket.digest, fault=NOT_CONTENT)
    _hold(pool, label)
    pool._poll()
    assert isinstance(reported[jobs[0]], Failed)
    assert _held(reported[jobs[1]])
    why = reported[jobs[1]].reason
    assert f"residency {label} held on queue 'cpu'" in why
    assert "at load: Probe: a probe" in why


def test_release_hold_withdraws_what_no_run_follows(tmp_path, tasks, pools):
    """The tickets a held run left are withdrawn and the marks, the counts and the coordinator's
    memory of the hold are cleared; the next run puts its jobs in new tickets"""
    pool, jobs, reported, label = _held_runs(tmp_path, tasks, pools, [1, 2])
    _hold(pool, label)
    pool._poll()
    assert all(_held(reported[job]) for job in jobs) and pool._held
    assert len(pool.pool.open_tickets("cpu", label)) == 2

    assert pool.release_hold("cpu", residency=label) is True
    assert pool.pool.open_tickets("cpu", label) == []
    assert pool.pool.claim("cpu") is None
    assert pool.pool.holds("cpu", epoch=0) == {} and pool._held == {}
    assert pool.pool.infrastructure_fault("cpu", 1, label, {}) == 1
    reported.clear()
    pool.submit(jobs)
    pool._poll()
    assert reported == {} and len(pool.pool.open_tickets("cpu", label)) == 2


def test_a_hold_stays_while_a_job_of_it_is_open(tmp_path, tasks, pools):
    """In another class's queue the job would not count"""
    pool, jobs, reported, label = _held_runs(tmp_path, tasks, pools, [1])
    _hold(pool, label)
    assert pool.release_hold("cpu", residency=label) is False
    assert pool.pool.holds("cpu") == {label: 1}
    assert len(pool.pool.open_tickets("cpu", label)) == 1
    assert pool.release_hold("other", residency=label) is True
    assert pool.pool.holds("cpu") == {label: 1}
    pool._poll()
    assert _held(reported[jobs[0]])
    assert pool.release_hold("cpu", residency=label) is True


def test_a_hold_stays_while_a_worker_has_a_ticket_of_it(tmp_path, tasks, pools):
    pool, jobs, reported, label = _held_runs(tmp_path, tasks, pools, [1])
    [digest] = pool.pool.open_tickets("cpu", label)
    with _raw(pool.root) as raw:
        claim = raw.take("cpu", digest)
        _hold(pool, label)
        pool._poll()
        assert _held(reported[jobs[0]])
        assert pool.release_hold("cpu", residency=label) is False
        assert pool.pool.holds("cpu") == {label: 1}
        claim.release()
    assert pool.release_hold("cpu") is True
    assert pool.pool.holds("cpu") == {}


def test_a_fenced_coordinator_releases_no_hold(tmp_path, tasks, pools):
    pool, jobs, reported, label = _held_runs(tmp_path, tasks, pools, [1])
    pool.pool.take_epoch()
    _hold(pool, label, epoch=2)
    pool._poll()
    assert pool._open == {}
    assert pool.release_hold("cpu") is False
    assert pool.pool.holds("cpu") == {label: 2}
    assert len(pool.pool.open_tickets("cpu", label)) == 1


def test_release_of_an_environments_hold_leaves_the_followed_jobs(
    tmp_path, tasks, pools
):
    """An environment's tickets have any residency, so every ticket no run follows goes"""
    pool, jobs, reported, label = _held_runs(tmp_path, tasks, pools, [1, 2])
    environment = "e" * 64
    tickets = pool.pool.open_tickets("cpu", label)
    left = next(j for j in pool._by_key.values() if j.job is jobs[1])
    digest = left.ticket.digest
    with pool._lock:
        pool._forget(left)
    _hold(pool, environment, ticket=digest)
    assert sorted(pool.pool.open_tickets("cpu", environment)) == sorted(tickets)
    assert pool.release_hold("cpu", residency=environment) is True
    [kept] = pool.pool.open_tickets("cpu", label)
    assert kept != digest and kept in tickets


def test_no_poll_runs_during_a_release(tmp_path, tasks, pools, monkeypatch):
    """A poll could otherwise follow a ticket the release is about to withdraw"""
    pool, _, _, label = _held_runs(tmp_path, tasks, pools, [])
    pool.pool.hold("cpu", 1, label)
    free = []

    def seen(*args, **kwargs):
        def take():
            free.append(pool._pass.acquire(blocking=False))
            if free[-1]:
                pool._pass.release()

        thread = threading.Thread(target=take)
        thread.start()
        thread.join()
        return True

    monkeypatch.setattr(pool.pool, "release_holds", seen)
    assert pool.release_hold("cpu")

    def polled(**kwargs):
        seen()
        pool._stop.set()

    monkeypatch.setattr(pool, "_poll", polled)
    pool._follow_loop()
    assert free == [False, False]


def test_a_job_another_process_withdrew_is_put_again(tmp_path, tasks, pools):
    pool, jobs, reported, label = _held_runs(tmp_path, tasks, pools, [1])
    [digest] = pool.pool.open_tickets("cpu", label)
    with _raw(pool.root) as raw:
        assert raw.withdraw("cpu", digest, lambda key: True)
    pool._poll()
    pool._poll()
    [again] = pool.pool.open_tickets("cpu", label)
    assert again != digest and reported == {}
    _settle_ticket(pool.root, "cpu", again, fault=NOT_CONTENT)
    pool._poll()
    assert isinstance(reported[jobs[0]], Failed)


def test_release_hold_from_outside_leaves_a_live_coordinators_tickets(
    tmp_path, tasks, pools
):
    """Another process cannot see which tickets a coordinator follows, so all count as followed"""
    from click.testing import CliRunner

    from pydra.scripts.cli import cli

    pool, jobs, reported, label = _held_runs(tmp_path, tasks, pools, [1])
    _hold(pool, label)
    argv = ["pool", "release-hold", str(pool.root), "--queue", "cpu"]
    out = CliRunner().invoke(cli, argv)
    assert out.exit_code == 1 and "a hold stays" in out.output
    assert pool.pool.holds("cpu") == {label: 1}
    assert len(pool.pool.open_tickets("cpu", label)) == 1
    pool.close()
    out = CliRunner().invoke(cli, [*argv, "--residency", label])
    assert out.exit_code == 0 and "released" in out.output
    with _raw(pool.root) as raw:
        assert raw.holds("cpu", epoch=0) == {}
        assert raw.open_tickets("cpu", label) == []


# -- broken classes, blocking reads, queue caps and lagging listings --------------------


class NeverStarts:
    """A substrate whose workers never become live: every start is a failed start."""

    def __init__(self):
        self.handles = []
        self.starts = 0

    def attach(self, attachment):
        pass

    def check_root(self, root):
        pass

    def start(self, cls, n):
        from pydra.workers.pool.substrate import WorkerHandle

        self.starts += 1
        return [WorkerHandle(token=f"{self.starts:032x}", worker_class=cls.name)]

    def live(self):
        return []

    def stop(self, workers):
        pass

    def can_start(self, cls):
        return True


def _round(sub, tasks, xs, task=None, **kwargs):
    task = task or tasks.Many(xs=xs)
    runner = GraphRunner(
        task, sub.store, on_error="raise_at_end", submitter=sub, **kwargs
    )
    return runner.ready().dispatch


def _settle_ticket(root: Path, queue: str, digest: str, kind="failed", **fields):
    """Write ``kind`` for every job of a ticket under its current attempt, as a worker would."""
    with _raw(root) as raw:
        claim = raw.take(queue, digest)
        assert claim is not None
        for entry in claim.ticket.jobs:
            current = claim.current(entry)
            if current is not None:
                claim.outcome(entry, current[1]["attempt"], kind, **fields)
        claim.release()


NOT_CONTENT = {"kind": "infrastructure", "type": "Probe", "message": "a probe"}


def test_job_placed_after_its_class_broke_is_held(tmp_path, tasks, pools):
    """Jobs submitted to a class after it broke are reported ``NotRun(held=True)`` at once, naming
    the broken class; none is written or left unreported."""
    sub = _submitter(tmp_path)
    pool = _warm(
        tmp_path,
        pools,
        sub,
        substrate=NeverStarts(),
        faults=FaultBudgets(start_failures=2),
    )
    reported = []
    pool.bind(lambda job, outcome: reported.append((job, outcome)))
    pool.submit(_round(sub, tasks, [1]))
    _wait(lambda: len(reported) == 1, "the first job held when the class broke")
    second = _round(sub, tasks, [2])
    pool.submit(second)
    assert len(reported) == 2  # held by submit itself, before it returns
    for _, outcome in reported:
        assert outcome.held and "worker class 'cpu' is broken" in outcome.reason
    assert reported[1][0] is second[0]
    assert len(_tickets(pool.root)) == 1  # only the first job's ticket was written


def test_submit_and_cancel_stay_responsive_while_a_result_read_blocks(
    tmp_path, tasks, pools, monkeypatch
):
    """While the follower is blocked reading a result, ``submit`` and ``cancel`` return: the pool's
    lock is not held across a result read."""
    import threading

    from pydra.workers.pool.substrate import ExternalSubstrate

    sub = _submitter(tmp_path)
    pool = _warm(tmp_path, pools, sub, substrate=ExternalSubstrate())
    entered, release = threading.Event(), threading.Event()

    def blocking(job, attempt, settled):
        entered.set()
        release.wait()  # set by the test's finally, pass or fail
        return NotRun("read", held=False)

    monkeypatch.setattr(pool, "_result", blocking)
    reported = []
    pool.bind(lambda job, outcome: reported.append((job, outcome)))
    (first,) = _round(sub, tasks, [1])
    pool.submit([first])
    # followed by the pool: its put is whole (the ticket file is written before the job's
    # generation, and a ticket settled in between would get no outcome for the job)
    _wait(lambda: len(pool._tickets) == 1, "the first ticket followed")
    _settle_ticket(pool.root, "cpu", _digest(_tickets(pool.root)[0]), "done")
    try:
        assert entered.wait(BOUND), "the follower did not read the result"
        returned = threading.Event()

        def submit_and_cancel():
            handle = pool.submit(_round(sub, tasks, [2]))
            pool.cancel(handle)
            returned.set()

        threading.Thread(target=submit_and_cancel, daemon=True).start()
        assert returned.wait(
            BOUND / 4
        ), "submit or cancel blocked behind the result read"
        assert not release.is_set()
        assert [o.reason for _, o in reported] == ["cancelled"]
    finally:
        release.set()
    _wait(lambda: len(reported) == 2, "the blocked read's report")
    assert reported[1][0] is first


def test_an_outcome_record_is_read_once(tmp_path, tasks, pools, monkeypatch):
    """A ticket's jobs settling one poll apart have their outcome records read once each, not all
    of them again at every settle."""
    from pydra.workers.pool import storage

    sub = _submitter(tmp_path)
    pool = _polling_pool(tmp_path, pools, sub)
    reported, read = [], []
    pool.bind(lambda job, outcome: reported.append(job))
    pool._queue_jobs(_round(sub, tasks, list(range(5))), handle=None)
    pool._poll()
    read_file = storage._read

    def recording(d, name):
        read.append(name)
        return read_file(d, name)

    for n in range(1, 6):
        _settle_one(pool)
        with monkeypatch.context() as patched:
            patched.setattr(storage, "_read", recording)
            pool._poll()
        assert len(reported) == n
    outcomes = [name for name in read if name.endswith(".json")]
    assert len(outcomes) == len(set(outcomes)) == 5


def test_max_queued_jobs_caps_the_tickets_written(tmp_path, tasks, pools):
    """With ``max_queued_jobs=2`` five one-job tickets are written two at a time, as tickets
    settle."""
    from pydra.workers.pool.substrate import ExternalSubstrate

    sub = _submitter(tmp_path)
    pool = _warm(
        tmp_path,
        pools,
        sub,
        [_class(quantum_jobs=1)],
        substrate=ExternalSubstrate(),
        settings=_settings(max_queued_jobs=2),
    )
    reported = []
    pool.bind(lambda job, outcome: reported.append((job, outcome)))
    pool._queue_jobs(_round(sub, tasks, list(range(5))), handle=None)
    pool._poll()
    assert len(_tickets(pool.root)) == 2
    pool._poll()
    assert len(_tickets(pool.root)) == 2  # nothing settled: no room
    for ticket in _tickets(pool.root):
        _settle_ticket(pool.root, "cpu", _digest(ticket), fault=NOT_CONTENT)
    pool._poll()  # reads the two outcomes
    pool._poll()  # writes two more
    assert len(reported) == 2 and len(_tickets(pool.root)) == 4


def test_listing_behind_is_read_at_the_next_poll(tmp_path, tasks, pools, monkeypatch):
    """A settled mark ahead of the outcomes listed (an attribute cache) does not stall the poll: the
    follower does not wait for the listing, and reads the ticket again at a later poll.
    """
    from pydra.workers.pool import storage
    from pydra.workers.pool.storage import queue_label
    from pydra.workers.pool.substrate import ExternalSubstrate

    sub = _submitter(tmp_path)
    pool = _warm(tmp_path, pools, sub, substrate=ExternalSubstrate())
    reported = []
    pool.bind(lambda job, outcome: reported.append((job, outcome)))
    pool._queue_jobs(_round(sub, tasks, [1]), handle=None)
    pool._poll()
    digest = _digest(_tickets(pool.root)[0])
    settled = pool.root / "queues" / queue_label("cpu") / "settled"
    (settled / f"{digest}-1").touch()  # a mark whose outcome is not listed yet

    def no_waiting(seconds):
        raise AssertionError("the follower waited for a listing")

    monkeypatch.setattr(storage.time, "sleep", no_waiting)
    pool._poll()
    assert reported == []
    monkeypatch.undo()
    (settled / f"{digest}-1").unlink()
    _settle_ticket(pool.root, "cpu", digest, fault=NOT_CONTENT)
    pool._poll()
    assert len(reported) == 1


def test_failed_starts_back_off(tmp_path, tasks, pools):
    """After a failed start the class waits ``poll_s`` before the next, doubling, on the storage-free
    clock the follower passes."""
    sub = _submitter(tmp_path)
    substrate = NeverStarts()
    pool = _warm(tmp_path, pools, sub, substrate=substrate)
    pool.bind(lambda job, outcome: None)
    pool._queue_jobs(_round(sub, tasks, [1]), handle=None)
    pool._write()
    poll = pool.settings.poll_s
    starts = []
    for now in (100.0, 100.0, 1.5, 1.5, 3.0, 4.0):
        pool._scale(now if now == 100.0 else 100.0 + now * poll)
        starts.append(substrate.starts)
    # a start, its failure; after poll_s the next, its failure; then 2 x poll_s
    assert starts == [1, 1, 2, 2, 2, 3]


class RefusesStarts(NeverStarts):
    """A substrate whose every start raises, as an ``sbatch`` the scheduler refuses does."""

    def start(self, cls, n):
        from pydra.workers.pool.substrate import SubstrateError

        self.starts += 1
        raise SubstrateError("sbatch: error: invalid partition specified: gpuq")


class Pending(NeverStarts):
    """A substrate whose workers stay live, never ready, until `leave` ends them."""

    def start(self, cls, n):
        handles = super().start(cls, n)
        self.handles.extend(handles)
        return handles

    def live(self):
        return list(self.handles)

    def leave(self):
        self.handles.clear()


NEVER_STALE = LeaseSettings(
    stale_after=3600.0, renew_fraction=0.001, attribute_delay=0.0, timeout=7200.0
)

IN_USE, REFUSED, UNUSED = None, PermissionError, ProcessLookupError


@pytest.mark.skipif(not POSIX, reason="a process group is watched on POSIX only")
@pytest.mark.parametrize(
    "returncode, witness, group, gone",
    [
        (None, "closed", UNUSED, False),  # still running
        (-9, "held", UNUSED, False),  # a provider's process group is left
        (-9, "written", UNUSED, False),  # one was given up on
        (-9, "closed", IN_USE, False),  # a child is left, or the id was given again
        (-9, "closed", REFUSED, False),
        (-9, "closed", UNUSED, True),
        (0, "closed", UNUSED, True),
        (-9, None, UNUSED, False),  # not a process of this coordinator
    ],
)
def test_when_a_worker_is_known_to_have_ended(
    monkeypatch, returncode, witness, group, gone
):
    from types import SimpleNamespace

    from pydra.workers.pool import substrate

    def killpg(pgid, sig):
        assert (pgid, sig) == (7, 0)
        if group is not None:
            raise group

    monkeypatch.setattr(substrate.os, "killpg", killpg)
    read, write = os.pipe()
    os.set_blocking(read, False)
    if witness == "written":
        os.write(write, b"x")
    if witness != "held":
        os.close(write)
    handle = substrate.WorkerHandle(
        token="a" * 32,
        worker_class="cpu",
        process=SimpleNamespace(pid=7, poll=lambda: returncode),
        witness=open(read, "rb", buffering=0),
    )
    if witness is None:
        handle.forget()
    try:
        assert [handle.gone(), handle.gone()] == [gone, gone]
    finally:
        handle.forget()
        if witness == "held":
            os.close(write)


@pytest.mark.parametrize("ends_with_worker", [True, False])
def test_a_worker_is_marked_ended_once_it_is_known_to_be(
    tmp_path, tasks, pools, monkeypatch, ends_with_worker
):
    """A coordinator marks a worker of its own, ``attribute_delay`` after it knows; not one whose
    call is not known to end with it."""
    from pydra.workers.pool.substrate import WorkerHandle

    known = [False]
    monkeypatch.setattr(WorkerHandle, "gone", lambda self: known[0])
    substrate = Pending()
    sub = _submitter(tmp_path)
    lease = LeaseSettings(stale_after=60.0, attribute_delay=5.0, timeout=120.0)
    pool = _polling_pool(
        tmp_path, pools, sub, substrate=substrate, settings=_settings(lease=lease)
    )
    pool.bind(lambda job, outcome: None)
    pool.submit(_round(sub, tasks, [1]))
    pool._write()
    pool._scale(0.0)
    [handle] = substrate.handles
    handle.witness = open(os.devnull, "rb")
    other = "f" * 32
    for token in (handle.token, other):
        record = {"ends_with_worker": ends_with_worker, "jobs": []}
        pool.pool.write_call(token, 1, record)
    pool._scale(1.0)
    known[0] = True
    pool._scale(2.0)
    assert not pool.pool.worker_ended(handle.token)  # listed as live
    substrate.leave()
    known[0] = False
    pool._scale(3.0)
    assert not pool.pool.worker_ended(handle.token)
    known[0] = True
    for now in (4.0, 8.9):
        pool._scale(now)
        assert not pool.pool.worker_ended(handle.token)
    pool._scale(9.0)
    assert pool.pool.worker_ended(handle.token) is ends_with_worker
    assert not pool.pool.worker_ended(other)
    assert handle.witness is None and handle.token not in pool._ending


@pytest.mark.skipif(not POSIX, reason="a process group is watched on POSIX only")
def test_the_job_of_a_killed_worker_does_not_wait_for_its_claim_to_age(
    tmp_path, tasks, pools
):
    """The claim would be stale after an hour; the next worker runs the job, once more"""
    where = tmp_path / "runs"
    where.mkdir()
    sub = _submitter(tmp_path)
    pool = _warm(tmp_path, pools, sub, settings=_settings(lease=NEVER_STALE))
    runner = _drive(sub, tasks.OneCrash(where=str(where)), pool)
    ((job, _),) = runner.reported
    with _raw_as(pool.root, NEVER_STALE) as raw:
        gens = [r["cause"] for _, r in raw.generations(*_key(sub, job))]
    assert gens == ["put", "takeover"]


def _first_worker_ended(pool, jobs) -> bool:
    """Put ``jobs`` on the pool, wait until its first worker has ended and the coordinator is done
    with it, and return whether it was marked ended"""
    pool.bind(lambda job, outcome: None)
    pool.submit(jobs)
    _wait(lambda: pool.substrate.handles, "a worker to start")
    first = pool.substrate.handles[0]
    _wait(
        lambda: first.token not in pool._started and first.token not in pool._ending,
        "the coordinator to be done with the worker",
    )
    return pool.pool.worker_ended(first.token)


@pytest.fixture
def runs(tmp_path):
    where = tmp_path / "runs"
    where.mkdir()
    return where


posix_only = pytest.mark.skipif(
    not POSIX, reason="a process group is watched on POSIX only"
)


@posix_only
@pytest.mark.parametrize("resumable", [False, True])
def test_a_worker_whose_job_held_a_lease_of_the_stores_is_not_marked(
    tmp_path, tasks, pools, runs, resumable
):
    sub = _submitter(tmp_path)
    pool = _warm(tmp_path, pools, sub, settings=_settings(lease=NEVER_STALE))
    [job] = _round(sub, tasks, [], task=tasks.OneCrash(where=str(runs)))
    job._can_resume = resumable
    assert _first_worker_ended(pool, [job]) is not resumable


@posix_only
def test_a_worker_is_not_marked_while_its_providers_process_runs(
    tmp_path, tasks, pools, runs, monkeypatch
):
    """The provider's server outlives its worker until it is killed; the mark waits for it"""
    sub = _submitter(tmp_path)
    sub.providers = (tasks.Stubborn(),)
    pool = _warm(
        tmp_path,
        pools,
        sub,
        settings=_settings(lease=NEVER_STALE),
        providers=[f"{tasks.__name__}:Stubborn"],
    )
    alive = {}  # worker -> whether the server ran when it was marked
    write = pool.pool.write_worker_record

    def recording(token, name, record):
        if name == "ended.json":
            try:
                os.kill(int((runs / "server").read_text()), 0)
                alive[token] = True
            except ProcessLookupError:
                alive[token] = False
        write(token, name, record)

    monkeypatch.setattr(pool.pool, "write_worker_record", recording)
    task = tasks.CrashWithServer(server=str(runs), where=str(runs))
    assert _first_worker_ended(pool, [Job(task=task, submitter=sub, name="c")])
    assert alive[pool.substrate.handles[0].token] is False


@posix_only
def test_a_worker_killed_by_a_stop_is_not_marked(tmp_path, tasks, pools, runs):
    """`LocalSubstrate.stop` kills the clients of containers with the worker: they may run on"""
    sub = _submitter(tmp_path)
    pool = _warm(tmp_path, pools, sub, settings=_settings(lease=NEVER_STALE))
    jobs = _round(sub, tasks, [], task=tasks.OneGate(where=str(runs)))
    pool.bind(lambda job, outcome: None)
    pool.submit(jobs)
    _wait(lambda: (runs / "first").exists(), "the job to start")
    first = pool.substrate.handles[0]
    pool.substrate.stop_wait = 0.0
    pool.substrate.stop([first])
    first.process.wait(BOUND)
    _wait(
        lambda: first.token not in pool._started and first.token not in pool._ending,
        "the coordinator to be done with the worker",
    )
    assert not first.gone() and not pool.pool.worker_ended(first.token)


FAKE_DOCKER = """#!{python}
# ``docker run`` whose container is no child of the client, which ends with its worker
import os, signal, subprocess, sys
code = "import os, sys, time; open(sys.argv[1], 'a').write(str(os.getpid()) + ' '); time.sleep(600)"
container = subprocess.Popen(
    [sys.executable, "-c", code, {started!r}],
    start_new_session=True,
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
while not os.path.exists({started!r}):
    pass
os.kill(os.getppid(), signal.SIGKILL)
"""


@posix_only
def test_a_worker_whose_container_may_run_on_is_not_marked(
    tmp_path, pools, tasks, runs, monkeypatch
):
    """The worker and the client of its job's container have ended; the container runs on"""
    from pydra.compose import shell
    from pydra.environments.docker import Docker

    started = runs / "started"
    client = tmp_path / "bin" / "docker"
    client.parent.mkdir()
    client.write_text(FAKE_DOCKER.format(python=sys.executable, started=str(started)))
    client.chmod(0o755)
    monkeypatch.setenv("PATH", f"{client.parent}{os.pathsep}{os.environ['PATH']}")
    sub = _submitter(tmp_path)
    pool = _warm(tmp_path, pools, sub, settings=_settings(lease=NEVER_STALE))
    task = shell.define("true")()
    job = Job(
        task=task,
        submitter=sub,
        name="d",
        environment=Docker(image="busybox", identity="sha256:0"),
    )
    try:
        assert not _first_worker_ended(pool, [job])
        [container] = started.read_text().split()
        os.kill(int(container), 0)
    finally:
        pool.close()
        for pid in started.read_text().split() if started.exists() else ():
            os.kill(int(pid), signal.SIGKILL)


class _Events(logging.Handler):
    """The ``pydra.pool`` records emitted while it is installed."""

    def __init__(self):
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)

    def __enter__(self):
        logging.getLogger("pydra.pool").addHandler(self)
        return self

    def __exit__(self, *exc):
        logging.getLogger("pydra.pool").removeHandler(self)

    def named(self, event: str) -> list[logging.LogRecord]:
        return [r for r in self.records if getattr(r, "event", None) == event]


def test_a_failed_ticket_write_puts_the_jobs_back(tmp_path, tasks, pools, monkeypatch):
    """A ticket write that raises leaves its jobs waiting, never dropped: they are still wanted, the
    next write puts them, and the failure is a ``write_failed`` pool event."""
    sub = _submitter(tmp_path)
    pool = _warm(tmp_path, pools, sub, substrate=Recording())
    pool.bind(lambda job, outcome: None)
    pool._queue_jobs(_round(sub, tasks, [1, 2]), handle=None)
    put = pool.pool.put
    calls = []

    def failing_once(queue, ticket):
        calls.append(queue)
        if len(calls) == 1:
            raise OSError("No space left on device")
        return put(queue, ticket)

    monkeypatch.setattr(pool.pool, "put", failing_once)
    with _Events() as events:
        pool._write()
    assert _tickets(pool.root) == []
    assert sorted(j.job.state_index for j in pool._waiting["cpu"]) == [0, 1]
    assert pool._demand() == {"cpu": 1}  # still wanted: a worker is started for them
    [event] = events.named("write_failed")
    assert "No space left on device" in event.cause and event.queue == "cpu"
    pool._write()
    assert sum(len(t["jobs"]) for t in _tickets(pool.root)) == 2
    assert "cpu" not in pool._waiting


def test_ticket_writes_that_keep_failing_hold_the_jobs(
    tmp_path, tasks, pools, monkeypatch
):
    """Ticket writes that keep failing (``start_deadline_failures`` times over ``start_deadline_s``)
    break the class: the submitter gets ``NotRun(held=True)`` naming the write error, and the run
    ends rather than hanging.
    """

    def failing(queue, ticket):
        raise OSError("Read-only file system")

    sub = _submitter(tmp_path)
    pool = _warm(
        tmp_path,
        pools,
        sub,
        substrate=Recording(),
        settings=_settings(start_deadline_s=0.5),
    )
    monkeypatch.setattr(pool.pool, "put", failing)
    with pytest.raises(RunIncomplete) as info:
        _drive(sub, tasks.Many(xs=[1, 2]), pool)
    not_run = info.value.not_run
    assert len(not_run) == 2
    for _, outcome in not_run:
        assert isinstance(outcome, NotRun) and outcome.held
        assert "Read-only file system" in outcome.reason


def test_refused_starts_hold_the_jobs_before_the_backoff_ladder_ends(
    tmp_path, tasks, pools
):
    """A class whose every start is refused breaks once ``start_deadline_failures`` starts have failed
    over ``start_deadline_s``: its jobs are ``NotRun(held=True)`` naming the latest start error,
    well before ``start_failures`` backed-off starts would have broken it."""
    budget = FaultBudgets().start_failures
    settings = _settings(poll_s=0.5, start_deadline_s=1.0)
    # the backoff after failed starts 1 and 2 (0.5 s, then 1 s) puts start 3 past the
    # deadline, so the deadline breaks the class at start 3, whatever the machine's speed
    assert settings.start_deadline_failures == 3 < budget
    sub = _submitter(tmp_path)
    substrate = RefusesStarts()
    pool = _warm(tmp_path, pools, sub, substrate=substrate, settings=settings)
    with pytest.raises(RunIncomplete) as info:
        _drive(sub, tasks.Many(xs=[1, 2]), pool)
    assert substrate.starts == settings.start_deadline_failures
    assert len(info.value.not_run) == 2
    for _, outcome in info.value.not_run:
        assert isinstance(outcome, NotRun) and outcome.held
        assert "worker class 'cpu' is broken" in outcome.reason
        assert "invalid partition specified: gpuq" in outcome.reason


def test_a_pending_start_is_not_cut_short(tmp_path, tasks, pools):
    """A start still pending when ``start_deadline_s`` has passed (a slow model load, a queued Slurm
    job) is waited for; once it too leaves without a ready mark, the class breaks at once.
    """
    sub = _submitter(tmp_path)
    substrate = Pending()
    pool = _warm(
        tmp_path,
        pools,
        sub,
        substrate=substrate,
        settings=_settings(
            poll_s=1.0, start_deadline_s=10.0, start_deadline_failures=2
        ),
    )
    reported = []
    pool.bind(lambda job, outcome: reported.append((job, outcome)))
    pool._queue_jobs(_round(sub, tasks, [1]), handle=None)
    pool._write()
    pool._scale(100.0)  # starts one
    substrate.leave()
    pool._scale(100.5)  # it left without a ready mark: failed start 1
    pool._scale(102.0)  # after the backoff, a second start, which stays pending
    assert substrate.starts == 2 and not pool._broken
    pool._scale(150.0)  # long past start_deadline_s, but a start is pending
    assert not pool._broken and reported == []
    substrate.leave()
    pool._scale(151.0)  # the pending start failed too
    assert "cpu" in pool._broken
    assert len(reported) == 1 and reported[0][1].held


def test_start_and_listing_failures_are_pool_events(tmp_path, tasks, pools):
    """A failed listing, a refused start and a broken class are each a pool event (a ``pydra.pool``
    log record carrying ``event``), not only a warning's text."""

    class ListingFails(RefusesStarts):
        listing = True

        def live(self):
            if self.listing:
                raise OSError("squeue: error: slurm_load_jobs error: timed out")
            return []

    sub = _submitter(tmp_path)
    substrate = ListingFails()
    pool = _warm(
        tmp_path,
        pools,
        sub,
        substrate=substrate,
        settings=_settings(poll_s=1.0, start_deadline_s=5.0, start_deadline_failures=2),
    )
    pool.bind(lambda job, outcome: None)
    pool._queue_jobs(_round(sub, tasks, [1]), handle=None)
    pool._write()
    with _Events() as events:
        pool._scale(100.0)
        substrate.listing = False
        pool._scale(101.0)
        pool._scale(110.0)
    [listing] = events.named("listing_failed")
    assert "timed out" in listing.cause
    started = events.named("start_failed")
    assert "invalid partition" in started[0].cause
    assert started[0].worker_class == "cpu" and started[0].failures == 1
    [broken] = events.named("class_broken")
    assert broken.worker_class == "cpu" and "invalid partition" in broken.cause


def test_a_stale_streak_never_breaks_a_class_without_a_start(tmp_path, tasks, pools):
    """A failure streak ends when its class has no waiting jobs: after a failed start, a cancelled
    run and an hour idle, a new run's first poll starts a worker rather than breaking the class.
    """
    from pydra.engine.executor import Handle

    sub = _submitter(tmp_path)
    substrate = Pending()
    substrate.stop = lambda workers: [
        substrate.handles.remove(w) for w in workers if w in substrate.handles
    ]
    pool = _warm(
        tmp_path,
        pools,
        sub,
        substrate=substrate,
        settings=_settings(
            poll_s=1.0, start_deadline_s=120.0, start_deadline_failures=1
        ),
    )
    pool.bind(lambda job, outcome: None)
    jobs = _round(sub, tasks, [1])
    handle = Handle(pool, tuple(jobs), set(jobs))
    pool._queue_jobs(jobs, handle=handle)
    pool._write()
    pool._scale(100.0)  # start 1
    substrate.leave()
    pool._scale(100.5)  # failed start 1
    pool._scale(102.0)  # start 2, pending
    pool.cancel(handle)  # the run goes away
    pool._scale(
        103.0
    )  # no waiting work: the pending surplus is stopped, the streak ends
    starts = substrate.starts
    pool._queue_jobs(_round(sub, tasks, [2]), handle=None)
    pool._write()
    pool._scale(4000.0)  # an hour later, a new run
    assert "cpu" not in pool._broken
    assert substrate.starts == starts + 1


def test_ticket_write_streak_ends_with_its_waiting_jobs(
    tmp_path, tasks, pools, monkeypatch
):
    """A queue's write streak ends when nothing waits to be written: one failed write, its jobs
    cancelled, and a failed write an hour later does not break the class."""
    from pydra.engine.executor import Handle

    sub = _submitter(tmp_path)
    pool = _warm(
        tmp_path,
        pools,
        sub,
        substrate=Recording(),
        settings=_settings(start_deadline_s=0.05, start_deadline_failures=2),
    )
    pool.bind(lambda job, outcome: None)

    def failing(queue, ticket):
        raise OSError("Stale file handle")

    monkeypatch.setattr(pool.pool, "put", failing)
    import time
    import threading

    jobs = _round(sub, tasks, [1])
    handle = Handle(pool, tuple(jobs), set(jobs))
    pool._queue_jobs(jobs, handle=handle)
    pool._write()  # failed write 1
    pool.cancel(handle)
    pool._write()  # nothing waits: the streak ends
    # an hour on, on the monotonic clock as this thread (the code under test) reads it
    real_monotonic, me = time.monotonic, threading.current_thread()
    with monkeypatch.context() as later:
        later.setattr(
            time,
            "monotonic",
            lambda: real_monotonic()
            + (3600 if threading.current_thread() is me else 0),
        )
        pool._queue_jobs(_round(sub, tasks, [2]), handle=None)
        pool._write()  # failed write 1 of a fresh streak
    assert "cpu" not in pool._broken


class _Vanishing(dict):
    """A dict whose entries another thread removes while it is being iterated."""

    def __iter__(self):
        keys = list(super().__iter__())
        for key in keys:
            super().pop(key, None)
        return iter(keys)


def test_ending_streaks_races_no_submit(tmp_path, tasks, pools):
    """A submit that ends a write streak while the follower ends it too neither raises nor leaves a
    job half-registered: every job of the call is open, and none is reported."""
    import threading
    import time

    sub = _submitter(tmp_path)
    pool = _warm(tmp_path, pools, sub, substrate=Recording())
    reported = []
    pool.bind(lambda job, outcome: reported.append((job, outcome)))
    pool._write_failing = _Vanishing(cpu=(0.0, 1, "OSError: Stale file handle"))
    jobs = _round(sub, tasks, [1, 2])
    pool.submit(jobs)  # work arrives at an idle class: its streaks end
    assert all(job in pool._open for job in jobs) and reported == []

    stop, errors = threading.Event(), []

    def follower():
        while not stop.is_set():
            try:
                with pool._lock:
                    pool._write_failing["cpu"] = (0.0, 1, "OSError")
                pool._end_streaks("cpu")
            except Exception as err:  # pragma: no cover - the failure being tested
                errors.append(err)

    thread = threading.Thread(target=follower)
    thread.start()
    try:
        deadline = time.monotonic() + 0.5
        n = 10
        while time.monotonic() < deadline:
            more = _round(sub, tasks, [n, n + 1])
            n += 2
            with pool._lock:  # an idle class again, so the next submit ends its streaks
                pool._open.clear()
                pool._by_key.clear()
            pool._queue_jobs(more, handle=None)
            assert all(job in pool._open for job in more)
    finally:
        stop.set()
        thread.join()
    assert errors == [] and reported == []
    assert "cpu" not in pool._broken


def test_the_deadline_never_breaks_ahead_of_a_due_retry(tmp_path, tasks, pools):
    """With ``poll_s`` longer than ``start_deadline_s``, one refused start does not break the class:
    the backed-off retry runs, and the class breaks only at the failed attempt that completes
    ``start_deadline_failures``."""
    sub = _submitter(tmp_path)
    substrate = RefusesStarts()
    pool = _warm(
        tmp_path,
        pools,
        sub,
        substrate=substrate,
        settings=_settings(poll_s=150.0, start_deadline_s=120.0),
    )
    pool.bind(lambda job, outcome: None)
    pool._queue_jobs(_round(sub, tasks, [1]), handle=None)
    pool._write()
    pool._scale(0.0)  # refused 1
    pool._scale(150.0)  # the retry is due: refused 2
    assert substrate.starts == 2 and "cpu" not in pool._broken
    pool._scale(
        299.0
    )  # long past the deadline, but no retry is due yet: nothing judged
    assert substrate.starts == 2 and "cpu" not in pool._broken
    pool._scale(450.0)  # refused 3: the streak has its failures and its time
    assert substrate.starts == 3 and "cpu" in pool._broken


def test_an_unencodable_job_fails_alone(tmp_path, tasks, pools, monkeypatch):
    """A job its codec cannot encode is ``Failed`` with the error on its own: the jobs beside it are
    written, nothing is held, and the class is not broken."""
    from pydra.engine.runner import Failed
    from pydra.workers.pool.codec import PrivatePickle

    encode = PrivatePickle.encode

    def unpicklable_first(self, job):
        if job.state_index == 0:
            raise TypeError("cannot pickle '_thread.lock' object")
        return encode(self, job)

    monkeypatch.setattr(PrivatePickle, "encode", unpicklable_first)
    sub = _submitter(tmp_path)
    pool = _warm(
        tmp_path,
        pools,
        sub,
        substrate=Recording(),
        settings=_settings(start_deadline_s=0.05, start_deadline_failures=1),
    )
    reported = []
    pool.bind(lambda job, outcome: reported.append((job, outcome)))
    pool._queue_jobs(_round(sub, tasks, [1, 2, 3]), handle=None)
    pool._write()
    [(job, outcome)] = reported
    assert job.state_index == 0 and isinstance(outcome, Failed)
    assert "cannot pickle" in str(outcome.error)
    assert sum(len(t["jobs"]) for t in _tickets(pool.root)) == 2
    assert not pool._broken and "cpu" not in pool._waiting


class Flaky:
    """A `LocalSubstrate` whose starts are refused while ``refuse`` is set."""

    def __new__(cls):
        from pydra.workers.pool.substrate import LocalSubstrate, SubstrateError

        class _Flaky(LocalSubstrate):
            refuse = True

            def start(self, worker_class, n):
                if self.refuse:
                    raise SubstrateError("sbatch: error: Socket timed out")
                return super().start(worker_class, n)

        return _Flaky()


@pytest.mark.parametrize("lift", ["release_hold", "retry"])
def test_a_broken_class_recovers(tmp_path, tasks, pools, lift):
    """A class broken by refused starts recovers: after `WarmPool.release_hold`, or on a ``retry``
    of the job it held, the next start is a fresh attempt, and once starts work the job runs.
    """
    sub = _submitter(tmp_path)
    substrate = Flaky()
    pool = _warm(
        tmp_path,
        pools,
        sub,
        substrate=substrate,
        settings=_settings(start_deadline_s=0.2, start_deadline_failures=2),
    )
    reported = []
    pool.bind(lambda job, outcome: reported.append((job, outcome)))
    jobs = _round(sub, tasks, [7])
    pool.submit(jobs)
    _wait(lambda: reported, "the job held when the class broke")
    [(_, held)] = reported
    assert isinstance(held, NotRun) and held.held and "Socket timed out" in held.reason
    substrate.refuse = False
    if lift == "release_hold":
        assert pool.release_hold("cpu") and "cpu" not in pool._broken
    reported.clear()
    pool.submit(jobs)  # the runner's retry hands the held job out again
    _wait(lambda: reported, "the retried job's outcome")
    [(job, outcome)] = reported
    assert job is jobs[0]
    assert not isinstance(outcome, NotRun) and not outcome.errored
    assert "cpu" not in pool._broken


def test_every_done_is_read_settled(tmp_path, tasks, pools, monkeypatch):
    """A ``done`` a taker settled from the store (``served``) has a commit record as a run's
    does, so both are read with the store's visibility retry."""
    from pydra.workers.pool.substrate import ExternalSubstrate

    sub = _submitter(tmp_path)
    pool = _warm(
        tmp_path, pools, sub, [_class(quantum_jobs=1)], substrate=ExternalSubstrate()
    )
    reads = []

    def recording(job, attempt, settled):
        reads.append((job.task.x, settled))
        return NotRun("read", held=False)

    monkeypatch.setattr(pool, "_result", recording)
    pool.bind(lambda job, outcome: None)
    pool._queue_jobs(_round(sub, tasks, [1, 2]), handle=None)
    pool._poll()
    one, two = sorted(_tickets(pool.root), key=lambda t: t["jobs"][0]["checksum"])
    _settle_ticket(pool.root, "cpu", _digest(one), "done", served=True)
    _settle_ticket(pool.root, "cpu", _digest(two), "done")
    pool._poll()
    assert sorted(settled for _, settled in reads) == [True, True]


def test_a_done_without_a_commit_record_is_failed_by_reference(
    tmp_path, tasks, pools, monkeypatch
):
    """Under ``by_reference`` a ``done`` with no commit record is reported
    `Failed(CommitRecordMissing)`, and its job's result is never read."""
    from pydra.workers.pool.pool import CommitRecordMissing
    from pydra.workers.pool.substrate import ExternalSubstrate

    sub = _submitter(tmp_path)
    pool = _warm(
        tmp_path,
        pools,
        sub,
        [_class(quantum_jobs=1)],
        substrate=ExternalSubstrate(),
        by_reference=True,
    )
    monkeypatch.setattr(sub.store, "visibility_timeout", 0.0)
    read = []
    monkeypatch.setattr(pool, "_result", lambda *args: read.append(args))
    reported = []
    pool.bind(lambda job, outcome: reported.append(outcome))
    pool._queue_jobs(_round(sub, tasks, [1]), handle=None)
    pool._poll()
    [ticket] = _tickets(pool.root)
    _settle_ticket(pool.root, "cpu", _digest(ticket), "done", served=True)
    pool._poll()
    [outcome] = reported
    assert isinstance(outcome, Failed) and isinstance(
        outcome.error, CommitRecordMissing
    )
    assert read == []


def test_a_by_reference_worker_serves_a_lone_job_reading_no_output(
    tmp_path, tasks, pools, monkeypatch
):
    """`PoolSettings.by_reference` reaches the workers: a worker of a ``by_reference`` pool serves
    a job the store holds reading its context alone, records the serve, and the coordinator reads
    nothing."""
    from pydra.engine.portable.store import Committed
    from pydra.workers.pool.substrate import ExternalSubstrate
    from pydra.workers.pool.worker import Worker

    sub = _submitter(tmp_path)
    task = tasks.Echo(x=4)
    with Submitter(worker="debug", store=sub.store) as direct:
        Job(task=task, submitter=direct, name="first").run()
    cls = _class(quantum_jobs=1)
    pool = _warm(
        tmp_path, pools, sub, [cls], substrate=ExternalSubstrate(), by_reference=True
    )
    assert pool.settings.by_reference
    reads = []
    inner = type(sub.store)._read_entry

    def recording(self, *args, **kwargs):
        reads.append(kwargs.get("outputs"))
        return inner(self, *args, **kwargs)

    monkeypatch.setattr(type(sub.store), "_read_entry", recording)
    worker = Worker(pool.root, cls, settings=pool.settings, device_memory=lambda: None)
    thread = threading.Thread(target=worker.run)
    thread.start()
    reported = []
    try:
        pool.bind(lambda job, outcome: reported.append(outcome))
        pool.submit([Job(task=task, submitter=sub, name="again")])
        _wait(lambda: reported, "the outcome")
    finally:
        worker.stop.set()
        thread.join(BOUND)
    [committed] = reported
    assert isinstance(committed, Committed) and committed.served
    assert reads == [frozenset()]


JSON_WORKER = """
import json
import pickle
import sys
from pathlib import Path


def refuse(*args, **kwargs):
    raise AssertionError("the worker unpickled")


pickle.loads = pickle.load = refuse
import cloudpickle

cloudpickle.loads = cloudpickle.load = refuse

import _pydra_warm_pool_tasks as tasks
from pydra.workers.pool.settings import PoolSettings
from pydra.workers.pool.worker import Worker

root, cls, settings, out = sys.argv[1:]
worker = Worker(
    root,
    cls,
    settings=PoolSettings.from_json(json.loads(Path(settings).read_text())),
    codec=tasks.EchoJson(),
    device_memory=lambda: None,
)
Path(out).write_text(json.dumps({"store": worker.store.path}))
worker.run()
"""


def test_a_json_codec_job_commits_to_the_pools_store(
    tmp_path, tasks, pools, processes, monkeypatch
):
    """A worker in another process, where pickle raises, rebuilds the pool's store from its JSON
    description and decodes a JSON codec's job onto it, so the job runs and commits there and
    nothing is written to the default store of the worker's user."""
    from pydra.utils.general import CACHE_ROOT_ENV_VAR, default_store_root
    from pydra.workers.pool.substrate import ExternalSubstrate

    monkeypatch.setenv(CACHE_ROOT_ENV_VAR, str(tmp_path / "user-cache"))
    sub = _submitter(tmp_path)
    cls = _class(quantum_jobs=1)
    codec = tasks.EchoJson()
    pool = _warm(
        tmp_path, pools, sub, [cls], substrate=ExternalSubstrate(), codec=codec
    )
    (tmp_path / "json_worker.py").write_text(JSON_WORKER)
    out = tmp_path / "worker-store.json"
    proc = subprocess.Popen(
        [
            sys.executable,
            str(tmp_path / "json_worker.py"),
            str(pool.root),
            cls.name,
            str(pool.settings_path),
            str(out),
        ],
        start_new_session=POSIX,
    )
    processes.append(proc)
    reported = []
    job = Job(task=tasks.Echo(x=4), submitter=sub, name="echo")
    pool.bind(lambda job, outcome: reported.append(outcome))
    pool.submit([job])
    _wait(lambda: reported, "the outcome")
    [outcome] = reported
    assert not isinstance(outcome, (Failed, NotRun)), outcome
    assert json.loads(out.read_text()) == {"store": sub.store.path}
    assert sub.store.find(job).result.outputs.out == 4
    assert not default_store_root().exists()
    assert proc.wait(BOUND) == 0


def test_a_json_codec_pool_needs_a_described_store(tmp_path, tasks, pools):
    """A codec that carries no store needs one the pool can describe as plain data: a store with a
    hook is refused before the pool is made; under `PrivatePickle`, whose jobs carry their store,
    the pool names no description."""
    from pydra.engine.portable.store import PortableStore
    from pydra.workers.pool.pool import WarmPool
    from pydra.workers.pool.store_description import StoreNotDescribable
    from pydra.workers.pool.substrate import ExternalSubstrate

    (tmp_path / "store").mkdir(mode=0o700)
    store = PortableStore(
        tmp_path / "store", trust="private", on_commit=lambda *args: None
    )
    with pytest.raises(StoreNotDescribable, match="on_commit"):
        WarmPool(
            tmp_path / "pool",
            [_class()],
            ExternalSubstrate(),
            store=store,
            settings=_settings(),
            codec=tasks.EchoJson(),
        )
    assert not (tmp_path / "pool").exists()
    pool = WarmPool(
        tmp_path / "pool",
        [_class()],
        ExternalSubstrate(),
        store=store,
        settings=_settings(),
    )
    pools.append(pool)
    assert pool.settings.store is None


def test_by_reference_is_the_pools_alone(tmp_path, pools):
    """``PoolSettings.by_reference`` is written by `WarmPool` from its own ``by_reference``: given
    in the settings to a pool made without it, it is refused."""
    from pydra.workers.pool.settings import PoolSettings

    settings = _settings(by_reference=True)
    assert PoolSettings.from_json(settings.to_json()).by_reference
    with pytest.raises(ValueError, match="by_reference"):
        _warm(tmp_path, pools, _submitter(tmp_path), settings=settings)


def _recorded_entry_reads(monkeypatch) -> list:
    """The cdirs of the entries this process reads from a `PortableStore` from now on"""
    from pydra.engine.portable.store import PortableStore

    reads = []
    inner = PortableStore._read_entry

    def recording(self, root, ref, *args, **kwargs):
        reads.append(ref.cdir)
        return inner(self, root, ref, *args, **kwargs)

    monkeypatch.setattr(PortableStore, "_read_entry", recording)
    return reads


@pytest.mark.parametrize("by_reference", [True, False])
def test_pool_report_reads_no_output_member(
    tmp_path, tasks, pools, monkeypatch, by_reference
):
    """A pool made ``by_reference`` reports a done job as the `Committed` that names its entry,
    and the coordinator reads no entry to report it; a default pool reads each job's entry
    """
    from pydra.engine.portable.store import Committed

    sub = _submitter(tmp_path)
    pool = _warm(tmp_path, pools, sub, by_reference=by_reference)
    reported = []
    pool.bind(lambda job, outcome: reported.append((job, outcome)))
    jobs = _round(sub, tasks, [1, 2])
    reads = _recorded_entry_reads(monkeypatch)
    pool.submit(jobs)
    _wait(lambda: len(reported) == 2, "both outcomes")
    if by_reference:
        assert [type(outcome) for _, outcome in reported] == [Committed, Committed]
        assert reads == []
    else:
        assert not any(isinstance(outcome, Committed) for _, outcome in reported)
        assert sorted(reads) == sorted(job.checksum for job in jobs)


def test_committed_report_names_the_entry(tmp_path, tasks, pools):
    """The reported `Committed` names the job's entry, which the store reads back; a pool made
    without ``by_reference`` reports the `Result` as before"""
    from pydra.engine.portable.layout import cdir_for
    from pydra.engine.portable.store import Committed

    sub = _submitter(tmp_path)
    pool = _warm(tmp_path, pools, sub, by_reference=True)
    reported = []
    pool.bind(lambda job, outcome: reported.append((job, outcome)))
    pool.submit(_round(sub, tasks, [3]))
    _wait(lambda: reported, "the outcome")
    [(job, committed)] = reported
    assert isinstance(committed, Committed) and committed.stored
    assert committed.entry.cdir == cdir_for(job.checksum)
    assert committed.entry.fingerprint == sub.store.identity.fingerprint(job.context)
    assert sub.store.read_committed(job, committed).outputs.out == 3
    pool.close()
    sub = _submitter(tmp_path / "plain")
    pool = _warm(tmp_path / "plain", pools, sub)
    reported.clear()
    pool.bind(lambda job, outcome: reported.append((job, outcome)))
    pool.submit(_round(sub, tasks, [3]))
    _wait(lambda: reported, "the outcome")
    [(_, result)] = reported
    assert not isinstance(result, Committed) and result.outputs.out == 3


def test_runner_reads_a_committed_report_through_the_store(tmp_path, tasks, pools):
    """A `GraphRunner` driven over a ``by_reference`` pool holds each job's `Committed` and reads
    its result through the store"""
    sub = _submitter(tmp_path)
    pool = _warm(tmp_path, pools, sub, by_reference=True)
    from pydra.engine.portable.store import Committed

    runner = _drive(sub, tasks.Many(xs=[1, 2]), pool)
    assert runner.done and not runner.failed
    assert sorted(type(o).__name__ for _, o in runner.reported) == ["Committed"] * 2
    for job, committed in runner.reported:
        assert job.committed == committed and isinstance(committed, Committed)
        assert job.result().outputs.out == job.task.x


def test_content_fault_reported_as_the_jobs_errored_result(tmp_path, tasks, pools):
    """A task that raises is ``failed`` with a content fault; the pool reports the job's own errored
    result (its ``_error.json``), not a bare ``Failed``."""
    sub = _submitter(tmp_path)
    pool = _warm(tmp_path, pools, sub)
    runner = _drive(sub, tasks.Fails(xs=[1]), pool, check=False)
    ((_, outcome),) = runner.reported
    assert getattr(outcome, "errored", False) is True
    assert runner.errors and "always fails" in "\n".join(runner.errors)


def test_tickets_are_cut_at_a_node_change(tmp_path, tasks, pools):
    """Two nodes of one round on one queue become two tickets, one per node."""
    from pydra.workers.pool.substrate import ExternalSubstrate

    sub = _submitter(tmp_path)
    pool = _warm(tmp_path, pools, sub, substrate=ExternalSubstrate())
    pool.bind(lambda job, outcome: None)
    jobs = _round(sub, tasks, None, task=tasks.TwoNodes(xs=[1, 2]))
    assert len(jobs) == 4
    pool._queue_jobs(jobs, handle=None)
    pool._poll()
    tickets = _tickets(pool.root)
    assert sorted((t["node"], len(t["jobs"])) for t in tickets) == [("A", 2), ("B", 2)]


def test_follower_follows_a_moved_job(tmp_path, tasks, pools):
    """A job moved to another ticket while it is followed (a split, a move up the ladder) is followed
    into that ticket by its newest generation, and reported from there."""
    from pydra.workers.pool.substrate import ExternalSubstrate

    sub = _submitter(tmp_path)
    pool = _warm(tmp_path, pools, sub, substrate=ExternalSubstrate())
    reported = []
    pool.bind(lambda job, outcome: reported.append((job, outcome)))
    pool._queue_jobs(_round(sub, tasks, [1]), handle=None)
    pool._poll()
    (old,) = _tickets(pool.root)
    with _raw(pool.root) as raw:
        claim = raw.take("cpu", _digest(old))
        (new,) = claim.move([list(claim.ticket.jobs)], "cpu", cause="replaced")
        claim.release()
    pool._poll()  # reads the withdrawal and follows the job into the new ticket
    assert reported == []
    _settle_ticket(pool.root, "cpu", new, fault=NOT_CONTENT)
    pool._poll()
    ((_, outcome),) = reported
    assert outcome.error.fault["type"] == "Probe"


def test_judges_followed_claims_only_when_idle(tmp_path, tasks, pools):
    """A followed ticket of a class this coordinator does not start is judged (its claim tried) only
    once its settled count has not moved for ``stale_after``, at most once per ``stale_after``; while
    the claim is live it is followed, and once it can be taken the job moves to a class this
    coordinator starts."""
    from pydra.workers.pool.substrate import ExternalSubstrate

    sub = _submitter(tmp_path)
    first = _warm(
        tmp_path, pools, sub, [_class("cpu-a")], substrate=ExternalSubstrate()
    )
    first.bind(lambda job, outcome: None)
    jobs = _round(sub, tasks, [1])
    first.submit(jobs)
    _wait(lambda: len(_tickets(first.root, "cpu-a")) == 1, "the cpu-a ticket")
    first.close()
    digest = _digest(_tickets(first.root, "cpu-a")[0])
    raw = _raw(first.root)
    holder = raw.take("cpu-a", digest)  # a live claim, beaten by its thread
    try:
        second = _warm(tmp_path, pools, sub, [_class("cpu-b")], substrate=Recording())
        second.bind(lambda job, outcome: None)
        takes = []
        take = second.pool.take

        def counting(queue, digest, **kwargs):
            takes.append(queue)
            return take(queue, digest, **kwargs)

        second.pool.take = counting
        second._queue_jobs(_round(sub, tasks, [1]), handle=None)
        second._poll(now=0.0)  # tries the claim once at resume, and follows
        (followed,) = second._tickets.values()
        assert followed.foreign and len(takes) == 1
        stale = second.settings.lease.stale_after
        followed.moved, followed.judged = 100.0, 0.0
        counts = []
        for now in (101.0, 100.0 + stale, 101.0 + stale):
            second._poll(now=now)
            counts.append(len(takes))
        assert counts == [1, 2, 2]  # idle for stale_after, then not again within it
    finally:
        holder.release()
        raw.close()
    second._poll(now=100.0 + 2 * stale)
    assert len(takes) == 3
    (moved,) = _tickets(second.root, "cpu-b")
    gens = _generations(second.root, sub, jobs[0])
    assert [g["cause"] for g in gens] == ["put", "replaced"]
    assert gens[1]["ticket"] == _digest(moved)


@pytest.mark.skipif(not POSIX, reason="the worker is started with a new session")
def test_claimed_ticket_not_withdrawn(tmp_path, tasks, pools, processes):
    """A ticket of a class the resumed coordinator does not start, under a live claim (its worker is
    running the job), is followed: it is not withdrawn or moved, the job runs once in its holder's
    work directory, and the result is read from there."""
    from pydra.workers.pool.substrate import ExternalSubstrate, LocalSubstrate

    gate = tmp_path / "gate"
    gate.mkdir()
    sub = _submitter(tmp_path)
    first = _warm(
        tmp_path, pools, sub, [_class("cpu-a")], substrate=ExternalSubstrate()
    )
    first.bind(lambda job, outcome: None)
    first.submit(_round(sub, tasks, None, task=tasks.OneGate(where=str(gate))))
    _wait(lambda: len(_tickets(first.root, "cpu-a")) == 1, "the cpu-a ticket")
    first.close()
    _hand_worker(first.root, _class("cpu-a"), processes, tmp_path)
    _wait(lambda: (gate / "first").exists(), "the holder to start the job")
    second = _warm(tmp_path, pools, sub, [_class("cpu-b")], substrate=LocalSubstrate())
    import threading

    box = {}
    driver = threading.Thread(
        target=lambda: box.update(
            runner=_drive(sub, tasks.OneGate(where=str(gate)), second)
        )
    )
    driver.start()
    try:
        _wait(lambda: second._tickets, "the resumed coordinator to follow the ticket")
    finally:
        (gate / "go").touch()
        driver.join(BOUND)
    runner = box["runner"]
    ((_, result),) = runner.reported
    assert result.outputs.out == "first"  # the holder's run, not a second one
    assert _tickets(second.root, "cpu-b") == [] and second.substrate.handles == []
    (ticket,) = _tickets(second.root, "cpu-a")
    with _raw(second.root) as raw:
        outcomes = raw.outcomes("cpu-a", _digest(ticket))
        entry = ticket["jobs"][0]
        gens = raw.generations(entry["checksum"], entry["fingerprint"])
    assert [o["outcome"] for o in outcomes.values()] == ["done"]
    assert [g["cause"] for _, g in gens] == ["put"]


def test_rerun_after_collect_fresh_attempt(tmp_path, tasks, pools):
    """A job run, its ticket collected (``pydracli pool collect``), then run again: the rerun gets the
    next generation and a fresh attempt, never the first one's, so the two runs never share a work
    directory."""
    from pydra.workers.pool.pool import collect_pool

    marks = tmp_path / "marks"
    marks.mkdir()
    sub = _submitter(tmp_path)
    first = _drive(
        sub, tasks.Marks(xs=[1], where=str(marks)), _warm(tmp_path, pools, sub)
    )
    assert first.done
    (ticket,) = _tickets(tmp_path / "pool")
    # the driver sees the job done before the worker's release resolves the ticket
    collected = []

    def collect() -> bool:
        collected.append(collect_pool(tmp_path / "pool", payload_age=0)["tickets"])
        return sum(collected) == 1

    _wait(collect, "the ticket to resolve and be collected")
    assert _tickets(tmp_path / "pool") == []
    again = _drive(
        sub,
        tasks.Marks(xs=[1], where=str(marks)),
        _warm(tmp_path, pools, sub),
        rerun=True,
    )
    assert again.done and len(list(marks.iterdir())) == 2  # ran twice
    entry = ticket["jobs"][0]
    with _raw(tmp_path / "pool") as raw:
        gens = [g for _, g in raw.generations(entry["checksum"], entry["fingerprint"])]
    assert [g["cause"] for g in gens][-1] == "put"
    attempts = {g["attempt"] for g in gens}
    assert len(attempts) == len(gens) and gens[-1]["attempt"].endswith(".1")


HOLD_RELEASE = """
import os

if os.environ.get("PYDRA_TEST_HOLD_RELEASE"):
    import time
    from pathlib import Path

    from pydra.workers.pool import storage

    root = Path(os.environ["PYDRA_TEST_HOLD_RELEASE"])
    release = storage.Claim.release

    def held(self, *args, **kwargs):
        # the release of a claim whose ticket is resolved waits until the worker is told to stop
        if self.resolved():
            deadline = time.monotonic() + 120
            while not list(root.glob("workers/*/stop.json")):
                if time.monotonic() > deadline:
                    break
                time.sleep(0.05)
        return release(self, *args, **kwargs)

    storage.Claim.release = held
"""

# stopping a worker waits this long before it kills; a cap on the drain, not a time it should take
STOP_WAIT = 30.0


@pytest.fixture
def windows_stop(monkeypatch):
    """Stop workers as on Windows: `LocalSubstrate` takes its Windows path, and any signal sent to
    a process kills it at once (TerminateProcess). The signals sent are recorded by pid.
    """
    from pydra.workers.pool import substrate

    monkeypatch.setattr(substrate, "IS_WINDOWS", True)
    signals = []

    def terminate(self, sig):
        signals.append((self.pid, sig))
        os.kill(self.pid, getattr(signal, "SIGKILL", signal.SIGTERM))

    monkeypatch.setattr(subprocess.Popen, "send_signal", terminate)
    return signals


def _only_the_mark_ends(**kwargs):
    """Pool settings under which a worker exits on its stop mark only: never idle or orphaned."""
    return _settings(idle_polls=10**6, orphan_after_s=10**6, **kwargs)


def test_stop_without_signals_lets_the_release_finish(
    tmp_path, tasks, pools, monkeypatch, windows_stop
):
    """A pool closed while its worker is between a ticket's ``done`` outcome and its release lets
    the release finish, so the ticket resolves, and the worker exits on its stop mark without a
    signal."""
    from pydra.workers.pool.pool import collect_pool
    from pydra.workers.pool.substrate import LocalSubstrate

    hold = tmp_path / "hold"
    hold.mkdir()
    (hold / "sitecustomize.py").write_text(HOLD_RELEASE)
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join([str(hold), os.environ.get("PYTHONPATH", "")])
    )
    monkeypatch.setenv("PYDRA_TEST_HOLD_RELEASE", str(tmp_path / "pool"))
    marks = tmp_path / "marks"
    marks.mkdir()
    sub = _submitter(tmp_path)
    pool = _warm(
        tmp_path,
        pools,
        sub,
        substrate=LocalSubstrate(stop_wait=STOP_WAIT),
        settings=_only_the_mark_ends(),
    )
    assert _drive(sub, tasks.Marks(xs=[1], where=str(marks)), pool).done
    assert collect_pool(tmp_path / "pool", payload_age=0)["tickets"] == 1
    (handle,) = pool.substrate.handles
    assert handle.process.poll() == 0
    assert [sig for pid, sig in windows_stop if pid == handle.process.pid] == []


def test_stop_mark_drains_a_call_longer_than_the_renewal(
    tmp_path, tasks, pools, windows_stop
):
    """A worker inside a call when its pool closes drains on the stop mark as on SIGTERM: it stops
    waiting for the call after ``drain_s`` and releases its claim before ``stop_wait`` kills it,
    though its renewal interval, when its call monitor wakes, is longer than ``stop_wait``.
    """
    from pydra.workers.pool.storage import PoolRoot
    from pydra.workers.pool.substrate import LocalSubstrate

    lease = LeaseSettings(
        stale_after=3 * STOP_WAIT, renew_fraction=0.4, attribute_delay=0.0
    )
    assert lease.renew_interval > STOP_WAIT
    gate = tmp_path / "gate"
    gate.mkdir()
    sub = _submitter(tmp_path)
    pool = _warm(
        tmp_path,
        pools,
        sub,
        substrate=LocalSubstrate(stop_wait=STOP_WAIT),
        settings=_only_the_mark_ends(lease=lease, drain_s=0.5),
    )
    pool.bind(lambda job, outcome: None)
    pool.submit(_round(sub, tasks, None, task=tasks.OneGate(where=str(gate))))
    _wait(lambda: (gate / "first").exists(), "the worker to start the job")
    pool.close()  # the job never ends: only a drain releases its claim
    (handle,) = pool.substrate.handles
    assert handle.process.poll() == 0
    assert [sig for pid, sig in windows_stop if pid == handle.process.pid] == []
    with PoolRoot.open(tmp_path / "pool", lease, create=False, probe=False) as raw:
        claim = raw.claim(
            "cpu"
        )  # a claim left unreleased would be live for stale_after
        assert claim is not None
        claim.release()


def test_stop_wait_shorter_than_the_drain_is_refused(tmp_path, pools):
    """A `LocalSubstrate` whose ``stop_wait`` is shorter than a worker needs to notice its stop
    mark (``poll_s``), drain (``drain_s``) and release (`release_patience`) is refused.
    """
    from pydra.workers.pool.substrate import LocalSubstrate

    sub = _submitter(tmp_path)
    with pytest.raises(ValueError, match="stop_wait"):
        _warm(
            tmp_path,
            pools,
            sub,
            substrate=LocalSubstrate(stop_wait=1.0),
            settings=_settings(drain_s=5.0),
        )


def test_collect_sweeps_the_stop_mark_of_a_worker_that_never_started(tmp_path):
    """Stopping a worker before it started leaves its directory holding only its stop mark.
    Collect removes it once older than ``payload_age`` and than the pool's
    ``max_honoured_stale_after``, the floor that covers a worker still starting; it keeps a
    younger one and a started worker's."""
    from pydra.workers.pool.pool import collect_pool
    from pydra.workers.pool.storage import STOP_MARK, PoolRoot

    never, starting, started = "a" * 32, "e" * 32, "b" * 32
    with PoolRoot.open(tmp_path / "pool", LEASE) as raw:
        for token in (never, starting, started):
            raw.write_worker_record(token, STOP_MARK, {"at": 0})
        raw.write_worker_record(started, "ready.json", {"class": "cpu"})
    workers = tmp_path / "pool" / "workers"
    old = workers.stat().st_mtime - LEASE.max_honoured_stale_after - 1
    for token in (never, started):
        os.utime(workers / token / STOP_MARK, (old, old))
    report = collect_pool(tmp_path / "pool", payload_age=0)
    assert report["workers"] == [never]
    assert not (workers / never).exists()
    assert (workers / starting / STOP_MARK).exists()
    assert (workers / started / STOP_MARK).exists()


def test_local_substrate_needs_the_pools_drain_bound(tmp_path):
    """`LocalSubstrate` checks ``stop_wait`` against the drain bound of the settings the
    attachment carries, and refuses an attachment without them; its default ``stop_wait`` adds
    the shutdown bound to the drain bound."""
    from pydra.workers.pool.substrate import (
        Attachment,
        LocalSubstrate,
        drain_bound,
        shutdown_bound,
    )

    settings = _settings()
    with pytest.raises(ValueError, match="settings"):
        LocalSubstrate().attach(Attachment(tmp_path, tmp_path / "settings.json"))
    local = LocalSubstrate()
    local.attach(Attachment(tmp_path, tmp_path / "s.json", pool_settings=settings))
    assert local.stop_wait == drain_bound(settings) + shutdown_bound(settings)
    with pytest.raises(ValueError, match="stop_wait"):
        LocalSubstrate(stop_wait=drain_bound(settings) / 2).attach(
            Attachment(tmp_path, tmp_path / "s.json", pool_settings=settings)
        )


def test_a_settle_removes_its_job_without_scanning_the_backlog(monkeypatch):
    """`_unwait` costs the same for any number of waiting jobs: it compares no other job."""
    from pydra.workers.pool import pool as pool_module

    compared = []
    monkeypatch.setattr(
        pool_module._Job,
        "__eq__",
        lambda self, other: compared.append(1) or self is other,
    )
    monkeypatch.setattr(pool_module._Job, "__hash__", object.__hash__)
    coordinator = pool_module.WarmPool.__new__(pool_module.WarmPool)
    coordinator._waiting, coordinator._unchecked = {}, {}
    for n in (10, 10_000):
        jobs = [pool_module._Job.__new__(pool_module._Job) for _ in range(n)]
        for j in jobs:
            j.queue = "cpu"
            coordinator._enqueue(j)
        compared.clear()
        coordinator._unwait(jobs[-1])
        assert compared == [], n
        assert len(coordinator._waiting["cpu"]) == n - 1
        coordinator._waiting.clear()


@pytest.mark.parametrize("error, raised", [("corrupt", False), ("bug", True)])
def test_an_unreadable_refusing_ticket_is_logged_and_a_bug_propagates(
    monkeypatch, caplog, error, raised
):
    """`_refused` reads the ticket that refused a job: a corrupt ticket is logged and the job
    placed as new; any other exception is a bug and propagates."""
    from pydra.workers.pool import pool as pool_module
    from pydra.workers.pool.storage import CorruptTicket

    coordinator = pool_module.WarmPool.__new__(pool_module.WarmPool)

    class Storage:
        def _by_label(self, label):
            return type("Q", (), {"name": "cpu"})()

        def read_outcome(self, *args):
            return {"outcome": "withdrawn", "reason": "refused"}

        def ticket(self, queue, digest):
            if error == "corrupt":
                raise CorruptTicket("not the ticket its name digests")
            raise KeyError("a bug")

    coordinator.pool = Storage()
    newest = (1, {"queue": "q", "ticket": "t" * 64, "attempt": "a"})
    if raised:
        with pytest.raises(KeyError):
            coordinator._refused(("c" * 64, "f" * 64), newest)
    else:
        assert coordinator._refused(("c" * 64, "f" * 64), newest) is None
        assert "cannot be read" in caplog.text


def _without_the_run_cache(tmp_path, tasks, pools, store):
    """Run `ForgetThenMany` on a pool over ``store`` through ``Submitter(worker=pool)``: its first
    pool job removes this host's user run cache once the outer job has started, so the later pool
    jobs run where it is absent, as on a worker of another host."""
    from types import SimpleNamespace

    from pydra.utils.general import default_run_cache_root

    pool = _warm(tmp_path, pools, SimpleNamespace(store=store))
    with Submitter(worker=pool) as run:
        task = tasks.ForgetThenMany(where=str(default_run_cache_root()), xs=[1, 2, 3])
        result = run(task, raise_errors=True)
    assert result.outputs.out == [1, 2, 3]
    assert not default_run_cache_root().exists()
    return run


def test_jobs_of_a_submitter_on_a_pool_need_no_user_cache(tmp_path, tasks, pools):
    """A `Submitter` given a pool over a private store and no ``cache_root`` roots its cache at the
    store, so its pool jobs keep their run files where every worker reaches, never in the user cache
    of the submitting host."""
    store = _submitter(tmp_path).store
    run = _without_the_run_cache(tmp_path, tasks, pools, store)
    assert run.cache_root == Path(store.path).resolve()


@pytest.mark.skipif(not POSIX, reason="a shared root is PlatformUnsupported on Windows")
def test_jobs_on_a_shared_store_pool_need_no_user_cache(tmp_path, tasks, pools):
    """On a pool over a shared store, whose root holds no run files, a job with a work directory
    writes nothing in the submitter's cache root, the user run cache of the submitting host.
    """
    from pydra.engine.portable.store import PortableStore

    store = PortableStore(
        tmp_path / "shared",
        trust="shared",
        work_dir=lambda c, f, a: tmp_path / "work" / f"{c}-{a}",
    )
    _without_the_run_cache(tmp_path, tasks, pools, store)


@pytest.mark.parametrize("by_reference", [False, True])
def test_a_content_faults_errored_result_carries_its_fault(
    tmp_path, tasks, pools, by_reference
):
    """The errored result the pool reports for a content fault carries the fault record the
    worker classified (``Result.fault``), as reported or by reference."""
    from pydra.workers.pool.faults import FaultRecord

    sub = _submitter(tmp_path)
    pool = _warm(tmp_path, pools, sub, by_reference=by_reference)
    runner = _drive(sub, tasks.Fails(xs=[1]), pool, check=False)
    ((_, outcome),) = runner.reported
    assert outcome.errored and isinstance(outcome.fault, FaultRecord)
    assert (outcome.fault.kind, outcome.fault.type) == ("content", "RuntimeError")
    assert "always fails" in outcome.fault.message


# -- the follower's waits ----------------------------------------------------------------------


class _FakeWake(threading.Event):
    """The follower's wake event on a fake clock: a wait takes its seconds at once, running each
    event due meanwhile, and ends early when one sets it. `stop` is set once ``until`` is past.
    """

    def __init__(self, pool, monkeypatch, until, events=()):
        from types import SimpleNamespace

        from pydra.workers.pool import pool as pool_module

        super().__init__()
        self.now, self.until, self.stop = 0.0, until, pool._stop
        self.events = sorted(events, key=lambda e: e[0])
        self.waits: list[float] = []
        clock = SimpleNamespace(monotonic=lambda: self.now, time=lambda: self.now)
        monkeypatch.setattr(pool_module, "time", clock)
        pool._wake = self

    def wait(self, timeout=None):
        self.waits.append(timeout)
        end = self.now + timeout
        while self.events and self.events[0][0] <= end and not self.is_set():
            self.now, event = self.events.pop(0)
            event()
        if not self.is_set():
            self.now = end
        if self.now >= self.until:
            self.stop.set()
        return self.is_set()


def _polling_pool(tmp_path, pools, sub, substrate=None, **kwargs):
    from pydra.workers.pool.substrate import ExternalSubstrate

    kwargs.setdefault("settings", _settings(poll_s=30.0))
    pool = _warm(
        tmp_path, pools, sub, substrate=substrate or ExternalSubstrate(), **kwargs
    )
    pool._ensure_thread = lambda: None  # the test runs the follower itself
    return pool


def _settle_open(pool):
    """Settle every ticket still followed, as workers would"""
    for t in list(pool._tickets.values()):
        _settle_ticket(pool.root, t.queue, t.digest, fault=NOT_CONTENT)


def _jobs(ticket):
    return [j.job for j in ticket.jobs.values()]


def _settle_one(pool):
    """Settle the first open job of the oldest ticket still followed, as its worker would"""
    t = next(iter(pool._tickets.values()))
    with _raw(pool.root) as raw:
        claim = raw.take(t.queue, t.digest)
        entry = claim.open_jobs()[0]
        attempt = claim.current(entry)[1]["attempt"]
        claim.outcome(entry, attempt, "failed", fault=NOT_CONTENT)
        claim.release()


def test_a_finished_call_is_read_without_a_full_poll_interval(
    tmp_path, tasks, pools, monkeypatch
):
    """One job done 1 s after its ticket is reported 1.75 s after it, at ``poll_s`` 30: the
    waits after a ticket double from ``first_poll_s``."""
    sub = _submitter(tmp_path)
    pool = _polling_pool(tmp_path, pools, sub)
    reported = []
    pool.bind(lambda job, outcome: reported.append(wake.now))
    pool.submit(_round(sub, tasks, [1]))
    wake = _FakeWake(pool, monkeypatch, 30.0, [(1.0, lambda: _settle_open(pool))])
    pool._follow_loop()
    assert wake.waits[:3] == [0.25, 0.5, 1.0]
    assert reported == [1.75]


def _costing(wake, seconds, call):
    """``call``, taking ``seconds`` of the fake clock"""

    def costing(*args, **kwargs):
        wake.now += seconds
        return call(*args, **kwargs)

    return costing


@pytest.mark.parametrize("listing", ["settled", "claimed", "fenced"])
@pytest.mark.parametrize(
    "cost, waits",
    [
        (0.125, [2.5, 2.5, 2.5, 2.5, 4.0, 8.0]),  # the backoff, once past the bound
        (4.0, [30.0, 30.0]),  # never past poll_s
    ],
)
def test_a_wait_is_at_least_a_multiple_of_what_the_last_poll_listed(
    tmp_path, tasks, pools, monkeypatch, listing, cost, waits
):
    """The waits after a ticket start at ``poll_cost_factor`` times the seconds the last poll spent
    listing marks, claims or epochs; the seconds it spent writing the ticket do not count.
    """
    sub = _submitter(tmp_path)
    settings = _settings(poll_s=30.0, poll_cost_factor=20.0)
    pool = _polling_pool(tmp_path, pools, sub, settings=settings)
    pool._queue_jobs(_round(sub, tasks, [1]), handle=None)
    wake = _FakeWake(pool, monkeypatch, 60.0)
    pool.pool.put = _costing(wake, 9.0, pool.pool.put)
    setattr(pool.pool, listing, _costing(wake, cost, getattr(pool.pool, listing)))
    pool._follow_loop()
    assert wake.waits[: len(waits)] == waits


def test_a_submission_does_not_bring_the_listings_forward(
    tmp_path, tasks, pools, monkeypatch
):
    """A job submitted before the last poll's cost allows another listing is written, and its worker
    asked for, at once; the marks and claims are listed when the bound is reached."""
    sub = _submitter(tmp_path)
    starts, puts, listed = [], [], []

    class Starts(Recording):
        def start(self, cls, n):
            starts.append(wake.now)
            return []

    settings = _settings(poll_s=30.0, poll_cost_factor=20.0)
    pool = _polling_pool(tmp_path, pools, sub, Starts(), settings=settings)
    pool.bind(lambda job, outcome: None)
    pool._follow_key("cpu", "0" * 64, ("c", "f"), None)
    first, second = _round(sub, tasks, [1, 2])
    events = [
        (3.0, lambda: pool.submit([first])),
        (4.0, lambda: pool.submit([second])),
    ]
    wake = _FakeWake(pool, monkeypatch, 25.0, events)

    def timed(record, call):
        def timing(*args, **kwargs):
            record.append(wake.now)
            return call(*args, **kwargs)

        return timing

    pool.pool.put = timed(puts, pool.pool.put)
    pool.pool.settled = timed(listed, _costing(wake, 0.5, pool.pool.settled))
    pool._follow_loop()
    assert puts == [3.0, 4.0]
    assert starts == [0.5, 3.0, 4.0]
    # each listing ends 0.5 s after it began, and the next waits 20 x 0.5 s
    assert listed == [0.0, 10.5, 21.0]


def test_submissions_a_full_queue_cannot_take_use_up_no_short_wait(
    tmp_path, tasks, pools, monkeypatch
):
    """Submissions that write nothing leave the next listing when it was due: a job settled soon
    after them is read soon."""
    sub = _submitter(tmp_path)
    settings = _settings(poll_s=30.0, max_queued_jobs=1)
    pool = _polling_pool(tmp_path, pools, sub, settings=settings)
    reported = []
    pool.bind(lambda job, outcome: reported.append(wake.now))
    jobs = _round(sub, tasks, list(range(9)))
    pool.submit([jobs.pop()])
    events = [(n / 8, lambda: pool.submit([jobs.pop()])) for n in range(1, 9)]
    events.append((3.0, lambda: _settle_open(pool)))
    wake = _FakeWake(pool, monkeypatch, 4.0, events)
    pool._follow_loop()
    assert jobs == [] and reported == [3.75]


def test_submissions_without_a_pause_do_not_put_off_the_listings(
    tmp_path, tasks, pools, monkeypatch
):
    """With a submission always waiting when a poll ends, the queues are still listed once the
    first wait has passed."""
    sub = _submitter(tmp_path)
    pool = _polling_pool(tmp_path, pools, sub)
    pool.bind(lambda job, outcome: None)
    listed = []
    settled = pool.pool.settled

    def recording(queue):
        listed.append(wake.now)
        return settled(queue)

    jobs = _round(sub, tasks, list(range(17)))
    pool.submit([jobs.pop()])
    events = [(n / 8, lambda: pool.submit([jobs.pop()])) for n in range(1, 17)]
    wake = _FakeWake(pool, monkeypatch, 2.0, events)
    pool.pool.put = _costing(wake, 0.125, pool.pool.put)
    pool.pool.settled = recording
    pool._follow_loop()
    assert jobs == []
    assert max(b - a for a, b in zip(listed, listed[1:])) <= 0.375


def test_the_bound_never_puts_the_listings_off_past_poll_s(
    tmp_path, tasks, pools, monkeypatch
):
    """Submissions scale the workers and so put off the poll due every ``poll_s``, but not the
    listings, however long the last ones took."""
    sub = _submitter(tmp_path)
    settings = _settings(poll_s=30.0, poll_cost_factor=20.0)
    pool = _polling_pool(tmp_path, pools, sub, settings=settings)
    pool.bind(lambda job, outcome: None)
    pool._follow_key("cpu", "0" * 64, ("c", "f"), None)
    jobs = _round(sub, tasks, list(range(8)))
    events = [(10.0 * n, lambda: pool.submit([jobs.pop()])) for n in range(1, 9)]
    wake = _FakeWake(pool, monkeypatch, 90.0, events)
    listed = []
    settled = _costing(wake, 4.0, pool.pool.settled)

    def recording(queue):
        listed.append(wake.now)
        return settled(queue)

    pool.pool.settled = recording
    pool._follow_loop()
    assert listed == [0.0, 34.0, 68.0]


@pytest.mark.parametrize(
    "part, waits",
    [
        ("record", [0.25, 0.5, 1.0, 0.25, 0.5, 1.0, 2.0]),
        ("listing", [0.25, 0.5, 1.0, 2.5, 0.5, 1.0]),
    ],
)
def test_listing_a_tickets_outcomes_lengthens_the_wait_and_reading_one_does_not(
    tmp_path, tasks, pools, monkeypatch, part, waits
):
    """An outcome is read once, however far apart the polls are; its ticket's outcomes are listed
    again each time one more is there."""
    from pydra.workers.pool import storage

    sub = _submitter(tmp_path)
    settings = _settings(poll_s=30.0, poll_cost_factor=20.0)
    pool = _polling_pool(
        tmp_path, pools, sub, settings=settings, classes=[_class(quantum_jobs=1)]
    )
    pool.bind(lambda job, outcome: None)
    pool._queue_jobs(_round(sub, tasks, [1, 2]), handle=None)
    wake = _FakeWake(pool, monkeypatch, 5.0, [(1.0, lambda: _settle_one(pool))])
    if part == "record":
        monkeypatch.setattr(
            storage,
            "_outcome_or_fault",
            _costing(wake, 0.125, storage._outcome_or_fault),
        )
    else:
        child, outcome = storage._child, pool.pool.queue("cpu").outcome

        def opened(d, name):
            wake.now += 0.125 if d is outcome else 0
            return child(d, name)

        monkeypatch.setattr(storage, "_child", opened)
    pool._follow_loop()
    # the poll after the third wait reads the outcome, which restarts the waits
    assert wake.waits[: len(waits)] == waits


def test_many_tickets_settling_jobs_at_once_do_not_keep_the_follower_listing(
    tmp_path, tasks, pools, monkeypatch
):
    """100 tickets that each settle a job a second, at 5 ms a listing: each poll lists the marks,
    the claims once and every ticket's outcomes, and the next waits 20 times as long."""
    settings = _settings(poll_s=30.0, poll_cost_factor=20.0)
    pool = _polling_pool(tmp_path, pools, _submitter(tmp_path), settings=settings)
    pool.bind(lambda job, outcome: None)
    digests = [f"{n:064x}" for n in range(100)]
    for digest in digests:
        pool._follow_key("cpu", digest, ("c", "f"), None)
    wake = _FakeWake(pool, monkeypatch, 60.0)
    listings = []

    def listing():
        listings.append(wake.now)
        wake.now += 0.005

    def settled(queue):
        listing()
        return {digest: int(wake.now) for digest in digests}

    def outcomes(queue, digest, *, expect, costing, **kwargs):
        with costing():
            listing()
        return {f"{n}.json": {} for n in range(expect)}

    pool.pool.settled, pool.pool.outcomes = settled, outcomes
    pool._follow_loop()
    assert len(listings) <= 7 * 101  # 5,990 with only the marks and claims costed
    assert 0.005 * len(listings) < wake.now / 15


@pytest.mark.parametrize("fails", ["settled", "claimed", "worker_record", "newest"])
def test_an_outcome_read_is_reported_whatever_fails_after_it(
    tmp_path, tasks, pools, monkeypatch, fails
):
    """A storage error after an outcome was read (listing the next queue's marks or claims, reading
    a worker's ready mark, reading the ticket's next job) loses no outcome: each job is reported
    once."""
    sub = _submitter(tmp_path)
    classes = [_class("cpu"), _class("other")]
    pool = _polling_pool(tmp_path, pools, sub, Pending(), classes=classes)
    reported, read, failed = [], [], []
    pool.bind(lambda job, outcome: reported.append(job))
    jobs = _round(sub, tasks, [1, 2])
    pool._queue_jobs(jobs, handle=None)
    pool._write()  # one ticket on cpu; the queue polled after it has a ticket too
    pool._follow_key("other", "0" * 64, ("c", "f"), None)
    verdict, call = pool._verdict, getattr(pool.pool, fails)

    def judged(*args):
        read.append(args)
        return verdict(*args)

    def failing(*args):
        if read and not failed:
            failed.append(args)
            raise OSError(errno.EIO, "Input/output error")
        return call(*args)

    pool._verdict = judged
    setattr(pool.pool, fails, failing)
    settle = (29.0, lambda: _settle_ticket(pool.root, "cpu", digest, fault=NOT_CONTENT))
    [digest] = [d for q, d in pool._tickets if q == "cpu"]
    wake = _FakeWake(pool, monkeypatch, 90.0, [settle])
    pool._follow_loop()
    assert failed
    assert sorted(map(id, reported)) == sorted(map(id, jobs))


def _named(events, event):
    """The messages logged as ``event``"""
    return [r.getMessage() for r in events.named(event)]


class Leaving(Pending):
    """Workers that are ready once live; `leave` ends those of one class."""

    def __init__(self, now):
        super().__init__()
        self.now, self.started = now, []

    def start(self, cls, n):
        self.started.append((cls.name, self.now()))
        handles = super().start(cls, n)
        for h in handles:
            self.pool.pool.write_worker_record(
                h.token, "ready.json", {"class": cls.name}
            )
        return handles

    def leave(self, name):
        self.handles[:] = [h for h in self.handles if h.worker_class != name]


READERS = [
    "settled",
    "claimed",
    "holds",
    "outcomes",
    "outcome file",
    "outcome file absent",
    "newest",
    "newest unknown",
    "moved queue",
    "refused ticket",
    "ready worker",
    "left worker",
]


@pytest.mark.parametrize("until", [None, 400.0], ids=["once", "lasting"])
@pytest.mark.parametrize("reader", READERS)
def test_a_read_that_fails_holds_up_nothing_else(
    tmp_path, tasks, pools, monkeypatch, reader, until
):
    """One item that a poll's reader cannot read, once or for 400 s, leaves the others on time: the
    jobs reported, a later job written, its worker started. The item's own job is reported once it
    can be read, and an error that lasts is logged again, at most every ``stale_after``.
    """
    from pydra.workers.pool import storage

    sub = _submitter(tmp_path)
    workers = Leaving(lambda: wake.now)
    classes = [_class("cpu", quantum_jobs=5), _class("other", quantum_jobs=1)]
    pool = _polling_pool(tmp_path, pools, sub, workers, classes=classes)
    workers.pool = pool
    reported, failures, logged = {}, [], []
    pool.bind(lambda job, outcome: reported.setdefault(job, []).append(wake.now))
    *jobs, elsewhere, later = _round(sub, tasks, list(range(7)))
    pool._queue_jobs([elsewhere], handle=None)
    [j] = pool._unchecked
    j.queue = "other"
    pool._queue_jobs(jobs, handle=None)
    pool._write()
    [apart] = [t for t in pool._tickets.values() if t.queue == "other"]
    [ticket] = [t for t in pool._tickets.values() if t.queue == "cpu"]
    held = "0" * 64
    pool.pool.hold("other", pool.epoch, held)
    pool._held[("other", held)] = "held"
    one = jobs[1]
    key = next(k for k, j in ticket.jobs.items() if j.job is one)
    name = storage._outcome_name(key, pool.pool.newest(*key)[1]["attempt"])

    # claims are looked for before the jobs settle, at 1.0
    since = -1.0 if reader == "claimed" else 1.0

    def failing(owner, attr, matches, absent=False):
        call = getattr(owner, attr)

        def read(*args, **kwargs):
            due = wake.now < until if until else not failures
            if wake.now > since and due and matches(*args):
                failures.append(wake.now)
                if absent:
                    return None
                raise OSError(errno.EIO, "no")
            return call(*args, **kwargs)

        monkeypatch.setattr(owner, attr, read)

    def of_other(token, record):
        return token in {
            h.token for h in pool._started.values() if h.worker_class == "other"
        }

    late = one
    if reader in ("settled", "claimed", "holds"):
        failing(pool.pool, reader, lambda queue, *a: queue == "other")
        if reader == "settled" or (reader == "claimed" and until):
            late = elsewhere
        else:
            late = None
    elif reader == "outcomes":
        failing(pool.pool, reader, lambda queue, digest: digest == apart.digest)
        late = elsewhere
    elif reader.startswith("outcome file"):
        failing(storage, "_read", lambda d, n: n == name, "absent" in reader)
    elif reader.startswith("newest"):
        failing(pool.pool, "newest", lambda *k: k == key, "unknown" in reader)
    elif reader == "moved queue":
        label = "f" * 64
        failing(pool.pool, "_by_label", lambda q: q == label, absent=True)
    elif reader == "refused ticket":
        failing(pool.pool, "ticket", lambda queue, digest: digest == ticket.digest)
    else:
        failing(pool.pool, "worker_record", of_other)
        late = None

    def settle():
        with _raw(pool.root) as raw:
            # claims are listed for a ticket with an open job: its job settles once they can be
            for t in [ticket] if reader == "claimed" and until else [ticket, apart]:
                claim = raw.take(t.queue, t.digest)
                for entry in claim.open_jobs():
                    if reader == "refused ticket" and entry.key == key:
                        claim.withdraw(entry, "refused")
                        continue
                    attempt = claim.current(entry)[1]["attempt"]
                    claim.outcome(entry, attempt, "failed", fault=NOT_CONTENT)
                claim.release()
        if reader == "moved queue":
            moved_newest()

    def moved_newest():
        """``one``'s newest generation names an unreadable queue until its label can be read"""
        newest = pool.pool.newest

        def read(*k, **kwargs):
            found = newest(*k, **kwargs)
            if k == key and (wake.now < until if until else not failures):
                return found[0], {**found[1], "queue": label, "ticket": held}
            return found

        monkeypatch.setattr(pool.pool, "newest", read)

    class Logged(_Events):
        def emit(self, record):
            if getattr(record, "event", None) == "poll_failed":
                logged.append(wake.now)

    events = [
        (1.0, settle),
        (2.0, lambda: workers.leave("other" if reader == "left worker" else "cpu")),
        (3.0, lambda: pool.pool.release_holds("other", held)),
        (32.0, lambda: workers.leave("cpu")),
        (70.0, lambda: pool.submit([later])),
        (71.0, lambda: _settle_open_of(pool, later)),
        # a refused job moves up to ``other`` once its ticket is read
        ((until or 0.0) + 2.75, lambda: _settle_open_of(pool, late, "other")),
        ((until or 0.0) + 31.0, lambda: _settle_open_of(pool, late, "other")),
    ]
    wake = _FakeWake(pool, monkeypatch, 450.0, events)
    with Logged():
        pool._follow_loop()
    assert failures
    on_time = [job for job in (*jobs, elsewhere) if job is not late]
    assert {job: reported.get(job) for job in on_time} == {
        job: [1.75] for job in on_time
    }
    assert reported[later] == [71.75]
    assert [at for name, at in workers.started if name == "cpu" and 32.0 < at <= 70.0]
    if late is not None:
        [at] = reported[late]
        assert at <= (until + 35.0 if until else 4.0)
    assert pool._tickets == {} and pool._held == {}
    if until:
        gaps = [b - a for a, b in zip(logged, logged[1:])]
        assert len(logged) > 5 and min(gaps) >= LEASE.stale_after
    else:
        assert len(logged) <= 1


def _settle_open_of(pool, job, queue="cpu"):
    """Settle the ticket of ``queue`` that ``job`` is in, if any, as a worker would"""
    for t in list(pool._tickets.values()):
        if t.queue == queue and job in _jobs(t):
            _settle_ticket(pool.root, t.queue, t.digest, fault=NOT_CONTENT)


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"{",
        b"[]",
        b"{}",
        b'{"outcome": "unheard-of", "format": "pool-outcome@2"}',
        b'{"outcome": "failed", "fault": "text"}',
    ],
)
def test_a_malformed_outcome_record_fails_its_job(tmp_path, tasks, pools, content):
    """A file that is still not an outcome record at a second poll fails its job, once, naming the
    file; the ticket's other job is reported at the first. The job submitted again gets a new
    ticket."""
    from pydra.workers.pool.storage import _outcome_name

    sub = _submitter(tmp_path)
    pool = _polling_pool(tmp_path, pools, sub)
    reported = []
    pool.bind(lambda job, outcome: reported.append((job, outcome)))
    jobs = _round(sub, tasks, [1, 2])
    pool._queue_jobs(jobs, handle=None)
    pool._poll()
    [t] = pool._tickets.values()
    _settle_ticket(pool.root, t.queue, t.digest, fault=NOT_CONTENT)
    [key] = [k for k, j in t.jobs.items() if j.job is jobs[0]]
    name = _outcome_name(key, pool.pool.newest(*key)[1]["attempt"])
    [record] = pool.root.glob(f"queues/*/outcome/{t.digest}/{name}")
    record.chmod(0o600)
    record.write_bytes(content)
    pool._poll()
    assert [job for job, _ in reported] == jobs[1:]
    pool._poll()
    pool._poll()
    assert [job for job, _ in reported] == [jobs[1], jobs[0]]
    _, outcome = reported[1]
    assert isinstance(outcome, Failed) and f"{record} " in str(outcome.error)
    assert "resubmit the job" in str(outcome.error)
    unknown = "'unheard-of' in format 'pool-outcome@2'" in str(outcome.error)
    assert unknown == (b"unheard-of" in content)

    pool._queue_jobs([jobs[0]], handle=None)
    pool._poll()
    [again] = pool._tickets.values()
    assert again.digest != t.digest
    _settle_open(pool)
    pool._poll()
    assert reported[2][1].error.fault["type"] == "Probe"


def test_a_fault_that_is_not_a_fault_record_fails_its_job(
    tmp_path, tasks, pools, monkeypatch
):
    """A content failure whose fault has a field unknown here is reported as the pool's failure."""
    from types import SimpleNamespace

    sub = _submitter(tmp_path)
    pool = _polling_pool(tmp_path, pools, sub)
    reported = []
    pool.bind(lambda job, outcome: reported.append(outcome))
    errored = SimpleNamespace(errored=True, fault=None)
    monkeypatch.setattr(pool, "_result", lambda *a, **k: errored)
    pool._queue_jobs(_round(sub, tasks, [1]), handle=None)
    pool._poll()
    [t] = pool._tickets.values()
    fault = {"kind": "content", "type": "Probe", "more": 1}
    _settle_ticket(pool.root, t.queue, t.digest, fault=fault)
    pool._poll()
    [outcome] = reported
    assert isinstance(outcome, Failed) and outcome.error.fault["type"] == "Probe"


def test_an_outcome_record_that_parses_when_read_again_is_the_outcome(
    tmp_path, tasks, pools, monkeypatch
):
    from pydra.workers.pool import storage

    sub = _submitter(tmp_path)
    pool = _polling_pool(tmp_path, pools, sub)
    reported, read = [], []
    pool.bind(lambda job, outcome: reported.append(outcome))
    pool._queue_jobs(_round(sub, tasks, [1]), handle=None)
    pool._poll()
    _settle_open(pool)
    read_file = storage._read

    def torn_once(d, name):
        read.append(name)
        torn = name.endswith(".json") and read.count(name) == 1
        return b"{" if torn else read_file(d, name)

    monkeypatch.setattr(storage, "_read", torn_once)
    pool._poll()
    assert reported == []
    pool._poll()
    [outcome] = reported
    assert outcome.error.fault["type"] == "Probe"


def test_an_error_that_comes_back_after_a_good_read_is_logged_again(
    tmp_path, tasks, pools
):
    pool = _polling_pool(tmp_path, pools, _submitter(tmp_path))
    with _Events() as events:
        for error in (OSError("no"), OSError("no"), None, OSError("no")):
            with pool._retrying("a queue"):
                if error is not None:
                    raise error
    assert len(_named(events, "poll_failed")) == 2


MALFORMED = [b"{", b'{"outcome": "unheard-of", "format": "pool-outcome@2"}']


@pytest.mark.parametrize("content", MALFORMED, ids=["torn", "unknown"])
def test_a_malformed_record_is_final_for_the_worker_too(
    tmp_path, tasks, pools, content
):
    """The worker that takes a ticket does not run again a job whose outcome file is malformed, as
    the coordinator fails that job: the ticket is resolved."""
    sub = _submitter(tmp_path)
    pool = _polling_pool(tmp_path, pools, sub)
    pool._queue_jobs(_round(sub, tasks, [1]), handle=None)
    pool._write()
    _malform(pool, content)
    [t] = pool._tickets.values()
    with _raw(pool.root) as raw:
        assert raw.take(t.queue, t.digest) is None


def _malform(pool, content):
    """Settle the one job of the one open ticket with ``content`` as its outcome record, before the
    ticket is resolved"""
    [t] = pool._tickets.values()
    with _raw(pool.root) as raw:
        claim = raw.take(t.queue, t.digest)
        [entry] = claim.open_jobs()
        attempt = claim.current(entry)[1]["attempt"]
        claim.outcome(entry, attempt, "failed", fault=NOT_CONTENT)
        [record] = pool.root.glob(f"queues/*/outcome/{t.digest}/*.json")
        record.chmod(0o600)
        record.write_bytes(content)
        claim.release()


def test_an_outcome_a_worker_reads_torn_is_read_again(
    tmp_path, tasks, pools, monkeypatch
):
    """An ``expired`` record is not taken for a final one when its first read is torn."""
    from pydra.workers.pool import storage

    sub = _submitter(tmp_path)
    pool = _polling_pool(tmp_path, pools, sub)
    pool._queue_jobs(_round(sub, tasks, [1]), handle=None)
    pool._write()
    [t] = pool._tickets.values()
    _settle_ticket(pool.root, t.queue, t.digest, kind="expired")
    read_file, read = storage._read, []

    def torn_once(d, name):
        read.append(name)
        torn = name.endswith(".json") and "-" in name and read.count(name) == 1
        return b"{" if torn else read_file(d, name)

    monkeypatch.setattr(storage, "_read", torn_once)
    [key] = t.jobs
    assert pool.pool.follow(*key) == t.digest


@pytest.mark.parametrize("content", MALFORMED, ids=["torn", "unknown"])
def test_a_worker_runs_a_job_submitted_again_after_a_malformed_outcome(
    tmp_path, tasks, pools, processes, content
):
    """The old ticket, its outcome malformed before a worker resolved it, keeps no worker from the
    ticket of the job submitted again, nor from another job's."""
    sub = _submitter(tmp_path)
    pool = _polling_pool(tmp_path, pools, sub, classes=[_class(quantum_jobs=1)])
    reported = []
    pool.bind(lambda job, outcome: reported.append((job, outcome)))
    again, other = _round(sub, tasks, [1, 2])
    pool._queue_jobs([again], handle=None)
    pool._write()
    _malform(pool, content)
    pool._poll()
    pool._poll()
    assert [job for job, _ in reported] == [again]
    reported.clear()
    pool._queue_jobs([again, other], handle=None)
    pool._write()
    _hand_worker(pool.root, _class(quantum_jobs=1), processes, tmp_path)

    def both():
        pool._poll()
        return len(reported) == 2

    _wait(both, "both jobs", bound=40.0)
    assert {job for job, _ in reported} == {again, other}
    assert not any(isinstance(outcome, Failed) for _, outcome in reported)


def test_a_fault_in_reading_a_job_fails_it(tmp_path, tasks, pools, monkeypatch):
    """An error that is not of the storage would come back at every poll: the job is reported
    ``Failed`` with it, once, and the ticket's other job as usual."""
    sub = _submitter(tmp_path)
    pool = _polling_pool(tmp_path, pools, sub)
    reported = []
    pool.bind(lambda job, outcome: reported.append((job, outcome)))
    jobs = _round(sub, tasks, [1, 2])
    pool._queue_jobs(jobs, handle=None)
    pool._write()
    _settle_open(pool)
    verdict = pool._verdict

    def faulty(t, outcome, attempt, j):
        if j.job is jobs[0]:
            raise TypeError("a fault")
        return verdict(t, outcome, attempt, j)

    monkeypatch.setattr(pool, "_verdict", faulty)
    pool._poll()
    pool._poll()
    assert [job for job, _ in reported] == jobs
    assert isinstance(reported[0][1].error, TypeError)
    assert pool._tickets == {} and pool._open == {}


def test_no_worker_is_started_while_a_departed_ones_record_is_unreadable(
    tmp_path, tasks, pools, monkeypatch
):
    """Workers that leave at once, their records unreadable for an hour: the class starts no other
    until the first's can be read, then goes on as after any failed start."""
    sub = _submitter(tmp_path)
    substrate = NeverStarts()
    started = []
    start = substrate.start

    def recording(cls, n):
        started.append(wake.now)
        return start(cls, n)

    substrate.start = recording
    pool = _polling_pool(tmp_path, pools, sub, substrate)
    pool.bind(lambda job, outcome: None)
    pool._queue_jobs(_round(sub, tasks, [1]), handle=None)
    wake = _FakeWake(pool, monkeypatch, 3700.0)
    worker_record = pool.pool.worker_record

    def failing(*args):
        if wake.now < 3600.0:
            raise OSError(errno.EIO, "no")
        return worker_record(*args)

    pool.pool.worker_record = failing
    with _Events() as events:
        pool._follow_loop()
    assert started == [0.0, 3630.0]
    assert len(_named(events, "poll_failed")) > 1


def test_an_unreadable_ticket_does_not_hide_a_broken_class(
    tmp_path, tasks, pools, monkeypatch
):
    """A settled ticket whose outcomes cannot be read is no progress: with the workers' listing
    failing too, the class breaks and its jobs are held."""
    sub = _submitter(tmp_path)
    substrate = Recording()
    pool = _polling_pool(tmp_path, pools, sub, substrate)
    reported = []
    pool.bind(lambda job, outcome: reported.append((wake.now, outcome)))
    pool._queue_jobs(_round(sub, tasks, [1]), handle=None)
    pool._write()
    _settle_open(pool)

    def failing(*args, **kwargs):
        raise OSError(errno.EIO, "no")

    substrate.live = pool.pool.outcomes = failing
    wake = _FakeWake(pool, monkeypatch, 400.0)
    pool._follow_loop()
    [(at, outcome)] = reported
    assert at == 180.0 and outcome.held and "is broken" in outcome.reason


def test_a_ticket_with_an_outcome_missing_is_logged_once_it_lasts(
    tmp_path, tasks, pools, monkeypatch
):
    """An outcome file removed by hand never comes back: the wait is logged, but not at once."""
    sub = _submitter(tmp_path)
    pool = _polling_pool(tmp_path, pools, sub)
    pool.bind(lambda job, outcome: None)
    pool._queue_jobs(_round(sub, tasks, [1]), handle=None)
    pool._write()
    _settle_open(pool)
    [record] = pool.root.glob("queues/*/outcome/*/*.json")
    record.unlink()
    wake = _FakeWake(pool, monkeypatch, 3.0)
    with _Events() as events:
        pool._follow_loop()
        assert _named(events, "poll_failed") == []
        pool._stop.clear()
        wake.until = 60.0
        pool._follow_loop()
    assert _named(events, "poll_failed")


def test_a_ticket_whose_move_fails_is_moved_at_a_later_poll(
    tmp_path, tasks, pools, monkeypatch
):
    """A resumed job whose ticket cannot be taken for a storage error is checked again, not lost"""
    sub = _submitter(tmp_path)
    first = _polling_pool(tmp_path, pools, sub, classes=[_class("cpu-a")])
    first.bind(lambda job, outcome: None)
    first._queue_jobs(_round(sub, tasks, [1]), handle=None)
    first._write()
    first.close()
    second = _polling_pool(tmp_path, pools, sub, Recording(), classes=[_class("cpu-b")])
    reported, failed = [], []
    second.bind(lambda job, outcome: reported.append(job))
    jobs = _round(sub, tasks, [1])
    take = second.pool.take

    def failing(*args, **kwargs):
        if not failed:
            failed.append(args)
            raise OSError(errno.EIO, "Input/output error")
        return take(*args, **kwargs)

    second.pool.take = failing
    second._queue_jobs(jobs, handle=None)
    wake = _FakeWake(second, monkeypatch, 90.0, [(40.0, lambda: _settle_open(second))])
    second._follow_loop()
    assert failed and wake.events == []
    assert reported == jobs


def test_dependent_calls_each_restart_the_short_waits(
    tmp_path, tasks, pools, monkeypatch
):
    """A chain of 1 s calls, each submitted when the one before it is reported, waits no full
    interval at any step."""
    sub = _submitter(tmp_path)
    pool = _polling_pool(tmp_path, pools, sub)
    chain = _round(sub, tasks, [1, 2, 3, 4])
    reported = []

    def report(job, outcome):
        reported.append(wake.now)
        if chain:
            pool.submit([chain.pop(0)])
            wake.events.append((wake.now + 1.0, lambda: _settle_open(pool)))

    pool.bind(report)
    pool.submit([chain.pop(0)])
    wake = _FakeWake(pool, monkeypatch, 60.0, [(1.0, lambda: _settle_open(pool))])
    pool._follow_loop()
    assert reported == [1.75, 3.5, 5.25, 7.0]


def test_a_settled_ticket_restarts_the_short_waits(tmp_path, tasks, pools, monkeypatch):
    """While other tickets run, an outcome read restarts the waits at ``first_poll_s``"""
    sub = _submitter(tmp_path)
    pool = _polling_pool(tmp_path, pools, sub, classes=[_class(quantum_jobs=1)])
    pool.bind(lambda job, outcome: None)
    pool.submit(_round(sub, tasks, [1, 2]))

    def settle_one():
        t = next(iter(pool._tickets.values()))
        _settle_ticket(pool.root, t.queue, t.digest, fault=NOT_CONTENT)

    wake = _FakeWake(pool, monkeypatch, 14.0, [(5.0, settle_one)])
    pool._follow_loop()
    assert wake.waits == [0.25, 0.5, 1.0, 2.0, 4.0, 0.25, 0.5, 1.0, 2.0, 4.0]


def test_a_ticket_seen_claimed_restarts_the_short_waits(
    tmp_path, tasks, pools, monkeypatch
):
    """An idle worker claims a ticket 28 s after it was written and runs it for 3 s: the poll that
    first sees the claim, at 30 s, restarts the waits, and the outcome is read at 31.75 s. The
    claims are listed only until every ticket followed has been seen claimed."""
    sub = _submitter(tmp_path)
    pool = _polling_pool(tmp_path, pools, sub)
    reported, listed = [], []
    pool.bind(lambda job, outcome: reported.append(wake.now))
    pool.submit(_round(sub, tasks, [1]))
    claims = []

    def claim():
        [t] = pool._tickets.values()
        claims.append(raw.take(t.queue, t.digest))

    def settle():
        [taken] = claims
        [entry] = taken.open_jobs()
        attempt = taken.current(entry)[1]["attempt"]
        taken.outcome(entry, attempt, "failed", fault=NOT_CONTENT)
        taken.release()

    claimed = pool.pool.claimed

    def recording(queue):
        listed.append(wake.now)
        return claimed(queue)

    pool.pool.claimed = recording
    with _raw(pool.root) as raw:
        wake = _FakeWake(pool, monkeypatch, 60.0, [(28.0, claim), (31.0, settle)])
        pool._follow_loop()
    assert reported == [31.75]
    assert listed == [0.0, 0.25, 0.75, 1.75, 3.75, 7.75, 15.75, 30.0]


def test_a_ticket_claimed_again_restarts_the_short_waits(
    tmp_path, tasks, pools, monkeypatch
):
    """A ticket whose claim was released (a drained worker) and which another worker claims a while
    later is seen claimed again: its 3 s call, ended at 91 s, is read at 91.75 s."""
    sub = _submitter(tmp_path)
    pool = _polling_pool(tmp_path, pools, sub)
    reported, claims = [], []
    pool.bind(lambda job, outcome: reported.append(wake.now))
    pool.submit(_round(sub, tasks, [1]))

    def claim():
        [t] = pool._tickets.values()
        claims.append(raw.take(t.queue, t.digest))

    events = [
        (1.0, claim),
        (2.0, lambda: claims.pop().release()),
        (88.0, claim),
        (91.0, lambda: (claims.pop().release(), _settle_open(pool))),
    ]
    with _raw(pool.root) as raw:
        wake = _FakeWake(pool, monkeypatch, 120.0, events)
        pool._follow_loop()
    assert reported == [91.75]


def test_a_worker_seen_ready_restarts_the_short_waits(
    tmp_path, tasks, pools, monkeypatch
):
    """A worker that starts slowly runs its first job with the waits already at ``poll_s``: the
    poll that finds its ready mark takes them from ``first_poll_s`` again."""
    sub = _submitter(tmp_path)
    pool = _polling_pool(tmp_path, pools, sub, Pending())
    reported = []
    pool.bind(lambda job, outcome: reported.append(wake.now))
    pool.submit(_round(sub, tasks, [1]))

    def ready():
        [token] = pool._started
        pool.pool.write_worker_record(token, "ready.json", {"token": token})

    events = [(50.0, ready), (61.0, lambda: _settle_open(pool))]
    wake = _FakeWake(pool, monkeypatch, 90.0, events)
    pool._follow_loop()
    assert reported == [61.75]


def test_a_submission_scales_the_workers_at_once(tmp_path, tasks, pools, monkeypatch):
    """A job submitted between two scalings, while the follower takes its short waits for another
    ticket, has its worker asked for at once, not at the next ``poll_s``."""
    sub = _submitter(tmp_path)
    started = []

    class Starts(Recording):
        def start(self, cls, n):
            started.append((wake.now, cls.name))
            return []

    pool = _polling_pool(
        tmp_path, pools, sub, Starts(), classes=[_class("cpu"), _class("other")]
    )
    pool.bind(lambda job, outcome: None)
    pool._follow_key("other", "0" * 64, ("c", "f"), None)
    wake = _FakeWake(
        pool,
        monkeypatch,
        29.0,
        [(5.0, lambda: pool.submit(_round(sub, tasks, [1])))],
    )
    pool._follow_loop()
    assert started == [(0.0, "other"), (5.0, "cpu"), (5.0, "other")]


def test_a_short_call_beside_a_long_one_is_read_soon(
    tmp_path, tasks, pools, monkeypatch
):
    """A ticket written while the waits are at ``poll_s`` for a long call restarts them."""
    sub = _submitter(tmp_path)
    pool = _polling_pool(tmp_path, pools, sub)
    reported = []
    pool.bind(lambda job, outcome: reported.append(wake.now))
    pool._follow_key("cpu", "0" * 64, ("c", "f"), None)

    def settle():
        [t] = [t for t in pool._tickets.values() if t.digest != "0" * 64]
        _settle_ticket(pool.root, t.queue, t.digest, fault=NOT_CONTENT)

    events = [(100.0, lambda: pool.submit(_round(sub, tasks, [1]))), (101.0, settle)]
    wake = _FakeWake(pool, monkeypatch, 130.0, events)
    pool._follow_loop()
    assert reported == [101.75]


def test_the_hold_marks_are_listed_once_per_poll_interval(tmp_path, pools, monkeypatch):
    pool = _polling_pool(tmp_path, pools, _submitter(tmp_path))
    pool._follow_key("cpu", "0" * 64, ("c", "f"), None)
    pool._held[("cpu", "label")] = "held"
    listed = []

    def holds(queue, epoch):
        listed.append(wake.now)
        return {"label": 1}

    pool.pool.holds = holds
    wake = _FakeWake(pool, monkeypatch, 90.0)
    pool._follow_loop()
    assert listed == [0.0, 30.0, 60.0]


def test_a_good_listing_ends_the_interval_of_the_last_failure(tmp_path, tasks, pools):
    """A listing that fails soon after a good one is counted at once, however recently an earlier
    failure was."""
    sub = _submitter(tmp_path)
    substrate = Recording()
    pool = _polling_pool(
        tmp_path, pools, sub, substrate, faults=FaultBudgets(listing_failures=2)
    )
    pool.bind(lambda job, outcome: None)
    pool._queue_jobs(_round(sub, tasks, [1]), handle=None)
    pool._write()
    good = substrate.live

    def failing():
        raise OSError("squeue: error: Socket timed out")

    for now, live in ((0.0, failing), (10.0, good), (20.0, failing), (50.0, failing)):
        assert "cpu" not in pool._broken
        substrate.live = live
        pool._scale(now)
    assert "cpu" in pool._broken


def test_a_class_with_work_is_not_idle(tmp_path, tasks, pools):
    """The wait before an idle class's workers are stopped starts again after it had work, also
    work queued and settled while the workers could not be listed."""
    from types import SimpleNamespace

    sub = _submitter(tmp_path)
    idle = [SimpleNamespace(token="a" * 32, worker_class="cpu", ended=None)]
    substrate = Recording(idle)
    settings = _settings(poll_s=30.0, idle_polls=3)
    pool = _polling_pool(tmp_path, pools, sub, substrate, settings=settings)
    pool.bind(lambda job, outcome: None)
    pool._ready.add("a" * 32)
    good = substrate.live

    def failing():
        raise OSError("squeue: error: Socket timed out")

    def work(now):
        """A job queued before the scaling at ``now`` and read as settled after it"""
        pool._queue_jobs(_round(sub, tasks, [now]), handle=None)
        pool._write()
        pool._scale(float(now))
        _settle_open(pool)
        pool._poll(now + 1.0, scale=False)

    pool._scale(0.0)
    work(50)
    pool._scale(80.0)  # idle again from here
    assert substrate.stopped == []
    substrate.live = failing
    work(110)
    substrate.live = good
    pool._scale(145.0)  # and from here
    pool._scale(204.0)
    assert substrate.stopped == []
    pool._scale(205.0)
    assert substrate.stopped == idle


def test_a_worker_seen_ready_while_the_listing_fails_restarts_the_short_waits(
    tmp_path, tasks, pools, monkeypatch
):
    sub = _submitter(tmp_path)
    substrate = Pending()
    pool = _polling_pool(tmp_path, pools, sub, substrate)
    reported = []
    pool.bind(lambda job, outcome: reported.append(wake.now))
    pool.submit(_round(sub, tasks, [1]))

    def fail():
        raise OSError("squeue: error: Socket timed out")

    def ready():
        [token] = pool._started
        pool.pool.write_worker_record(token, "ready.json", {"token": token})

    events = [
        (10.0, lambda: setattr(substrate, "live", fail)),
        (50.0, ready),
        (61.0, lambda: _settle_open(pool)),
    ]
    wake = _FakeWake(pool, monkeypatch, 90.0, events)
    pool._follow_loop()
    assert reported == [61.75]


def test_the_workers_are_listed_once_per_poll_interval(
    tmp_path, tasks, pools, monkeypatch
):
    """The short waits only read outcomes: the workers are listed every ``poll_s``, also while
    tickets settle, and with no progress the follower settles at one poll per ``poll_s``.
    """
    sub = _submitter(tmp_path)
    listed = []

    class Listed(Recording):
        def live(self):
            listed.append(wake.now)
            return []

    pool = _polling_pool(
        tmp_path, pools, sub, Listed(), classes=[_class(quantum_jobs=1)]
    )
    pool.bind(lambda job, outcome: None)
    pool._queue_jobs(_round(sub, tasks, list(range(12))), handle=None)

    def settle_one():
        t = next(iter(pool._tickets.values()))
        _settle_ticket(pool.root, t.queue, t.digest, fault=NOT_CONTENT)

    events = [(4.0 * n, settle_one) for n in range(1, 12)]  # the last job never ends
    wake = _FakeWake(pool, monkeypatch, 210.0, events)
    listings = []
    settled = pool.pool.settled

    def recording(queue):
        listings.append(wake.now)
        return settled(queue)

    pool.pool.settled = recording
    pool._follow_loop()
    assert listed == [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0]
    assert [t for t in listings if t > 90.0] == [120.0, 150.0, 180.0]
    # 7 = ceil(log2(poll_s / first_poll_s)) short waits after the put and after each settle
    assert len(listings) <= 7 * 12 + len(listed)


def test_a_follower_with_no_ticket_takes_no_short_waits(tmp_path, pools, monkeypatch):
    pool = _polling_pool(tmp_path, pools, _submitter(tmp_path))
    wake = _FakeWake(pool, monkeypatch, 90.0)
    pool._follow_loop()
    assert wake.waits == [30.0, 30.0, 30.0]


def test_a_full_queues_next_ticket_is_written_after_a_settle(
    tmp_path, tasks, pools, monkeypatch
):
    """Under ``max_queued_jobs`` a settled ticket's room is filled one short wait later"""
    sub = _submitter(tmp_path)
    pool = _polling_pool(
        tmp_path,
        pools,
        sub,
        settings=_settings(poll_s=30.0, max_queued_jobs=1),
    )
    pool.bind(lambda job, outcome: None)
    pool.submit(_round(sub, tasks, [1, 2]))
    puts = []
    put = pool.pool.put

    def recording(queue, ticket):
        puts.append(wake.now)
        return put(queue, ticket)

    pool.pool.put = recording
    wake = _FakeWake(pool, monkeypatch, 5.0, [(1.0, lambda: _settle_open(pool))])
    pool._follow_loop()
    assert puts == [0.0, 2.0]


@pytest.mark.parametrize(
    "jobs, max_queued, sizes",
    [
        (40, 16, [8] * 5),
        (40, 20, [8] * 5),  # never the part of a quantum that is left
        (19, 16, [8, 8, 3]),
        (10, 4, [4, 4, 2]),  # a queue that never holds a quantum is still written
        (3, None, [3]),
    ],
)
def test_a_full_queue_is_refilled_in_whole_tickets(
    tmp_path, tasks, pools, monkeypatch, jobs, max_queued, sizes
):
    """Jobs settling one at a time, each read before the next, leave the waiting jobs of a full
    queue in tickets of ``quantum_jobs``, not one job each; every job is written and reported.
    """
    sub = _submitter(tmp_path)
    settings = _settings(poll_s=30.0, max_queued_jobs=max_queued)
    pool = _polling_pool(tmp_path, pools, sub, settings=settings)
    reported, written = [], []
    pool.bind(lambda job, outcome: reported.append(job))
    put = pool.pool.put

    def recording(queue, ticket):
        written.append(len(ticket.jobs))
        return put(queue, ticket)

    pool.pool.put = recording
    pool.submit(_round(sub, tasks, list(range(jobs))))
    events = [(2.0 * n, lambda: _settle_one(pool)) for n in range(1, jobs + 1)]
    wake = _FakeWake(pool, monkeypatch, 2.0 * jobs + 30.0, events)
    pool._follow_loop()
    assert written == sizes
    assert len(reported) == jobs and wake.events == []


def test_a_failed_ticket_write_waits_for_the_poll_interval(
    tmp_path, tasks, pools, monkeypatch
):
    """A queue whose ticket write failed is written again a ``poll_s`` later, not on the short
    waits another queue's ticket brings."""
    sub = _submitter(tmp_path)
    pool = _polling_pool(tmp_path, pools, sub)
    pool.bind(lambda job, outcome: None)
    pool._follow_key("cpu#b", "0" * 64, ("c", "f"), None)
    pool.submit(_round(sub, tasks, [1]))
    tried = []

    def failing(queue, ticket):
        tried.append(wake.now)
        raise OSError("No space left on device")

    pool.pool.put = failing
    wake = _FakeWake(pool, monkeypatch, 90.0)
    pool._follow_loop()
    assert tried == [0.0, 30.0, 60.0]


def test_first_poll_s_is_refused_above_poll_s():
    both = r"first_poll_s \(6.0\) .* poll_s \(5.0\)"
    with pytest.raises(ValueError, match=both):
        _settings(poll_s=5.0, first_poll_s=6.0)
    with pytest.raises(ValueError, match=both):
        attrs.evolve(_settings(poll_s=10.0, first_poll_s=6.0), poll_s=5.0)
    assert _settings(poll_s=5.0).first_poll_s == 0.25
    assert _settings(poll_s=0.05).first_poll_s == 0.05  # the default never exceeds it


def test_wakes_do_not_shorten_the_bounds_counted_in_polls(tmp_path, tasks, pools):
    """An idle class's workers are stopped after ``idle_polls`` polls of ``poll_s``, and a class is
    broken by ``listing_failures`` listings failing ``poll_s`` apart, however often submissions
    wake the follower meanwhile."""
    from types import SimpleNamespace

    sub = _submitter(tmp_path)
    idle = [SimpleNamespace(token="a" * 32, worker_class="cpu", ended=None)]
    substrate = Recording(idle)
    pool = _polling_pool(
        tmp_path,
        pools,
        sub,
        substrate,
        settings=_settings(poll_s=30.0, idle_polls=3),
        faults=FaultBudgets(listing_failures=3),
    )
    pool.bind(lambda job, outcome: None)
    pool._ready.add("a" * 32)
    for now in range(60):
        pool._scale(float(now))
    assert substrate.stopped == []
    pool._scale(60.0)
    assert substrate.stopped == idle

    pool._queue_jobs(_round(sub, tasks, [1]), handle=None)

    pool._write()

    def failing():
        raise OSError("squeue: error: Socket timed out")

    substrate.live = failing
    for now in range(100, 160):
        pool._scale(float(now))
    assert "cpu" not in pool._broken
    pool._scale(160.0)
    assert "cpu" in pool._broken


def test_a_write_streak_counts_one_failure_per_poll_interval(
    tmp_path, tasks, pools, monkeypatch
):
    sub = _submitter(tmp_path)
    settings = _settings(poll_s=30.0, start_deadline_s=1.0, start_deadline_failures=3)
    pool = _polling_pool(tmp_path, pools, sub, settings=settings)
    pool.bind(lambda job, outcome: None)
    wake = _FakeWake(pool, monkeypatch, 0.0)

    def failing(queue, ticket):
        raise OSError("Read-only file system")

    pool.pool.put = failing
    pool._queue_jobs(_round(sub, tasks, [1]), handle=None)
    for wake.now in range(60):
        pool._write()
    assert "cpu" not in pool._broken
    wake.now = 60.0
    pool._write()
    assert "cpu" in pool._broken
