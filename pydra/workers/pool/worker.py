"""The warm worker of a pool (RFC 0005 sections 4.3, 5.3-5.5).

``pydracli pool worker --root <pool> --class <name>`` (or ``python -m pydra.workers.pool.worker``) runs
one worker of a class. It refuses to start when the pool's lease settings differ from its own in a
staleness field (`EXIT_SETTINGS`) or the hardware does not match the class (`EXIT_HARDWARE`), then
writes ``ready.json``, claims tickets of the class's queues, loads each ticket's residency once,
runs its jobs through ``Job.run`` (in calls of at most ``batch`` jobs for Python tasks declared
``batched``), and settles each job's sample and outcome. It exits after ``idle_polls`` empty polls
of ``poll_s``, on SIGTERM once finished jobs are settled and the rest released, after
``orphan_after_s`` without a live coordinator, and recycles (`EXIT_RECYCLE`) after an expired call
or a dead beater.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import enum
import functools
import hashlib
import importlib
import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
import typing as ty
import uuid
from pathlib import Path

import attrs

from pydra.engine.lease import (
    BeaterClient,
    BeaterDead,
    DirectoryLease,
    LeaseLost,
    newest_mark,
)
from pydra.environments.base import WarmContainer, WarmSession, serving
from pydra.utils.storagedir import StoreUnavailable
from pydra.workers.pool.beater import expiry_payload, pool_beater
from pydra.workers.pool.classes import WorkerClass, parse_size
from pydra.workers.pool.codec import JobCodec, PrivatePickle, read_payload
from pydra.workers.pool.store_description import StoreDescription
from pydra.workers.pool import bisect as engine
from pydra.workers.pool import faults as _faults
from pydra.workers.pool.bisect import Abandon
from pydra.workers.pool.fit import _grants, probe_batch
from pydra.workers.pool.faults import (
    Classifier,
    FaultBudgets,
    FaultRecord,
    attach,
    attached,
    fault_of,
)
from pydra.workers.pool.placement import warm_environment_label
from pydra.workers.pool.calibration import (
    DirectoryCalibration,
    Sample,
    UnfitRecord,
    code_of,
    hardware_of,
    residency_key,
    task_key,
)
from pydra.workers.pool.samples import (
    CallMeter,
    HardwareClass,
    device_memory,
    host_memory,
    read_hardware,
)
from pydra.workers.pool.settings import PoolSettings
from pydra.workers.pool.storage import (
    EXIT_MARK,
    FINAL,
    Claim,
    PoolOwnerMismatch,
    PoolRoot,
    PoolSettingsMismatch,
    STOP_MARK,
    TicketJob,
)

if ty.TYPE_CHECKING:
    from pydra.engine.job import Job
    from pydra.engine.resident import Provider

__all__ = [
    "EXIT_FAULTS",
    "EXIT_HARDWARE",
    "EXIT_OK",
    "EXIT_RECYCLE",
    "EXIT_REUSED",
    "EXIT_SETTINGS",
    "EXIT_USAGE",
    "PoolSession",
    "Worker",
    "WrongHardware",
    "check_hardware",
    "clamp_gpu_mem",
    "class_from_record",
    "class_record",
    "main",
    "run_worker",
    "warm_shell_job",
]

logger = logging.getLogger("pydra.pool")

EXIT_OK = 0
"""Idle, orphaned, or drained after SIGTERM."""
EXIT_USAGE = 2
"""No pool, another user's pool, or no such class."""
EXIT_SETTINGS = 3
"""``PoolSettingsMismatch``: the lease settings differ from the pool's."""
EXIT_HARDWARE = 4
"""``WrongHardware``: the grant does not match the class."""
EXIT_RECYCLE = 5
"""A call's deadline passed or the beater died: start a fresh worker."""
EXIT_FAULTS = 6
EXIT_REUSED = 7
"""The token's ready mark exists: an earlier process (a requeued Slurm job's first run) used it."""
"""The pool's classifier reference cannot be imported here or is not callable."""


class WrongHardware(RuntimeError):
    """The hardware a worker reads does not match its class's ``gpu_type`` or ``gpus``."""


# -- classes -----------------------------------------------------------------------------------


def class_record(cls: WorkerClass) -> dict:
    """``classes/<name>.json``: the worker class as JSON."""
    record = attrs.asdict(cls, recurse=False)
    record["mounts"] = [str(m) for m in cls.mounts]
    record["tags"] = sorted(cls.tags)
    record["substrate_args"] = dict(cls.substrate_args)
    record["env"] = dict(cls.env)
    return record


def class_from_record(record: dict) -> WorkerClass:
    """The worker class `class_record` wrote."""
    return WorkerClass(**record)


def _tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]


def _gpu_type_matches(gpu_type: str, product: str) -> bool:
    """Whether ``gpu_type``'s tokens appear, whole and in order (not necessarily adjacent), among
    the product name's: ``h100`` matches "NVIDIA H100 80GB HBM3", ``a100-80gb`` matches "NVIDIA
    A100-SXM4-80GB", and ``a10`` does not match it.
    """
    want, have = _tokens(gpu_type), iter(_tokens(product))
    return bool(want) and all(token in have for token in want)


def check_hardware(
    cls: WorkerClass, hardware: HardwareClass, share: int | None = None
) -> WorkerClass:
    """The class with ``gpu_mem`` filled from ``hardware`` when it is None, and ``mem`` filled
    when it is None with the allocation's memory over ``share``, the workers its substrate says
    share the allocation (None: not filled).

    Raises
    ------
    WrongHardware
        Fewer devices than ``gpus`` (or none on a CUDA class), a device whose product is not the
        class's ``gpu_type``, or no ``mem`` for a class with ``mem_required``.
    """
    if cls.mem is None and share is not None and hardware.mem is not None:
        cls = attrs.evolve(cls, mem=hardware.mem // share)
    if cls.mem_required and cls.mem is None:
        raise WrongHardware(
            f"class {cls.name!r} requires mem; it declares none and its allocation's share "
            "is not stated: declare mem or start the worker with its share"
        )
    wanted = cls.gpus or (1 if cls.device == "cuda" else 0)
    if not wanted:
        return cls
    if len(hardware.gpus) < wanted:
        raise WrongHardware(
            f"class {cls.name!r} needs {wanted} GPU(s); this worker was granted "
            f"{len(hardware.gpus)}"
        )
    granted = hardware.gpus[:wanted]
    if cls.gpu_type is not None:
        other = [
            g.product for g in granted if not _gpu_type_matches(cls.gpu_type, g.product)
        ]
        if other:
            raise WrongHardware(
                f"class {cls.name!r} is gpu_type {cls.gpu_type!r}; this worker was granted "
                f"{', '.join(other)}"
            )
    card = _card_memory(cls, hardware)
    if cls.gpu_mem is None and card is not None:
        cls = attrs.evolve(cls, gpu_mem=card)
    return cls


def _card_memory(cls: WorkerClass, hardware: HardwareClass) -> int | None:
    """The smallest memory of the cards ``hardware`` grants a worker of ``cls``; None when one is
    unknown or none is granted."""
    granted = hardware.gpus[: cls.gpus or (1 if cls.device == "cuda" else 0)]
    known = [g.memory for g in granted if g.memory is not None]
    return min(known) if known and len(known) == len(granted) else None


def clamp_gpu_mem(cls: WorkerClass, hardware: HardwareClass) -> WorkerClass:
    """The class with a ``gpu_mem`` above the smallest granted card's memory set to that memory:
    what a worker's resident budget is taken from. Placement, re-judgement and calibration keep
    the declared class."""
    card = _card_memory(cls, hardware)
    if cls.gpu_mem is None or card is None or cls.gpu_mem <= card:
        return cls
    return attrs.evolve(cls, gpu_mem=card)


def _host_token() -> str | None:
    """A digest of this boot's random id, never a host name (RFC 0005 section 5.2)."""
    try:
        with open("/proc/sys/kernel/random/boot_id", "rb") as f:
            return hashlib.sha256(f.read().strip()).hexdigest()[:16]
    except OSError:
        return None


def _resolve(reference: ty.Any) -> ty.Any:
    if not isinstance(reference, str):
        return reference
    module, _, qualname = reference.partition(":")
    obj: ty.Any = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj() if isinstance(obj, type) else obj


def _machinery(exc: Exception) -> Exception:
    """``exc``, raised by the pool's machinery around a call, as an infrastructure fault of the
    residency (a storage error is never the job's): an attached record, unless it carries one.
    """
    if attached(exc) is None:
        attach(
            exc,
            FaultRecord(
                "infrastructure", type(exc).__name__, str(exc)[:2000], "pool", gap=True
            ),
        )
    return exc


# -- the worker --------------------------------------------------------------------------------


def _batch_fact(batch: tuple[int, int], batched: ty.Callable | None) -> dict:
    """The ``batch`` entry of the pool facts: the call's size, the job's index in it and, when a
    batched function ran, ``batched`` and that function's ``module:qualname``."""
    fact: dict[str, ty.Any] = {"size": batch[0], "index": batch[1]}
    if batched is not None:
        fact["batched"] = True
        fact["function"] = (
            f"{getattr(batched, '__module__', '?')}:"
            f"{getattr(batched, '__qualname__', type(batched).__qualname__)}"
        )
    return fact


def _raised_from(exc: BaseException, element: ty.Any) -> bool:
    """Whether ``exc`` is ``element`` or has it in its ``__cause__``/``__context__`` chain."""
    seen: set[int] = set()
    link: BaseException | None = exc
    while link is not None and id(link) not in seen:
        if link is element:
            return True
        seen.add(id(link))
        link = link.__cause__ or link.__context__
    return False


_SKIPPED = object()
"""A batched call's element for a job it left out (superseded or withdrawn): nothing is written."""


class _Call:
    """One call's bookkeeping while it runs."""

    def __init__(self) -> None:
        self.lost = False
        self.expired = False
        self.abandoned = False
        self.result: ty.Any = None
        self.error: BaseException | None = None
        self.wall = 0.0


def _squeue(argv: list[str], timeout: float) -> str:
    return subprocess.run(
        argv, capture_output=True, text=True, timeout=timeout, check=True
    ).stdout


def allocation_end(
    environ: ty.Mapping[str, str] = os.environ,
    squeue: ty.Callable[[list[str]], str] | None = None,
    timeout: float = PoolSettings().squeue_timeout,
) -> float | None:
    """The time (``time.time``) at which this process's Slurm allocation ends:
    ``SLURM_JOB_END_TIME``, else the end ``squeue -h -j $SLURM_JOB_ID -o %e`` reports within
    ``timeout`` seconds; None when neither gives one (no end is assumed)"""
    if squeue is None:
        squeue = functools.partial(_squeue, timeout=timeout)
    try:
        return float(environ["SLURM_JOB_END_TIME"])
    except (KeyError, ValueError):
        pass
    job = environ.get("SLURM_JOB_ID")
    if not job:
        return None
    try:
        said = squeue(["squeue", "-h", "-j", job, "-o", "%e"]).strip()
        return datetime.datetime.fromisoformat(said).timestamp()
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def claims_fit(
    ends_at: float | None, now: float, quantum_s: float, call_timeout: float | None
) -> bool:
    """Whether a worker whose allocation ends at ``ends_at`` may claim more: the time left
    holds a quantum and a call's timeout"""
    if ends_at is None:
        return True
    return ends_at - now >= max(quantum_s, call_timeout or 0)


class PoolSession(WarmSession):
    """A worker's warm session of one environment and one resolved reference (``ref``): a
    `WarmSession` with ``retry`` (a failed start is the worker's load fault, tried again by a later
    ticket) that also records, in the ``environment`` entry of the job's pool facts, how its call ran
    (``run``: ``warm`` or ``cold``; ``state``: ``cold`` for the first job of a start; ``since_load``;
    ``load_s``, the start's seconds). The facts are recorded only: they never enter a job's checksum
    or slotted context. ``used`` orders sessions for the worker's least-recently-used eviction.
    """

    def __init__(self, environment, ref: tuple[str, str], **kwargs):
        super().__init__(environment, retry=True, **kwargs)
        self.ref = ref
        self.used = 0
        self.label: str | None = None  # the environment's hold label

    def accepts(self, job: "Job") -> bool:
        """Whether ``job``'s environment is this session's and its reference this session's."""
        return super().accepts(job) and self._ref(job) == self.ref

    def execute(self, job: "Job") -> dict[str, ty.Any]:
        cold_runs = self.cold_runs
        try:
            return super().execute(job)
        finally:
            self._note(job, self.cold_runs > cold_runs)

    def _handle_for(self, job, needed=None, writable=None, raises=False):
        starts = self.starts
        handle = super()._handle_for(job, needed, writable, raises)
        if self.starts > starts and self.handle is not None:
            logger.info(
                "started the warm environment %s with %d binding roots (start %d) in %.2fs",
                self.handle.key.spec,
                len(self.handle.roots),
                self.starts,
                self.start_s or 0.0,
                extra={"event": "warm-start"},
            )
        return handle

    def _note(self, job: "Job", cold: bool) -> None:
        facts = job.pool_facts
        if not isinstance(facts, dict):
            return
        entry = next(
            (e for e in facts.get("residency", ()) if e.get("kind") == "environment"),
            None,
        )
        handle = self.handle
        if entry is None:
            return
        if cold or handle is None:
            entry.update(run="cold", state="cold", since_load=0, load_s=None)
            return
        since = max(handle.jobs_run - 1, 0)
        entry.update(
            run="warm",
            state="cold" if since == 0 else "warm",
            since_load=since,
            load_s=None if self.start_s is None else round(self.start_s, 6),
        )


class Served(enum.Enum):
    """What `Worker._serve_stored` made of a job: ``MISS``, the store holds no result for it;
    ``SERVED``, it settled ``done`` (served); ``UNRECORDED``, the store holds one but its commit
    record could not be written, so the job was requeued as an infrastructure fault."""

    MISS = "miss"
    SERVED = "served"
    UNRECORDED = "unrecorded"


class WarmStartFailed(Exception):
    """A warm environment did not start: ``error`` is the start's own error, ``label`` the
    environment's hold label (`pydra.workers.pool.placement.warm_environment_label`)."""

    def __init__(self, error: BaseException, label: str | None):
        super().__init__(str(error))
        self.error = error
        self.label = label


class _Unresolved:
    """A job as a warm session's roots read it before the job runs: its declared input values, not
    `Job.inputs`, which fixes the job's work directory (and copies files into it) and must wait for
    the attempt the call sets. Every other attribute is the job's."""

    def __init__(self, job: "Job"):
        from pydra.utils.general import attrs_values

        self._job = job
        self.inputs = {
            k: v for k, v in attrs_values(job.task).items() if not k.startswith("_")
        }

    def __getattr__(self, name: str) -> ty.Any:
        return getattr(self._job, name)


def warm_shell_job(job: "Job") -> bool:
    """Whether ``job`` is a shell job whose environment is declared ``warm=True``."""
    from pydra.compose.shell.task import Task as ShellTask

    return isinstance(job.task, ShellTask) and job.environment.warm_requested


def _charged_bytes(footprints) -> tuple[int | None, int | None]:
    """The host and device bytes a resident set charged ``footprints``; each ``None`` when
    a footprint is missing or leaves that figure unknown."""

    def total(figures):
        figures = list(figures)
        return None if None in figures else sum(figures)

    known = [f for f in footprints if f is not None]
    if len(known) < len(footprints):
        return None, None
    return total(f.host for f in known), total(f.device for f in known)


def _larger(a: int | None, b: int | None) -> int | None:
    """The larger of ``a`` and ``b``, either when the other is unknown."""
    if a is None or b is None:
        return b if a is None else a
    return max(a, b)


def _less(grant: int | None, baseline: int | None) -> int | None:
    """``grant`` less ``baseline`` (at least 0); ``grant`` when ``baseline`` is unknown."""
    if grant is None or baseline is None:
        return grant
    return max(0, grant - baseline)


class Worker:
    """A pool worker of one class; `run` is the loop of RFC 0005 section 4.3.

    Parameters
    ----------
    root : os.PathLike
        The pool directory.
    cls : str or WorkerClass
        The class, or its name in the pool's ``classes/``.
    providers : sequence of Provider or "module:qualname"
        Providers of provided fields, before the jobs' own and the entry points; references are
        imported after the beater starts.
    classify : callable, optional
        ``classify(exc, phase) -> FaultRecord``; a record attached to an exception or its chain
        overrides it (`pydra.workers.pool.faults.fault_of`). None: the reference the newest
        coordinator wrote into the pool, else the default.
    settings : PoolSettings
    faults : FaultBudgets, optional
        None: the budgets the newest coordinator wrote into the pool, else the defaults.
    substrate : bool
        Started by a substrate: exit after ``orphan_after_s`` without a live coordinator.
    hardware, memory, device_memory : callable
        Read the hardware, this process's ``(current, peak)`` host bytes, and the device bytes of
        this worker's own processes (default: this process and its providers' process groups).
    meter : CallMeter
        Reads each call's host and device peaks where they are cheap (`CallMeter`), over this
        worker's own processes.
    codec : JobCodec
    store : ResultStore, optional
        The store each decoded job is attached to; default the one ``settings.store`` names.
    token : str, optional
        The worker's token (32 hex digits), named by the substrate that started it so that its
        coordinator finds its ready mark; default a fresh one.
    share : int, optional
        The workers sharing this worker's allocation, as its substrate states; an unset ``mem``
        is filled with the allocation's memory over it (`check_hardware`), and left None without.
    clock : callable
        Seconds on a monotonic clock, which times the ``orphan_after_s`` wait.
    """

    def __init__(
        self,
        root: os.PathLike,
        cls: "str | WorkerClass",
        *,
        providers: ty.Sequence["Provider | str"] = (),
        classify: Classifier | None = None,
        settings: PoolSettings = PoolSettings(),
        faults: FaultBudgets | None = None,
        substrate: bool = False,
        hardware: ty.Callable[[], HardwareClass] = read_hardware,
        memory: ty.Callable[[], tuple[int | None, int | None]] = host_memory,
        device_memory: ty.Callable[[], int | None] | None = None,
        meter: CallMeter | None = None,
        codec: JobCodec | None = None,
        store: ty.Any = None,
        token: str | None = None,
        share: int | None = None,
        clock: ty.Callable[[], float] = time.monotonic,
    ):
        if share is not None and share < 1:
            raise ValueError(f"share must be positive, not {share!r}")
        self.share = share
        self.root = Path(root)
        self._token_arg = token
        self._cls_arg = cls
        self._provider_args = tuple(providers)
        self.classify: Classifier = classify or _faults.classify
        self._classify_arg = classify
        self.settings = settings
        self.ends_at = allocation_end(timeout=self.settings.squeue_timeout)
        self._calibrated: Sample | None = (
            None  # the last sample given to the calibration
        )
        self.faults = faults or FaultBudgets()
        self._faults_arg = faults
        self.substrate = substrate
        self.hardware = hardware
        self.memory = memory
        self.device_memory = (
            device_memory if device_memory is not None else self._own_device_memory
        )
        self.meter = meter if meter is not None else CallMeter()
        # residency key -> (host bytes, device bytes) gained across its load in this worker
        self._load_bytes: dict[str, tuple[int | None, int | None]] = {}
        # residency key -> seconds its latest load took in this worker
        self._load_s: dict[str, float] = {}
        self._hardware: HardwareClass | None = None
        self.codec = codec or PrivatePickle()
        if store is None and settings.store is not None:
            store = read_payload(StoreDescription(), settings.store, None)
        self.store = store
        self.calibration: DirectoryCalibration | None = DirectoryCalibration(
            self.root / "calibration"
        )
        self._calibration_warned = False
        self.pool: PoolRoot | None = None
        self.client: BeaterClient | None = None
        self.cls: WorkerClass | None = None
        self.token: str | None = None
        self.providers: tuple = ()
        self.polls = 0
        self.live_polls = (
            0  # loop passes on which a coordinator was judged live (substrate)
        )
        self.orphan_polls = (
            0  # passes with none live since the last live one, before the orphan exit
        )
        self.served: list[tuple[str, str]] = []
        self.claims: list[int] = []
        self.stop = threading.Event()
        self.recycle: str | None = None
        self._wake = threading.Event()
        self._held: dict[Path, Claim] = {}
        self._lost: set[Path] = set()
        self._expired: set[Path] = set()
        self._warm: dict[str, int] = {}
        # the warm sessions of the environments of this worker's shell jobs, each served process-wide
        # by its `serving` block, at most ``settings.max_warm_sessions`` of them
        self.sessions: list[PoolSession] = []
        self._serving: dict[int, serving] = {}
        self._uses = 0
        self._seq = 0
        self._filled_gpu_mem = False
        self._budget_cls: WorkerClass | None = None
        self._baseline_bytes: int | None = None
        self._device_baseline: int | None = None
        self._device_read = False
        self._worker_lease: DirectoryLease | None = None
        self._gaps: set[str] = set()
        # residencies this worker holds: (queue, label) -> (coordinator epoch, reason, latest fault);
        # honoured only while that epoch is the newest and the hold mark stands
        self._holds: dict[tuple[str, str], tuple[int, str, FaultRecord]] = {}
        self._epoch: int | None = None  # the newest coordinator epoch this worker read
        self._faults_epoch: int | None = None  # the epoch whose fault record it read
        self._recorded = (
            False  # whether any coordinator of the pool wrote a fault record
        )
        self._scanned = (
            False  # whether every epoch was searched since the newest changed
        )
        self._clock = clock
        # the first judgement with no live coordinator since the last live one, on ``clock``
        self._orphan_since: float | None = None
        self._pinged = 0.0

    # -- the run -------------------------------------------------------------------------------

    def run(self) -> int:
        """Run the worker until it exits; return its exit code."""
        try:
            self.pool = PoolRoot.open(
                self.root, self.settings.lease, create=False, probe=False
            )
        except PoolSettingsMismatch as err:
            logger.error("refusing to start: %s", err)
            return EXIT_SETTINGS
        except (PoolOwnerMismatch, FileNotFoundError, StoreUnavailable) as err:
            logger.error("refusing to start: %s", err)
            return EXIT_USAGE
        try:
            if not self._refresh():
                return EXIT_FAULTS
            return self._run()
        finally:
            if self.token is not None:  # a worker refused before it took a token
                try:
                    self.pool.write_worker_record(
                        self.token, EXIT_MARK, {"at": time.time()}
                    )
                except OSError as err:
                    logger.warning("could not write the exit mark: %s", err)
            self.pool.close()

    def _refresh(self) -> bool:
        """When the newest coordinator epoch has changed, forget the holds of older epochs; until
        that epoch's fault record has been read (its coordinator writes it after taking the epoch),
        read the newest record (`_read_faults`). False when the classifier is unusable.
        """
        epochs = self.pool.epochs()
        newest = epochs[-1] if epochs else 0
        if newest != self._epoch:
            self._epoch = newest
            self._scanned = False
            self._holds = {k: v for k, v in self._holds.items() if v[0] == newest}
        elif self._faults_epoch == newest:
            return True
        return self._read_faults()

    def _awaiting_faults(self) -> bool:
        """Whether the pool's coordinators write fault records and the newest epoch's has not been
        read: claims made now are not run (its coordinator writes it after taking the epoch).
        """
        return self._recorded and self._faults_epoch != self._epoch

    def _read_faults(self) -> bool:
        """Take the budgets and the classifier the newest coordinator wrote into the pool, unless
        given; False (logged) when the classifier reference cannot be imported here or names
        something not callable: the worker then exits `EXIT_FAULTS` rather than type faults by
        another rule."""
        found = self.pool.faults(self._epoch) if self._epoch else None
        if found is None and not self._scanned:
            # an older epoch's record, read once per epoch change, not on every pass
            self._scanned = True
            found = self.pool.faults()
        if found is None and self._recorded:
            return True  # the record in force stays until the newest epoch's is written
        if found is not None:
            self._recorded = True
        self._faults_epoch, record = found if found is not None else (None, {})
        where = record.get("calibration")
        home = (
            Path(where)
            if isinstance(where, str) and where
            else self.root / "calibration"
        )
        if home.parent.is_dir():
            self.calibration = DirectoryCalibration(home)
        else:
            # a coordinator's path not mounted here: never a calibration tree local to this node
            if not self._calibration_warned:
                self._calibration_warned = True
                logger.warning(
                    "the pool's calibration directory %s is not reachable here (its parent is "
                    "absent): this worker records no samples or unfit loads",
                    home,
                )
            self.calibration = None
        if self._faults_arg is None:
            budgets = record.get("budgets")
            self.faults = (
                FaultBudgets.from_json(budgets)
                if isinstance(budgets, dict)
                else FaultBudgets()
            )
        if self._classify_arg is not None:
            return True
        reference = record.get("classify")
        if reference is None:
            self.classify = _faults.classify
            return True
        try:
            classify = _resolve(reference)
        except Exception as err:
            logger.error(
                "the pool's classifier %r cannot be imported here: %r", reference, err
            )
            return False
        if not callable(classify):
            logger.error("the pool's classifier %r is not callable", reference)
            return False
        self.classify = classify
        return True

    def beater_alive(self) -> bool:
        """Whether the worker's beater process still runs."""
        return (
            self.client is not None
            and self.client.process.poll() is None
            and self.client.alive
        )

    def _run(self) -> int:
        cls = self._class()
        if cls is None:
            return EXIT_USAGE
        self._baseline_bytes = self.memory()[0]
        from pydra.engine.procgroup import process_baseline

        # OOM attribution is per worker: a kill recorded before this start is not this worker's
        process_baseline().reset()
        self.client = pool_beater(
            self.settings.timeout_grace,
            on_lost=self._on_lost,
            on_expired=self._on_expired,
            on_dead=self._on_dead,
        )
        try:
            self.providers = tuple(_resolve(p) for p in self._provider_args)
            self.token = self._token_arg or uuid.uuid4().hex
            if self.pool.worker_record(self.token, "ready.json") is not None:
                # its calls, lease and claims are the earlier process's: never taken over by it
                logger.error(
                    "refusing to start: worker %s was already started; a token serves one "
                    "process (a requeued job runs its command again)",
                    self.token,
                )
                return EXIT_REUSED
            if self.pool.worker_record(self.token, STOP_MARK) is not None:
                logger.info(
                    "worker %s was stopped before it started: exiting", self.token
                )
                return EXIT_OK
            self.pool.worker_dir(self.token).close()
            lease = DirectoryLease.at(
                self.pool.path / "workers" / self.token / "lease",
                self.pool.lease_settings,
                beat="external",
            )
            if lease.try_take() is not None:
                raise RuntimeError(f"the new worker lease {lease.lockfile} is held")
            self._worker_lease = lease
            self.client.hold(lease)
            hardware = self.hardware()
            self._hardware = hardware
            try:
                self.cls = check_hardware(cls, hardware, self.share)
            except WrongHardware as err:
                logger.error("refusing to start: %s", err)
                return EXIT_HARDWARE
            self._filled_gpu_mem = cls.gpu_mem is None and self.cls.gpu_mem is not None
            self._budget_cls = clamp_gpu_mem(self.cls, hardware)
            if self._budget_cls.gpu_mem != self.cls.gpu_mem:
                logger.warning(
                    "class %r declares gpu_mem %d bytes; the card has %d: the resident budget "
                    "uses the card's",
                    cls.name,
                    self.cls.gpu_mem,
                    self._budget_cls.gpu_mem,
                )
            from pydra.engine import resident

            resident.set_process_device(self._device())
            resident.set_process_budget(self._resident_budget())
            self.pool.write_worker_record(
                self.token,
                "ready.json",
                {
                    "class": self.cls.name,
                    "gpu_mem": self.cls.gpu_mem,
                    "mem": self.cls.mem,
                    "hardware": hardware.to_json(),
                    "host": _host_token(),
                    "started": time.time(),
                    "uuid": uuid.uuid4().hex,
                },
            )
            logger.info(
                "worker %s of class %r ready on %s",
                self.token,
                self.cls.name,
                self.pool.path,
                extra={"event": "ready"},
            )
            with self._signals():
                return self._loop()
        except BeaterDead as err:
            logger.error("the beater died: %s", err)
            return EXIT_RECYCLE
        finally:
            self._shutdown()

    def _class(self) -> WorkerClass | None:
        if isinstance(self._cls_arg, WorkerClass):
            return self._cls_arg
        record = self.pool.worker_class(self._cls_arg)
        if record is None:
            logger.error("refusing to start: the pool has no class %r", self._cls_arg)
            return None
        return class_from_record(record)

    @contextlib.contextmanager
    def _signals(self) -> ty.Iterator[None]:
        """Drain on SIGTERM (in the main thread) and on the worker's `STOP_MARK`, which a thread
        looks for every ``poll_s``: either sets ``stop`` and wakes the worker."""

        def drain(signum=None, frame=None):
            self.stop.set()
            self._wake.set()

        done = threading.Event()
        watcher = threading.Thread(
            target=self._watch_stop_mark,
            args=(done, drain),
            name="pydra-pool-stop-mark",
            daemon=True,
        )
        watcher.start()
        main = threading.current_thread() is threading.main_thread()
        previous = signal.signal(signal.SIGTERM, drain) if main else None
        try:
            yield
        finally:
            if main:
                signal.signal(signal.SIGTERM, previous)
            done.set()
            watcher.join(self.settings.poll_s)  # a read stuck on hung storage is left

    def _watch_stop_mark(self, done: threading.Event, drain) -> None:
        failing = False
        while not self.stop.is_set():
            try:
                marked = self.pool.worker_record(self.token, STOP_MARK) is not None
            except OSError as err:
                if not failing:
                    logger.warning(
                        "reading the stop mark of worker %s failed, retrying: %s",
                        self.token,
                        err,
                    )
                failing, marked = True, False
            else:
                failing = False
            if marked:
                logger.info("worker %s was told to stop: draining", self.token)
                drain()
                return
            if done.wait(self.settings.poll_s):
                return

    def _device(self):
        """The device providers load on: the first granted GPU on a CUDA class (an index into
        this process's ``CUDA_VISIBLE_DEVICES``), else the CPU."""
        from pydra.engine.resident import Device

        if self.cls.device == "cuda":
            return Device("cuda", 0)
        return Device()

    def _resident_budget(self):
        """The resident set's budget: the grant (`fit._grants`) of the class with its ``gpu_mem``
        clamped to the card (`clamp_gpu_mem`), less the worker's baseline host and device bytes,
        each where it has been read."""
        from pydra.engine.resident import Footprint

        grant = Footprint(**_grants(self._budget_cls or self.cls))
        return Footprint(
            host=_less(grant.host, self._baseline_bytes),
            device=_less(grant.device, self._device_baseline),
        )

    def _shutdown(self) -> None:
        for claim in list(self._held.values()):
            self._release(claim)
        try:
            from pydra.engine import resident

            for session in list(self.sessions):
                self._drop(session)
            resident.close_process_set()
            resident.set_process_device(None)
            resident.set_process_budget(None)
        finally:
            if self._worker_lease is not None:
                self._beater_release(self._worker_lease.token_dir)
                self._worker_lease.__exit__(None, None, None)
            if self.client is not None:
                self.client.close()

    # -- beater events -------------------------------------------------------------------------

    def _on_lost(self, token_dir: Path, reason: str) -> None:
        self._lost.add(Path(token_dir))
        self._wake.set()

    def _on_expired(self, token_dir: Path) -> None:
        self._expired.add(Path(token_dir))
        self._wake.set()

    def _on_dead(self, reason: str) -> None:
        self.recycle = self.recycle or f"the beater died: {reason}"
        self._wake.set()

    def _beater_release(self, token_dir: Path | None) -> None:
        if token_dir is None or self.client is None:
            return
        with contextlib.suppress(BeaterDead, ValueError):
            self.client.release(token_dir)

    # -- the claim loop ------------------------------------------------------------------------

    def _loop(self) -> int:
        quantum_jobs, quantum_s = self.cls.quantum_jobs, self.cls.quantum_s
        current: str | None = None
        spent, began, idle = 0, time.monotonic(), 0
        # the short waits after a claim subdivide a ``poll_s``: ``left`` of it is still to wait
        waits, left = self.settings.polling(), 0.0
        self._orphan_since = None
        while not self.stop.is_set() and self.recycle is None:
            polled = time.monotonic()
            if not self._refresh():
                return EXIT_FAULTS
            if self.substrate and self._orphaned():
                logger.info(
                    "no live coordinator for %ss: exiting", self.settings.orphan_after_s
                )
                break
            if not claims_fit(
                self.ends_at, time.time(), quantum_s, self.settings.call_timeout
            ):  # infrastructure: no call is cut at the limit, none is charged
                self.recycle = self.recycle or "its allocation ends before a quantum"
                break
            ended = current is not None and (
                spent >= quantum_jobs or time.monotonic() - began >= quantum_s
            )
            prefer = None if ended else current
            asked = time.monotonic()
            held = self._next(prefer, quantum_jobs - spent if prefer else quantum_jobs)
            if not held and prefer is not None:
                prefer = None  # nothing more fits the quantum: a new one begins
                held = self._next(None, quantum_jobs)
            if not held:
                current = None
                self.polls += 1
                if left <= 0:
                    idle += 1
                    if idle >= self.settings.idle_polls:
                        break
                    left = self.settings.poll_s
                cost = time.monotonic() - polled
                wait = min(max(waits.next_wait(), self.settings.cost_wait(cost)), left)
                left -= wait
                self.stop.wait(wait)
                continue
            if (
                not self._refresh()
            ):  # a newer epoch may have begun since this pass began
                for claim in held:
                    self._release(claim)
                return EXIT_FAULTS
            if self._awaiting_faults():
                logger.info(
                    "coordinator epoch %s has not written its fault budgets yet: released "
                    "%d claim(s) unrun",
                    self._epoch,
                    len(held),
                )
                for claim in held:
                    self._release(claim)
                self.stop.wait(self.settings.poll_s)
                continue
            idle, waits, left = 0, self.settings.polling(), 0.0
            queue = held[0].queue
            if queue != current or prefer is None:
                current, spent, began = queue, 0, time.monotonic()
            jobs = sum(len(c.ticket.jobs) for c in held)
            spent += jobs
            self.claims.append(jobs)
            self.served.extend((c.queue, c.digest) for c in held)
            self._run_held(held, time.monotonic() - asked)
        if self.recycle is not None:
            logger.warning("worker %s recycles: %s", self.token, self.recycle)
            return EXIT_RECYCLE
        return EXIT_OK

    def _queues(self) -> list[str]:
        name = self.cls.name
        return [q for q in self.pool.queues() if q == name or q.startswith(name + "#")]

    def _next(self, prefer: str | None, left: int) -> list[Claim]:
        """Claims from ``prefer`` (up to ``left`` jobs), else from the queue whose oldest waiting
        ticket is oldest; one ticket on a queue not yet served, one-job tickets gathered once warm.
        """
        names = self._queues()
        ages = {n: self.pool.oldest(n) for n in names if n != prefer}
        order = [prefer] if prefer in names else []
        order += sorted((n for n, a in ages.items() if a is not None), key=ages.get)
        for name in order:
            size = max(left if name == prefer else self.cls.quantum_jobs, 1)
            warm = name in self._warm
            first = self._claim(name, size if warm else None)
            if first is None:
                if self.recycle is not None:
                    return []
                continue
            held = [first]
            if warm and len(first.ticket.jobs) == 1:
                while len(held) < size and self.recycle is None:
                    more = self._claim(name, 1)
                    if more is None:
                        break
                    held.append(more)
            return held
        return []

    def _claim(self, queue: str, max_jobs: int | None) -> Claim | None:
        left = None if self.ends_at is None else self.ends_at - time.time()
        claim = self.pool.claim(
            queue,
            beat="external",
            max_jobs=max_jobs,
            max_time=left,
            worker=self.token,
        )
        if claim is None:
            return None
        try:
            self.client.hold(claim.lease)
        except BeaterDead as err:
            self.recycle = self.recycle or f"the beater died: {err}"
            claim.release()
            return None
        self._held[claim.lease.token_dir] = claim
        if claim.took_over:
            losses = self.pool.losses(queue, claim.digest)
            broke = losses[-1].get("broke", []) if losses else []
            tokens = [b.get("token") for b in broke]
            age = max((b.get("age") or 0 for b in broke), default=None)
            logger.info(
                "reclaimed ticket %s of %r from %s, %ss stale",
                claim.digest,
                queue,
                tokens,
                age,
                extra={
                    "event": "reclaimed",
                    "ticket": claim.digest,
                    "tokens": tokens,
                    "age": age,
                },
            )
        logger.info(
            "claimed ticket %s of %r (%d jobs)",
            claim.digest,
            queue,
            len(claim.ticket.jobs),
            extra={"event": "claimed", "ticket": claim.digest},
        )
        return claim

    def _release(self, claim: Claim) -> None:
        """Stop beating the claim and release it; an expired claim is left to go stale, so that
        the next claimant takes it over and types the timeout (RFC 0005 section 5.3)."""
        token_dir = claim.lease.token_dir
        self._held.pop(token_dir, None)
        self._beater_release(token_dir)
        if token_dir in self._expired:
            return
        try:
            claim.release()
        except OSError as err:
            logger.warning("releasing %s failed: %s", claim, err)
        if token_dir is not None:
            self._lost.discard(token_dir)
            self._expired.discard(token_dir)

    def _lost_claim(self, claim: Claim) -> bool:
        token_dir = claim.lease.token_dir
        return (
            token_dir is None or token_dir in self._lost or claim.lease.lost is not None
        )

    def _orphaned(self) -> bool:
        """Whether ``orphan_after_s`` has passed on ``clock`` since the first judgement that
        found no live coordinator after the last that found one."""
        if self._coordinator_live():
            self._orphan_since = None
            self.live_polls += 1
            return False
        now = self._clock()
        if self._orphan_since is None:
            self._orphan_since = now
        if now - self._orphan_since > self.settings.orphan_after_s:
            return True
        self.orphan_polls += 1
        return False

    def _coordinator_live(self) -> bool:
        """Whether the newest coordinator epoch has not ended and its lease was beaten within
        ``stale_after``, on the storage's clock."""
        epochs = self.pool.epochs()
        if not epochs:
            return False
        where = self.pool.path / "coordinator" / str(epochs[-1])
        if (where / "ended").exists():
            return False
        newest = newest_mark(where / "lease")
        if newest is None:
            return False
        clock = self.pool.path / "workers" / self.token / "clock"
        with contextlib.suppress(FileExistsError):
            os.close(os.open(clock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        os.utime(clock)
        return os.stat(clock).st_mtime - newest < self.settings.lease.stale_after

    # -- running claims ------------------------------------------------------------------------

    def _run_held(self, held: list[Claim], claim_s: float) -> None:
        group: dict[str, ty.Any] = {"claim_s": claim_s}
        if self.cls.device == "cuda" and not self._device_read:
            self._device_baseline = self.device_memory()
            self._device_read = True
            from pydra.engine import resident

            resident.set_process_budget(self._resident_budget())
        try:
            for claim in held:
                if self.stop.is_set() or self.recycle is not None:
                    break
                if self._lost_claim(claim) or self._held_here(claim):
                    continue
                group.pop("stop", None)
                self._run_ticket(claim, group)
        finally:
            for claim in held:
                if claim.lease.token_dir in self._held:
                    self._release(claim)

    def _run_ticket(self, claim: Claim, group: dict) -> None:
        if claim.took_over:
            if not self._take_over(claim, group):
                return
        elif not self._expired_pass(claim, group):
            return
        entries = claim.open_jobs()
        jobs: list[tuple[TicketJob, "Job"]] = []
        for entry in entries:
            job = self._decode(claim, entry)
            if job is not None:
                jobs.append((entry, job))
        if not jobs:
            return
        if self._refuse(claim, jobs):
            return
        if self._environment_held(claim, jobs):
            return
        try:
            load_s, loaded = self._load(jobs[0][1])
            self._warm_environments([job for _, job in jobs])
        except WarmStartFailed as exc:
            self._load_fault(
                claim, [e for e, _ in jobs], exc.error, jobs[0][1], label=exc.label
            )
            return
        except Exception as exc:
            self._load_fault(claim, [e for e, _ in jobs], exc, jobs[0][1])
            return
        queue = claim.queue
        cold = queue not in self._warm or loaded
        if cold:
            self._warm[queue] = 0
        group["load_s"], group["cold"], group["reload"] = load_s, cold, False
        if self._batchable(claim, jobs):
            self._run_batches(claim, jobs, group)
            return
        self._run_lone(claim, jobs, group)

    def _fits(self, job: "Job") -> bool:
        """Whether the time left in the allocation holds ``job``'s declared time, or else the
        call timeout; True when no end is known or neither is set"""
        if self.ends_at is None:
            return True
        resources = job.resources
        need = (
            resources.time
            if resources is not None and resources.time is not None
            else self.settings.call_timeout
        )
        return need is None or self.ends_at - time.time() >= need

    def _run_lone(
        self, claim: Claim, jobs: list[tuple[TicketJob, "Job"]], group: dict
    ) -> None:
        """Run the ticket's jobs one call each; before each, the checks a call has, and a job the
        time left does not hold recycles the worker, leaving it and the rest unrun"""
        for entry, job in jobs:
            if (
                self.stop.is_set()
                or self.recycle is not None
                or self._lost_claim(claim)
            ):
                return
            if not claim.lease.prove():
                self._abandon(claim, "its proof failed")
                return
            if not self._within_crash_budget(claim, entry, group):
                if group.get("stop"):
                    return
                continue
            if self._held_here(claim):
                return
            if not self._fits(job):
                self.recycle = f"the allocation ends before {job.name} could finish"
                return
            self._run_job(claim, entry, job, group)
            if self._lost_claim(claim) or group.get("stop"):
                if self._lost_claim(claim):
                    self._abandon(claim, "it was lost")
                return
            group["load_s"], group["cold"] = 0.0, False

    def _calibrate(self, sample: Sample) -> None:
        """Give ``sample`` to the calibration once: the jobs of one call share it"""
        if sample.key is None or self.calibration is None or sample is self._calibrated:
            return
        self._calibrated = sample
        try:
            self.calibration.record(sample)
        except OSError as err:
            logger.warning("could not record a sample: %s", err)

    @staticmethod
    def _batchable(claim: Claim, jobs: list[tuple[TicketJob, "Job"]]) -> bool:
        """Whether the ticket runs as batched calls: its ``batch`` is above 1 and each of its
        jobs is a Python task declared ``batched``"""
        from pydra.compose.python import PythonTask

        ceiling = claim.ticket.batch
        return bool(ceiling and ceiling >= 2) and all(
            isinstance(job.task, PythonTask) and type(job.task)._batched is not None
            for _, job in jobs
        )

    def _batch_size(self, claim: Claim, jobs: list[tuple[TicketJob, "Job"]]) -> int:
        """The size of the next call of ``jobs`` (one task, one residency): the ticket's
        ``batch``, or for a probing ticket the probe's size under it, from that task's calibration
        as it stands now."""
        ceiling = claim.ticket.batch
        if not claim.ticket.probe:
            return ceiling
        times: ty.Sequence = ()
        if self.calibration is not None:
            key = residency_key(claim.ticket.residency)
            times = self.calibration.times(
                key, hardware_of(self.cls), task_key(jobs[0][1].task)
            )
        return probe_batch(
            times, ceiling, self.settings.probe_samples, self.settings.probe_gain
        )

    @staticmethod
    def _groups(
        jobs: list[tuple[TicketJob, "Job"]],
    ) -> list[list[tuple[TicketJob, "Job"]]]:
        """The ticket's jobs by task class and residency, which alone share a call, each ordered
        by units (unknown last) so that a call pads little"""
        from pydra.engine import resident

        groups: dict[tuple, list[tuple[TicketJob, "Job"]]] = {}
        for entry, job in jobs:
            key = (type(job.task), resident.residency_digest(job))
            groups.setdefault(key, []).append((entry, job))
        for members in groups.values():
            members.sort(key=lambda p: (p[0].units is None, p[0].units or 0.0))
        return list(groups.values())

    def _run_batches(
        self, claim: Claim, jobs: list[tuple[TicketJob, "Job"]], group: dict
    ) -> None:
        """Run the ticket's jobs as batched calls through `_run_batch`, sizing each call when it
        is made (`_batch_size`), under the checks a lone job's call has; a call the time left
        does not hold recycles the worker, leaving it and the rest unrun."""
        for members in self._groups(jobs):
            while members:
                if (
                    self.stop.is_set()
                    or self.recycle is not None
                    or self._lost_claim(claim)
                ):
                    return
                if not claim.lease.prove():
                    self._abandon(claim, "its proof failed")
                    return
                if self._held_here(claim):
                    return
                size = self._batch_size(claim, members)
                call, members = members[:size], members[size:]
                call = [
                    (e, j)
                    for e, j in call
                    if self._within_crash_budget(claim, e, group)
                ]
                if group.get("stop"):
                    return
                if not call:
                    continue
                if not all(self._fits(j) for _, j in call):
                    self.recycle = (
                        "the allocation ends before the next call could finish"
                    )
                    return
                self._run_batch(claim, call, group)
                if self._lost_claim(claim) or group.get("stop"):
                    if self._lost_claim(claim):
                        self._abandon(claim, "it was lost")
                    return
                group["load_s"], group["cold"] = 0.0, False

    def _decode(
        self, claim: Claim, entry: TicketJob, attempt: str | None = None
    ) -> "Job | None":
        """The job a ticket entry names; None when its payload cannot be read. A storage error
        (``ESTALE``, ``EIO``) requeues the job as an infrastructure fault, bounded; any other
        (a digest mismatch, an untrusted directory, a payload that does not decode) is ``failed``.
        """
        from pydra.engine.portable.errors import EntryNotTrusted

        try:
            return read_payload(self.codec, entry.payload, self.store)
        except Exception as exc:
            logger.error("the payload of %s is unreadable: %r", entry.checksum, exc)
            fault = fault_of(exc, "pool", self.classify)
            if isinstance(exc, OSError) and not isinstance(exc, EntryNotTrusted):
                self._infrastructure(claim, [entry], fault, {"stop": False})
                return None
            current = claim.current(entry)
            if attempt is None and current is not None:
                attempt = current[1]["attempt"]
            if attempt is not None:
                claim.outcome(entry, attempt, "failed", fault=fault.to_json())
            return None

    def _refuse(self, claim: Claim, jobs: list[tuple[TicketJob, "Job"]]) -> bool:
        """Withdraw the ticket's jobs (reason ``refused``) when a class whose ``gpu_mem`` was unknown
        reads less device memory than one of them declares (RFC 0005 sections 3.3, 6).
        """
        if not self._filled_gpu_mem:
            return False
        share = self.cls.gpu_mem // self.cls.workers_per_device
        need = max(
            (
                parse_size(job.resources.gpu_mem) or 0
                for _, job in jobs
                if job.resources is not None and job.resources.gpus
            ),
            default=0,
        )
        if need <= share:
            return False
        logger.warning(
            "ticket %s needs %d bytes of device memory; this worker has %d: refused",
            claim.digest,
            need,
            share,
        )
        for entry, _ in jobs:
            current = claim.current(entry)
            if current is not None:
                claim.outcome(
                    entry,
                    current[1]["attempt"],
                    "withdrawn",
                    reason="refused",
                    memory=self.cls.gpu_mem,
                    need=need,
                )
        return True

    def _load(self, job: "Job") -> tuple[float, bool]:
        """Load the job's provided state into the process's resident set (and leave it resident);
        return the seconds taken and whether anything was loaded."""
        from pydra.engine import resident

        fields = resident.provided_fields(job.task)
        if not fields:
            return 0.0, False
        self._add_providers(job)
        rs = resident.process_set()
        keys = [resident.spec_key(job.task, f, n) for f, n in fields]
        fresh = any(k not in rs for k in keys)
        before = self._held_bytes() if fresh else None
        began, loaded = time.monotonic(), False
        with contextlib.ExitStack() as stack:  # every field in use until all are loaded
            for field, name in fields:
                provider = resident.find_provider(job, name)
                spec = getattr(job.task, field)
                key = resident.spec_key(job.task, field, name)
                loaded = loaded or key not in rs
                stack.enter_context(
                    rs.use(
                        key,
                        lambda p=provider, s=spec: p.load(s, resident.process_device()),
                        close=provider.close,
                        footprint=provider.footprint(spec),
                        measure=provider.measure,
                    )
                )
            charged = [rs.footprint(k) for k in keys]
        took = time.monotonic() - began
        if loaded:
            self._load_s[residency_key(keys)] = took
        if before is not None:
            after = self._held_bytes()
            gained = (
                None if a is None or b is None else max(0, a - b)
                for a, b in zip(after, before)
            )
            self._load_bytes[residency_key(keys)] = tuple(  # type: ignore[assignment]
                _larger(c, g) for c, g in zip(_charged_bytes(charged), gained)
            )
        return took, loaded

    def _warm_environments(self, jobs: ty.Sequence["Job"]) -> None:
        """Open the warm session of each (environment, reference) among ``jobs``' warm shell jobs
        (`_session_for`) and start it, or restart it once, bound to the union of their binding roots.
        A start that fails raises `WarmStartFailed` naming the environment's hold label, which the
        caller types a load fault of that label (RFC 0005 section 4.3 step 3)."""
        warm = [_Unresolved(job) for job in jobs if warm_shell_job(job)]
        touched: list[PoolSession] = []
        for job in warm:
            session = self._session_for(job)
            if session not in touched:
                touched.append(session)
        for session in touched:
            try:
                session.prepare(warm)
            except Exception as err:
                raise WarmStartFailed(err, session.label) from err

    def _session_for(self, job: "Job") -> PoolSession:
        """The session serving ``job``'s environment and reference, opened when there is none. An
        idle session of the same environment under another reference (a moved tag, an Lmod default)
        is closed first, and so is the least recently used idle session once
        ``settings.max_warm_sessions`` are open."""
        self._uses += 1
        for session in self.sessions:
            if session.accepts(job):
                session.used = self._uses
                return session
        for session in list(self.sessions):
            if session.environment == job.environment and not session.busy:
                self._drop(session)
        while len(self.sessions) >= self.settings.max_warm_sessions:
            idle = [s for s in self.sessions if not s.busy]
            if not idle:
                break
            self._drop(min(idle, key=lambda s: s.used))
        ref = job.resolved if job.resolves_reference else job.environment.resolve()
        session = PoolSession(
            job.environment,
            (ref.key, ref.run),
            device=self._device(),
            roots=self.cls.mounts,
        )
        session.used = self._uses
        session.label = warm_environment_label(job)
        block = serving(session, close=False)
        block.__enter__()
        self._serving[id(session)] = block
        self.sessions.append(session)
        return session

    def _drop(self, session: PoolSession) -> None:
        """Stop serving ``session`` and close its environment."""
        self.sessions.remove(session)
        block = self._serving.pop(id(session), None)
        if block is not None:
            block.__exit__(None, None, None)
        self._close_handle(session)

    def _close_handle(self, session: PoolSession) -> bool:
        """Close ``session``'s handle directly, not through the session, whose lock a call abandoned
        in flight may hold; the session's next job starts it again. Whether it closed cleanly.
        """
        handle = session.handle
        if handle is None:
            return True
        try:
            handle.close()
        except Exception as err:
            logger.warning(
                "closing the warm environment %s failed: %r", session.environment, err
            )
            return False
        return True

    def _close_environments(self) -> None:
        """Close every warm session's environment (`_close_handle`); the next job of one starts it
        again."""
        for session in self.sessions:
            self._close_handle(session)

    def _held_bytes(self) -> tuple[int | None, int | None]:
        """The host resident bytes and the device bytes of this worker's own processes (itself and
        its providers' process groups), now; host None when any of them cannot be read.
        """
        from pydra.workers.pool import samples

        device = self.device_memory() if self.cls.device == "cuda" else None
        host = self.memory()[0]
        for pid in self._own_pids():
            if host is None:
                break
            if pid != os.getpid():
                rss = samples.process_rss(pid)
                host = None if rss is None else host + rss
        return host, device

    def _own_pids(self) -> list[int]:
        """This process and the processes its resident providers started."""
        from pydra.engine import resident

        pids = {os.getpid()}
        for _, obj in resident.process_set().items():
            group = getattr(obj, "group", None)
            members = getattr(group, "members", None)
            if callable(members):
                with contextlib.suppress(Exception):
                    pids.update(members())
        return sorted(pids)

    def _own_device_memory(self) -> int | None:
        return device_memory(self._own_pids())

    def _add_providers(self, job: "Job") -> None:
        submitter = job.submitter
        if submitter is not None and self.providers:
            own = tuple(submitter.providers)
            if not own or own[: len(self.providers)] != self.providers:
                submitter.providers = (*self.providers, *own)

    def _load_fault(
        self,
        claim: Claim,
        entries: list[TicketJob],
        exc: BaseException,
        job: "Job | None" = None,
        label: str | None = None,
    ) -> None:
        """A load failed: a resource fault is kept as an `UnfitRecord` (`_unfit`) and moves the
        ticket's jobs up the ladder (`_resource`); anything else is one infrastructure fault of the
        residency (`_infrastructure`), or of the warm environment whose hold label is ``label``. The
        claim is released."""
        fault = fault_of(exc, "load", self.classify)
        logger.error("loading the residency of %s failed: %r", claim.digest, exc)
        if fault.kind == "resource":
            if fault.reason == "oom":
                self._unfit(claim, exc, job)
            self._resource(claim, entries, fault, "load")
        else:
            self._infrastructure(
                claim, entries, fault, {"stop": False}, phase="load", label=label
            )
        self._release(claim)

    def _unfit(self, claim: Claim, exc: BaseException, job: "Job | None") -> None:
        """Keep a load of the ticket's residency that ran out of memory as an `UnfitRecord`: the
        memory `pydra.workers.pool.faults.oom_resource` names; the grant is the class's host
        memory, or its share of a device; the code is the providers' versions.
        """
        key = residency_key(claim.ticket.residency)
        if key is None:
            return
        resource = _faults.oom_resource(exc, bool(self.cls.gpus))
        if resource == "host":
            grant = self.cls.mem
        else:
            grant = (
                None
                if self.cls.gpu_mem is None
                else self.cls.gpu_mem // self.cls.workers_per_device
            )
        code = None if job is None else code_of(job, self.providers)
        if code is None:
            logger.warning(
                "an out-of-memory load of %s is not recorded: its providers' versions cannot "
                "be read here, and a record of no code would never bind",
                claim.digest,
            )
            return
        record = UnfitRecord(
            key, resource, grant, self.cls.name, code, worker=self.token
        )
        if self.calibration is None:
            return
        try:
            self.calibration.record(record)
        except OSError as err:
            logger.warning("could not record an unfit load: %s", err)

    def _gap(self, fault: FaultRecord) -> None:
        """Report an unclassified exception from the pool's machinery, once per type."""
        if fault.gap and fault.type not in self._gaps:
            self._gaps.add(fault.type)
            logger.warning(
                "unclassified %s at %s, typed an infrastructure fault (a gap in the "
                "classifier): %s",
                fault.type,
                fault.phase,
                fault.message,
                extra={"event": "gap", "type": fault.type},
            )

    def _infrastructure(
        self,
        claim: Claim,
        entries: list[TicketJob],
        fault: FaultRecord,
        group: dict,
        sample: Sample | None = None,
        phase: str = "call",
        label: str | None = None,
    ) -> str:
        """One infrastructure fault of the ticket's residency at ``phase`` (``call`` or ``load``), or
        of the warm environment ``label`` names: below the budget its jobs are requeued, uncharged,
        each under a ``restart`` generation written now; at it the residency or the environment is
        held (`_count_fault`). The caller releases the ticket. Return ``"held"`` or ``"stopped"``.
        """
        group["stop"] = True
        entries = [e for e in entries if claim.current(e) is not None]
        if not entries:
            return "stopped"
        return self._count_fault(
            claim,
            fault,
            phase,
            requeue=entries,
            group=group,
            sample=sample,
            label=label,
        )

    def _count_fault(
        self,
        claim: Claim,
        fault: FaultRecord,
        phase: str,
        *,
        requeue: list[TicketJob],
        group: dict,
        sample: Sample | None = None,
        label: str | None = None,
    ) -> str:
        """Record an infrastructure fault of the ticket's residency for the newest coordinator epoch,
        or of the warm environment whose hold label is ``label`` (a failed warm start).
        Below ``infrastructure_replacements`` faults in that epoch, ``requeue``'s jobs are requeued
        under ``restart`` generations; at it the residency (or the environment) is held on its queue
        (``held-<epoch>-<label>``), remembered by this worker so that no gathered ticket of it runs,
        and every open job of the ticket is settled ``held`` with a reason naming the residency and
        the latest cause, and ``hold`` naming the label (RFC 0005 section 6). A held environment
        holds only the tickets with a job of it (`_environment_held`)."""
        self._gap(fault)
        epochs = self.pool.epochs()
        epoch = epochs[-1] if epochs else 1
        what = "residency" if label is None else "warm environment"
        label = label or claim.ticket.residency_label
        budget = self.faults.infrastructure_replacements
        count = self.pool.infrastructure_fault(
            claim.queue,
            epoch,
            label,
            {
                "fault": fault.to_json(),
                "phase": phase,
                "ticket": claim.digest,
                "worker": self.token,
            },
        )
        if count < budget:
            for entry in requeue:
                claim.restart(entry, phase=phase)
            logger.warning(
                "infrastructure fault %d of %s %s on %r in epoch %d at %s: %s: %s%s",
                count,
                what,
                label,
                claim.queue,
                epoch,
                phase,
                fault.type,
                fault.message,
                "; requeued" if requeue else "",
            )
            return "stopped"
        self.pool.hold(claim.queue, epoch, label)
        reason = (
            f"{what} {label} held on queue {claim.queue!r} after {count} infrastructure "
            f"faults in coordinator epoch {epoch} (the budget is {budget}); the latest, at "
            f"{phase}: {fault.type}: {fault.message}"
        )
        logger.error(reason, extra={"event": "held", "residency": label})
        self._holds[(claim.queue, label)] = (epoch, reason, fault)
        group["stop"] = True
        faulted = {e.key for e in requeue}
        for entry in claim.open_jobs():
            current = claim.current(entry)
            if current is None:
                continue
            fields = {"reason": reason, "fault": fault.to_json(), "hold": label}
            if sample is not None and entry.key in faulted:
                self._settle(
                    claim, entry, current[1]["attempt"], "held", sample, **fields
                )
            else:
                claim.outcome(entry, current[1]["attempt"], "held", **fields)
        return "held"

    def _environment_held(
        self, claim: Claim, jobs: list[tuple[TicketJob, "Job"]]
    ) -> bool:
        """Whether a job of the ticket runs in a warm environment held on its queue (by any worker,
        in the newest coordinator epoch, until ``pydracli pool release-hold`` lifts the label); if
        so settle the ticket's open jobs ``held``, unrun and unloaded. A ticket with no job of a held
        environment runs: a broken image holds only its own tickets, never the class's other work.
        """
        labels = {warm_environment_label(job) for _, job in jobs} - {None}
        if not labels:
            return False
        hit = sorted(labels & set(self.pool.holds(claim.queue)))
        if not hit:
            return False
        label = hit[0]
        own = self._holds.get((claim.queue, label))
        reason = (
            own[1]
            if own is not None
            else f"warm environment {label} held on queue {claim.queue!r} after repeated "
            "failed starts"
        )
        fields: dict[str, ty.Any] = {"reason": reason, "hold": label}
        if own is not None:
            fields["fault"] = own[2].to_json()
        for entry in claim.open_jobs():
            current = claim.current(entry)
            if current is not None:
                claim.outcome(entry, current[1]["attempt"], "held", **fields)
        return True

    def _held_here(self, claim: Claim) -> bool:
        """Whether this worker held the claim's residency in the newest coordinator epoch and the
        hold mark still stands (``pydracli pool release-hold`` lifts it); if so settle the claim's
        open jobs ``held``, unrun and unloaded."""
        key = (claim.queue, claim.ticket.residency_label)
        found = self._holds.get(key)
        if found is None:
            return False
        epoch, reason, fault = found
        if key[1] not in self.pool.holds(claim.queue, epoch):  # lifted by release-hold
            del self._holds[key]
            return False
        for entry in claim.open_jobs():
            current = claim.current(entry)
            if current is not None:
                claim.outcome(
                    entry,
                    current[1]["attempt"],
                    "held",
                    reason=reason,
                    fault=fault.to_json(),
                )
        return True

    def _serve_stored(
        self,
        claim: Claim,
        entry: TicketJob,
        attempt: ty.Callable[[], str | None],
        group: dict,
        job: "Job | None" = None,
    ) -> Served:
        """Settle ``entry`` ``done`` (served) if the store holds a result for its job (RFC 0005
        section 5.5: a taker looks the job up first): the job (``job``, else its payload) is looked
        up with ``outputs=()``, and the entry served is recorded as its commit (`record_served`)
        under the attempt ``attempt()`` gives (None: nothing is written). ``MISS``, with no attempt
        taken, when the store holds no result or cannot be read; ``UNRECORDED`` when the record
        cannot be written, the job then given to `_infrastructure` (``group`` is stopped).
        """
        if job is None:
            with contextlib.suppress(Exception):
                job = read_payload(self.codec, entry.payload, self.store)
        if job is None or job.store is None or not job.store.finds:
            return Served.MISS
        try:
            result = job.accept_found(job.store.find(job, outputs=()))
        except Exception:
            return Served.MISS
        if result is None:
            return Served.MISS
        settle = attempt()
        if settle is None:
            return Served.SERVED
        job.attempt, job._work_dir_memo = settle, None
        try:
            job.store.record_served(job, result)
        except Exception as exc:
            fault = FaultRecord("infrastructure", type(exc).__name__, str(exc), "call")
            self._infrastructure(claim, [entry], fault, group)
            return Served.UNRECORDED
        claim.outcome(entry, settle, "done", served=True)
        return Served.SERVED

    def _within_crash_budget(self, claim: Claim, entry: TicketJob, group: dict) -> bool:
        crashes = self.pool.charges(*entry.key)["crashes"]
        if crashes < self.faults.crashes_charged:
            return True
        current = claim.current(entry)
        if (
            current is not None
            and self._serve_stored(
                claim, entry, lambda: _current_attempt(claim, entry), group
            )
            is not Served.MISS
        ):
            return False
        if current is not None:
            claim.outcome(
                entry,
                current[1]["attempt"],
                "failed",
                fault=FaultRecord(
                    "content",
                    "JobCrashedWorker",
                    f"the job's workers were lost {crashes} times",
                    "call",
                ).to_json(),
            )
        return False

    # -- one call ------------------------------------------------------------------------------

    def _run_job(self, claim: Claim, entry: TicketJob, job: "Job", group: dict) -> str:
        """Run one job as a call of one through the bisection engine, retried up to
        ``content_attempts``, and settle it; return what became of it: ``done``, ``failed``,
        ``moved``, ``held``, ``lost``, ``expired`` or ``stopped`` (released unsettled).

        Only the task's own exception and a load's are typed by the classifier. An `Exception` from
        the pool's machinery around the call (starting the attempt, the call record, the sample) is
        an infrastructure fault of the residency; a `BaseException` from it propagates.
        """
        tries = 0
        while True:
            tries += 1
            state: dict[str, ty.Any] = {
                # every attempt after the first runs a freshly decoded job
                "fresh": tries > 1,
                "attempt": None,
                "sample": None,
                "verdict": None,
            }

            def call(batch: list[TicketJob], state=state) -> list:
                [item] = batch
                try:
                    attempt = claim.start(item, self.token)
                    if attempt is None:  # superseded or withdrawn: nothing is written
                        raise Abandon("superseded")
                    current = job
                    if state["fresh"]:
                        current = self._decode(claim, item, attempt)
                        if current is None:
                            raise Abandon("unreadable")
                    state["fresh"], state["attempt"] = True, attempt
                except Abandon:
                    raise
                except Exception as exc:
                    raise _machinery(exc)
                try:
                    _, loaded = self._load(current)
                    # a warm environment closed, spent or reloaded since the ticket's start is
                    # started here, on the loop thread, as a load: never inside the call
                    self._warm_environments([current])
                except WarmStartFailed as exc:
                    raise attach(exc, fault_of(exc.error, "load", self.classify))
                except Exception as exc:
                    raise attach(exc, fault_of(exc, "load", self.classify))
                if loaded:  # a reload after a fault: this call is cold
                    group["cold"] = True
                    self._warm[claim.queue] = 0
                try:
                    ran = self._invoke(claim, item, current, attempt, group)
                except Exception as exc:
                    raise _machinery(exc)
                if isinstance(ran, str):
                    state["verdict"] = ran
                    raise Abandon(ran)
                done, state["sample"] = ran
                if done.error is None:
                    return [done.result]
                if isinstance(done.error, Exception):
                    raise done.error
                # the task's own KeyboardInterrupt or SystemExit is its content fault
                raised = RuntimeError(f"{type(done.error).__name__}: {done.error}")
                raise raised from done.error

            survived: list[FaultRecord] = []
            try:
                [settled] = engine.bisect(
                    [entry],
                    call,
                    classify=self._classify_call,
                    reload=lambda fault: self._reload(group),
                    lost=lambda item: self.pool.charges(*item.key)["crashes"],
                    crashes_charged=self.faults.crashes_charged,
                    survived=survived.append,
                )
            except Abandon:
                return state["verdict"] or "stopped"
            except Exception as exc:
                record = attached(exc)
                if record is None or record.phase != "load":
                    raise
                # a load inside the call: never split or retried; every open job of the ticket
                self._load_fault(
                    claim,
                    claim.open_jobs() or [entry],
                    exc,
                    job,
                    label=exc.label if isinstance(exc, WarmStartFailed) else None,
                )
                group["stop"] = True
                return "stopped"
            verdict = self._settle_job(claim, entry, settled, state, group, tries)
            for fault in survived:
                self._survived(claim, fault, group)
            if verdict != "retry":
                return verdict

    def _settle_job(
        self,
        claim: Claim,
        entry: TicketJob,
        settled: "engine.Settled",
        state: dict,
        group: dict,
        tries: int,
    ) -> str:
        """Settle one job the engine settled; ``retry`` for a content fault with attempts left."""
        attempt, sample, fault = state["attempt"], state["sample"], settled.fault
        if fault is None:
            return self._settle(claim, entry, attempt, "done", sample)
        if settled.charged or fault.kind not in (
            "content",
            "resource",
            "infrastructure",
        ):
            return self._settle(
                claim, entry, attempt, "failed", sample, fault=fault.to_json()
            )
        if fault.kind == "content":
            if tries < self.faults.content_attempts:
                return "retry"
            return self._settle(
                claim, entry, attempt, "failed", sample, fault=fault.to_json()
            )
        if fault.kind == "resource":
            self._resource(claim, [entry], fault, "call")
            return "moved"
        return self._infrastructure(claim, [entry], fault, group, sample)

    def _run_batch(
        self, claim: Claim, members: list[tuple[TicketJob, "Job"]], group: dict
    ) -> None:
        """Run ``members`` as one batched call through the bisection engine, retried per job up to
        ``content_attempts``, and settle each job on its own (RFC 0005 section 4.4).

        A call starts each job's attempt (a job superseded or withdrawn meanwhile is left out,
        nothing written), loads the residency, then runs the task's ``batched`` once and each job's
        ``Job.run`` with its element (`_invoke_batch`), so every job keeps its own checksum, work
        directory, audit, stored result and outcome. A crash or a resource fault of the whole call is
        bisected by the engine, a half that completed keeping its results; an exception element is
        that job's content fault. A call that ended without a verdict (lost, expired, stopped)
        settles nothing.
        """
        tries = 0
        used: set = set()  # jobs whose decoded object a call already ran
        pending = self._unserved(claim, members, group)
        while pending:
            tries += 1
            jobs = {e.key: j for e, j in pending}
            attempts: dict = {}
            samples: dict = {}
            verdict: list[str] = []

            def call(batch: list[TicketJob], jobs=jobs, attempts=attempts) -> list:
                started = []
                out: list = [_SKIPPED] * len(batch)
                try:
                    for i, item in enumerate(batch):
                        attempt = claim.start(item, self.token)
                        if (
                            attempt is None
                        ):  # superseded or withdrawn: nothing is written
                            continue
                        current = jobs[item.key]
                        if item.key in used:
                            current = self._decode(claim, item, attempt)
                            if current is None:
                                continue
                        used.add(item.key)
                        attempts[item.key] = attempt
                        started.append((i, item, current, attempt))
                except Exception as exc:
                    raise _machinery(exc)
                if not started:
                    return out
                try:
                    _, loaded = self._load(started[0][2])
                except Exception as exc:
                    raise attach(exc, fault_of(exc, "load", self.classify))
                if loaded:  # a reload after a fault: this call is cold
                    group["cold"] = True
                    self._warm[claim.queue] = 0
                try:
                    ran = self._invoke_batch(claim, started, group)
                except Exception as exc:
                    raise _machinery(exc)
                if isinstance(ran, str):
                    verdict.append(ran)
                    raise Abandon(ran)
                done, sampled = ran
                if (
                    done.error is not None
                ):  # the whole call raised: its record is attached
                    raise done.error
                for (i, item, _, _), (result, error) in zip(started, done.result):
                    samples[item.key] = sampled
                    out[i] = result if error is None else error
                return out

            survived: list[FaultRecord] = []
            entries = [e for e, _ in pending]
            try:
                settled = engine.bisect(
                    entries,
                    call,
                    classify=self._classify_call,
                    reload=lambda fault: self._reload(group),
                    lost=lambda item: self.pool.charges(*item.key)["crashes"],
                    crashes_charged=self.faults.crashes_charged,
                    survived=survived.append,
                )
            except Abandon:
                return
            except Exception as exc:
                record = attached(exc)
                if record is None or record.phase != "load":
                    raise
                # a load inside the call: never split or retried; every open job of the ticket
                self._load_fault(
                    claim, claim.open_jobs() or entries, exc, pending[0][1]
                )
                group["stop"] = True
                return
            retry = []
            # the jobs that completed first, so that a fault that holds the residency settles
            # only the jobs it leaves open
            order = sorted(
                zip(pending, settled), key=lambda pair: pair[1].fault is not None
            )
            faulted: list[TicketJob] = (
                []
            )  # jobs of the call with an infrastructure fault
            fault, sample = None, None
            for (entry, job), one in order:
                if one.value is _SKIPPED and one.fault is None:
                    continue
                if self._lost_claim(claim):
                    break
                state = {
                    "attempt": attempts.get(entry.key),
                    "sample": samples.get(entry.key),
                }
                if state["attempt"] is None:
                    continue
                if (
                    one.fault is not None
                    and one.fault.kind == "infrastructure"
                    and not one.charged
                ):
                    faulted.append(entry)
                    fault, sample = one.fault, state["sample"]
                    continue
                if self._settle_job(claim, entry, one, state, group, tries) == "retry":
                    retry.append((entry, job))
            if faulted and not self._lost_claim(claim):
                # one call's infrastructure faults are one fault of the residency
                self._infrastructure(claim, faulted, fault, group, sample)
            for fault in survived:
                self._survived(claim, fault, group)
            if group.get("stop") or self._lost_claim(claim):
                return
            pending = retry

    def _unserved(
        self, claim: Claim, members: list[tuple[TicketJob, "Job"]], group: dict
    ) -> list[tuple[TicketJob, "Job"]]:
        """``members`` less each job the store already holds a result for (find before run, RFC
        0005 section 5.5), which settles ``done`` (served) under its current attempt and is left
        out of the batched call; a job to be rerun is always run. Empty once a serve's record
        failed (``group`` is stopped)."""
        left = []
        for entry, job in members:
            if job.rerun:
                left.append((entry, job))
                continue
            served = self._serve_stored(
                claim, entry, lambda e=entry: _current_attempt(claim, e), group, job
            )
            if served is Served.UNRECORDED:
                return []
            if served is Served.MISS:
                left.append((entry, job))
        return left

    def _invoke_batch(
        self,
        claim: Claim,
        started: list[tuple[int, TicketJob, "Job", str]],
        group: dict,
    ) -> "tuple[_Call, Sample] | str":
        """Run the started jobs as one batched call: the call record naming every job before, its
        deadline (the sum of the jobs' times) sent to the beater, ``done`` after. On the call thread
        the task's ``batched`` runs once on the jobs' inputs, then each job's ``Job.run`` with its
        element, each job proving the claim before its own publish. ``_Call.result`` is one
        ``(result, error)`` per job; ``_Call.error`` is set, with its fault attached, when the
        batched call raised a crash, a resource fault or any fault other than content as a whole (a
        content raise is every job's element). Return the call and the call's sample (shared by its
        jobs), or ``lost``, ``expired`` or ``stopped``."""
        size = len(started)
        listed = []
        limits: list[float | None] = []
        for index, (_, entry, job, attempt) in enumerate(started):
            job.attempt = attempt
            job._work_dir_memo = None
            job.chdir = False
            job.claim = claim.lease
            job.served_outputs = () if self.settings.by_reference else None
            job.batched_element = None
            self._add_providers(job)
            job.pool_facts = self.pool_facts(
                claim,
                entry,
                job,
                attempt,
                group,
                batch=(size, index),
                batched=type(job.task)._batched,
            )
            listed.append(
                {
                    "checksum": entry.checksum,
                    "fingerprint": entry.fingerprint,
                    "attempt": attempt,
                }
            )
            limits.append(self._time_limit(job))
        limit = None if any(t is None for t in limits) else sum(limits)
        jobs = [job for _, _, job, _ in started]

        def batched() -> list:
            return self._batched_call(jobs)

        units = [entry.units for _, entry, _, _ in started]
        padded = (
            None if any(u is None for u in units) else max(units) * size  # type: ignore
        )
        return self._call(
            claim,
            started[0][1],
            jobs[0],
            listed,
            limit,
            group,
            batched,
            size=size,
            units=padded,
        )

    def _batched_call(self, jobs: list["Job"]) -> list:
        """On the call thread: the task's ``batched`` on the jobs' inputs (each a list, a provided
        field the one state they share), then each job's ``Job.run`` with its element. A content
        raise of the whole call, or a return of the wrong length, is every job's element; any other
        raise propagates with its fault attached."""
        from pydra.compose.python import batched_inputs
        from pydra.engine import resident

        first = jobs[0]
        try:
            with resident.bound(first) as provided:
                elements = list(
                    type(first.task)._batched(
                        **batched_inputs([job.task for job in jobs], provided)
                    )
                )
        except BaseException as exc:  # noqa: B036 - typed below, or every job's element
            if isinstance(exc, Exception):
                fault = fault_of(exc, "call", self._classify_call)
                if fault.kind != "content" or fault.crash or fault.phase == "load":
                    raise attach(exc, fault)
            elements = [exc] * len(jobs)
        if len(elements) != len(jobs):
            mismatch = ValueError(
                f"a batched call of {len(jobs)} jobs returned {len(elements)} elements"
            )
            elements = [mismatch] * len(jobs)
        results: list[tuple[ty.Any, BaseException | None]] = []
        for job, element in zip(jobs, elements):
            job.batched_element = (element,)
            try:
                results.append((job.run(rerun=job.rerun), None))
            except LeaseLost:
                raise  # the claim is lost: no job after this one publishes either
            except BaseException as exc:  # noqa: B036 - that job's own error
                if isinstance(exc, Exception) and not _raised_from(exc, element):
                    # raised by the job's own run, not its element: typed as a lone call's is
                    attach(exc, fault_of(exc, "call", self._classify_call))
                results.append((None, exc))
            finally:
                job.batched_element = None
        return results

    def _survived(self, claim: Claim, fault: FaultRecord, group: dict) -> None:
        """A crash whose job completed afterwards: an infrastructure fault of the residency, charged
        to no job; at the budget the residency is held."""
        self._count_fault(claim, fault, "call", requeue=[], group=group)

    def _invoke(
        self, claim: Claim, entry: TicketJob, job: "Job", attempt: str, group: dict
    ) -> "tuple[_Call, Sample] | str":
        """Run one job as one call under ``attempt``: the call record before, ``done`` after, its
        deadline sent to the beater. Return the call and its sample, or what ended it without a
        verdict: ``lost``, ``expired`` or ``stopped`` (released unsettled)."""
        job.attempt = attempt
        job._work_dir_memo = None
        job.chdir = False
        job.claim = claim.lease
        job.served_outputs = () if self.settings.by_reference else None
        self._add_providers(job)
        job.pool_facts = self.pool_facts(claim, entry, job, attempt, group)
        listed = [
            {
                "checksum": entry.checksum,
                "fingerprint": entry.fingerprint,
                "attempt": attempt,
            }
        ]
        return self._call(
            claim,
            entry,
            job,
            listed,
            self._time_limit(job),
            group,
            None,
            size=1,
            units=entry.units,
        )

    def _time_limit(self, job: "Job") -> float | None:
        """The job's share of a call's deadline: its declared ``time``, else ``call_timeout``."""
        if job.resources is not None and job.resources.time:
            return float(job.resources.time)
        return self.settings.call_timeout

    def _call(
        self,
        claim: Claim,
        entry: TicketJob,
        job: "Job",
        listed: list[dict],
        limit: float | None,
        group: dict,
        fn: ty.Callable[[], ty.Any] | None,
        *,
        size: int,
        units: float | None,
    ) -> "tuple[_Call, Sample] | str":
        """Run one call of the jobs ``listed`` (``fn``, or ``job.run``): the call record before,
        ``done`` after, the deadline ``limit`` seconds (plus ``timeout_grace``) away sent to the
        beater. Return the call and its sample, or ``lost``, ``expired`` or ``stopped``.
        """
        self._seq += 1
        seq = self._seq
        token_dir = claim.lease.token_dir
        deadline = (
            None if limit is None else time.time() + limit + self.settings.timeout_grace
        )
        payload = None
        if deadline is not None:
            payload = expiry_payload(
                self.pool.path, self.settings.lease, claim.queue, claim.digest, listed
            )
        self.pool.write_call(
            self.token,
            seq,
            {
                "seq": seq,
                "queue": claim.queue,
                "ticket": claim.digest,
                "jobs": listed,
                "deadline": deadline,
                "ends_with_worker": job.ends_with_worker,
                "uuid": uuid.uuid4().hex,
            },
        )
        if deadline is not None:
            with contextlib.suppress(BeaterDead):  # then the loop enforces it
                self.client.deadline(token_dir, deadline, payload)
        metered = self.meter.start(self._own_pids())
        call = self._run_call(claim, job, deadline, payload, fn)
        try:
            peaks = self.meter.stop(metered)
        except Exception:
            peaks = (None, None)
        if call.abandoned and self.stop.is_set() and not call.expired:
            claim.drained(entry, self.token)
        if not call.abandoned:
            self.pool.call_done(self.token, seq)
            if deadline is not None and not call.expired:
                with contextlib.suppress(BeaterDead, ValueError):
                    if self.client.deadline(token_dir, None):
                        # it passed as the call ended: the beater wrote the outcomes
                        call.expired = True
                        self.recycle = self.recycle or "a call passed its deadline"
                        self._ack_expired(token_dir)
        if call.abandoned or (self.stop.is_set() and call.error is not None):
            group["stop"] = True
            return "stopped"
        if call.expired:
            return "expired"
        if call.lost or isinstance(call.error, LeaseLost) or self._lost_claim(claim):
            self._lost.add(token_dir)
            return "lost"
        self._warm[claim.queue] = self._warm.get(claim.queue, 0) + 1
        return call, self._sample(
            claim,
            entry,
            call.wall,
            group,
            peaks,
            size=size,
            units=units,
            task=task_key(job.task),
        )

    def pool_facts(
        self,
        claim: Claim,
        entry: TicketJob,
        job: "Job",
        attempt: str,
        group: dict,
        batch: tuple[int, int] = (1, 0),
        batched: ty.Callable | None = None,
    ) -> dict:
        """The ``pool`` section of the call's execute context (``pool-facts@1``, RFC 0005 section 8),
        from state this worker already holds: the worker, its host and class, the pool attempt, the
        hardware it read at start, each resident's key, provider and version with whether this call
        loaded it, the batch (its size, the job's index in it and, for a batched call, the batched
        function that ran) and the job's survived losses. The
        job's `PortableStore` records it in the execute context when its identity lists ``pool`` in
        ``recorded_only``; the job sends it to its audit and ``Result.runtime`` in any case.
        """
        from pydra.engine import resident

        cold = bool(group.get("cold", False))
        since = self._warm.get(claim.queue, 0)  # reset to 0 by the load of a cold call
        residency = []
        key = residency_key(claim.ticket.residency)
        load_s = self._load_s.get(key) if key is not None else None
        for field, name in resident.provided_fields(job.task):
            try:
                version: str | None = str(resident.find_provider(job, name).version())
            except Exception:
                version = None
            residency.append(
                {
                    "key": resident.spec_key(job.task, field, name).digest(),
                    "kind": "provider",
                    "name": name,
                    "version": version,
                    "state": "cold" if cold else "warm",
                    "since_load": since,
                    "load_s": None if load_s is None else round(load_s, 6),
                }
            )
        if warm_shell_job(job):
            residency.insert(0, self._environment_fact(job))
        hw = self._hardware or HardwareClass()
        gpu = hw.gpus[0] if hw.gpus else None
        return {
            "scheme": "pool-facts@1",
            "worker": self.token,
            "host": _host_token(),
            "class": self.cls.name,
            "attempt": attempt,
            "hardware": {
                "device": self.cls.device,
                "name": None if gpu is None else gpu.product,
                "memory_mib": (
                    None if gpu is None or gpu.memory is None else gpu.memory // 2**20
                ),
                "compute_capability": None if gpu is None else gpu.compute_capability,
                "cpus": hw.cpus,
            },
            "residency": residency,
            "batch": _batch_fact(batch, batched),
            "losses_survived": self._losses(claim, entry),
        }

    @staticmethod
    def _environment_fact(job: "Job") -> dict:
        """The ``environment`` entry of a warm shell job's pool facts, keyed by the reference the job
        carries (never resolved here); `PoolSession` fills in how the call ran."""
        from pydra.engine.resident import ResidentKey

        env = job.environment
        try:
            name = env.plugin_name()
            ref = job.resolved if job.resolves_reference else env.resolve()
            key: str | None = ResidentKey("environment", name, ref.key).digest()
        except Exception:
            name, key = type(env).__name__, None
        return {
            "key": key,
            "kind": "environment",
            "name": name,
            "version": None,
            "state": "cold",
            "since_load": 0,
            "load_s": None,
            "run": "cold",
        }

    def _losses(self, claim: Claim, entry: TicketJob) -> int:
        """The takeovers the job survived: its generations caused by one, listed only when its current
        generation is not its first put."""
        current = claim.current(entry)
        if current is not None and current[1].get("cause") == "put":
            return 0
        return sum(
            1
            for _, r in self.pool.generations(*entry.key)
            if r.get("cause") == "takeover"
        )

    def _run_call(
        self,
        claim: Claim,
        job: "Job",
        deadline: float | None = None,
        payload: dict | None = None,
        fn: ty.Callable[[], ty.Any] | None = None,
    ) -> _Call:
        """Run ``fn`` (default ``job.run``) on a thread; meanwhile prove the claim every renewal
        interval, act on the beater's ``lost`` and ``expired``, and on SIGTERM wait ``drain_s``
        before abandoning.

        The beater is pinged every renewal interval. While the beater is dead the claim is not proved,
        and once the call's ``deadline`` passes its ``expired`` outcomes are written here
        (`pool_expire`) and the call is abandoned, so the worker recycles.
        """
        call = _Call()
        done = threading.Event()
        token_dir = claim.lease.token_dir

        def target() -> None:
            try:
                call.result = fn() if fn is not None else job.run(rerun=job.rerun)
            except BaseException as exc:  # noqa: B036 - reported to the worker's loop
                call.error = exc
            finally:
                done.set()
                self._wake.set()

        began = time.monotonic()
        thread = threading.Thread(target=target, name="pydra-pool-call", daemon=True)
        thread.start()
        interval = self.settings.lease.renew_interval
        proved, drain_until = time.monotonic(), None
        while not done.is_set():
            wait = interval
            if drain_until is not None:  # wake when the drain is over
                wait = max(0.0, min(interval, drain_until - time.monotonic()))
            self._wake.wait(wait)
            self._wake.clear()
            if done.is_set():
                break
            beaten = self._ping(interval)
            if not call.lost and self._lost_claim(claim):
                call.lost = True
                self._stop_call()
            elif not call.lost and beaten and time.monotonic() - proved >= interval:
                proved = time.monotonic()
                if not claim.lease.prove():
                    call.lost = True
                    self._stop_call()
            if (
                not beaten
                and not call.expired
                and deadline is not None
                and time.time() >= deadline
            ):
                self._expire_here(token_dir, payload)
                call.expired = True
                call.abandoned = True
                break
            if not call.expired and token_dir in self._expired:
                call.expired = True
                self.recycle = self.recycle or "a call passed its deadline"
                if self._stop_call():
                    self._ack_expired(token_dir)
            if self.stop.is_set():
                if drain_until is None:
                    drain_until = time.monotonic() + self.settings.drain_s
                elif time.monotonic() >= drain_until:
                    self._stop_call()  # the drain is over: stop what can be stopped
                    call.abandoned = True
                    break
        call.wall = time.monotonic() - began
        if token_dir in self._expired:
            call.expired = True
            if done.is_set():
                self._ack_expired(
                    token_dir
                )  # the call has ended: nothing for the beater to kill
        return call

    def _ping(self, interval: float) -> bool:
        """Whether the beater answers (at most one ping per renewal interval)."""
        if self.client is None or not self.client.alive:
            return False
        now = time.monotonic()
        if now - self._pinged < interval:
            return True
        self._pinged = now
        try:
            self.client.ping(
                interval
            )  # a miss is not a death: PING_MISSES in a row are
        except BeaterDead as err:
            self.recycle = self.recycle or f"the beater died: {err}"
            return False
        return True

    def _expire_here(self, token_dir: Path, payload: dict | None) -> None:
        """The beater is dead and the call passed its deadline: write its ``expired`` outcomes in
        this process, leave the claim unproved to go stale, and recycle."""
        from pydra.workers.pool.beater import pool_expire

        if payload is not None:
            try:
                pool_expire(token_dir, payload)
            except Exception as err:  # the claim goes stale all the same
                logger.error("writing the expired outcomes failed: %s", err)
        self._expired.add(Path(token_dir))
        self.recycle = self.recycle or "a call passed its deadline with the beater dead"
        self._stop_call()

    def _ack_expired(self, token_dir: Path) -> None:
        with contextlib.suppress(BeaterDead, ValueError):
            self.client.ack_expired(token_dir)

    def _stop_call(self) -> bool:
        """Stop the call in flight where it runs in a process-owning provider's process: stop each
        such provider's group and evict it from the process's resident set, so the next job loads
        afresh rather than reaching a dead process; where it is a warm container's command, close
        the container (`_stop_warm_command`). An in-process call cannot be stopped. Return whether
        any provider or warm command was stopped."""
        command = self._stop_warm_command()
        if "pydra.engine.procgroup" not in sys.modules:
            return command
        from pydra.engine import resident
        from pydra.engine.procgroup import ProcessHandle

        rs = resident.existing_process_set()
        if rs is None:
            return command
        stopped = False
        for key, obj in rs.items():
            if isinstance(obj, ProcessHandle):
                with contextlib.suppress(Exception):
                    obj.group.stop()
                rs.evict(key)
                stopped = True
        if stopped:
            self._warm.clear()
        return stopped or command

    def _stop_warm_command(self) -> bool:
        """Close each warm container that is running a job's command now, which ends that command;
        its session starts a fresh container for its next job. Return whether one was closed cleanly:
        a close that raised (logged) may have left the command running."""
        stopped = False
        for session in self.sessions:
            handle = session.handle
            if isinstance(handle, WarmContainer) and not handle.closed and handle.busy:
                stopped = self._close_handle(session) or stopped
        return stopped

    def _classify_call(self, error: BaseException, phase: str) -> FaultRecord:
        """The fault of a call that raised: the classifier's, or a resource fault when this
        worker's cgroup recorded an OOM kill since its latest baseline (taken at start and after
        each provider start), so a sibling's earlier kill is not this call's."""
        fault = self.classify(error, "call")
        if fault.kind != "resource" and "pydra.engine.procgroup" in sys.modules:
            from pydra.engine.procgroup import process_baseline

            if process_baseline().take():
                fault = FaultRecord(
                    "resource",
                    type(error).__name__,
                    str(error)[:2000],
                    "call",
                    reason="oom",
                )
        return fault

    def _reload(self, group: dict) -> None:
        """After a resource fault the resident state is not trusted: close it; the next job loads."""
        from pydra.engine import resident

        resident.close_process_set()
        self._close_environments()
        self._warm.clear()
        self._load_bytes.clear()
        group["reload"] = True

    # -- settling ------------------------------------------------------------------------------

    def _sample(
        self,
        claim: Claim,
        entry: TicketJob,
        wall: float,
        group: dict,
        peaks: tuple[int | None, int | None] = (None, None),
        *,
        size: int = 1,
        units: float | None = None,
        task: str | None = None,
    ) -> Sample:
        """The call's sample, its memory attributed to its residency: the bytes gained across the
        residency's load in this worker, and the call's peaks above what was held before it;
        ``size`` jobs in the call, ``units`` its padded units (the longest job's times ``size``).
        """
        from pydra.engine import resident
        from pydra.engine.resident import ResidentKey

        key = residency_key(claim.ticket.residency)
        mine = {ResidentKey(**k) for k in claim.ticket.residency}
        others = len([k for k in resident.process_set().keys() if k not in mine])
        host_load, device_load = (
            self._load_bytes.get(key, (None, None)) if key else (None, None)
        )
        host_peak, device_peak = peaks
        resident_bytes = (
            None
            if self._baseline_bytes is None or host_load is None
            else self._baseline_bytes + host_load
        )
        since = self._warm.get(claim.queue, 1) - 1
        return Sample(
            wall_s=wall,
            claim_s=group["claim_s"],
            batch_size=size,
            units=units,
            baseline_bytes=self._baseline_bytes,
            resident_bytes=resident_bytes,
            peak_bytes=(
                None
                if resident_bytes is None or host_peak is None
                else resident_bytes + host_peak
            ),
            device_baseline_bytes=(
                self._device_baseline if self.cls.device == "cuda" else None
            ),
            device_bytes=device_load,
            load_s=group.get("load_s", 0.0),
            cold=bool(group.get("cold", False)),
            since_load=max(since, 0),
            reload=bool(group.get("reload", False)),
            worker=self.token,
            ended=time.time(),
            key=key,
            hardware=hardware_of(self.cls),
            device_peak_bytes=(
                None
                if device_load is None or device_peak is None
                else device_load + device_peak
            ),
            others=others,
            task=task,
        )

    def _settle(
        self,
        claim: Claim,
        entry: TicketJob,
        attempt: str,
        kind: str,
        sample: Sample | None,
        **fields: ty.Any,
    ) -> str:
        """The sample first (when the call ran), then the outcome (proved), then the settled mark."""
        if sample is not None:
            record = sample.to_json()
            self._append_sample(
                {
                    "ticket": claim.digest,
                    "checksum": entry.checksum,
                    "attempt": attempt,
                    **record,
                }
            )
            fields["sample"] = record
            self._calibrate(sample)
        written = claim.outcome(entry, attempt, kind, **fields)
        if written is None:
            self._lost.add(claim.lease.token_dir)
            return "lost"
        return kind

    def _append_sample(self, record: dict) -> None:
        path = self.pool.path / "workers" / self.token / "samples.jsonl"
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(path, flags, 0o600)
            try:
                os.write(fd, (json.dumps(record, sort_keys=True) + "\n").encode())
            finally:
                os.close(fd)
        except OSError as err:
            logger.warning("could not record a sample: %s", err)

    def _abandon(self, claim: Claim, why: str) -> None:
        logger.warning("abandoning ticket %s: %s", claim.digest, why)
        self._release(claim)

    # -- faults that move jobs -----------------------------------------------------------------

    def _resource(
        self, claim: Claim, entries: list[TicketJob], fault: FaultRecord, phase: str
    ) -> None:
        """Move the jobs up the ticket's ladder (``cause: "ladder"``), or fail them when the ladder or
        the budget is spent: ``ResourceExhausted`` at a call, ``Unplaceable`` at a load.
        """
        ladder = list(claim.ticket.ladder)
        if fault.reason == "timeout":
            ladder = self._timeout_ladder(ladder)
        within = phase == "load" or all(
            self.pool.charges(*e.key)["resource_moves"] < self.faults.resource_moves
            for e in entries
        )
        movable = [e for e in entries if claim.current(e) is not None]
        if ladder and within and movable:
            claim.move(
                [movable],
                ladder[0],
                cause="ladder",
                phase="call" if phase == "call" else "load",
                ladder=ladder[1:],
            )
            logger.warning(
                "moved %d job(s) of %s to %r", len(movable), claim.digest, ladder[0]
            )
            return
        kind = "Unplaceable" if phase == "load" else "ResourceExhausted"
        record = FaultRecord("resource", kind, fault.message, fault.phase, fault.reason)
        for entry in movable:
            claim.outcome(
                entry,
                claim.current(entry)[1]["attempt"],
                "failed",
                fault=record.to_json(),
                cause=fault.to_json(),
            )

    def _timeout_ladder(self, ladder: list[str]) -> list[str]:
        """The ladder from its first class whose ``time`` is larger than this class's or whose
        ``gpu_type`` differs (a timeout moves nowhere else)."""
        for i, name in enumerate(ladder):
            record = self.pool.worker_class(name.split("#", 1)[0])
            if record is None:
                continue
            longer = record.get("time") is not None and (
                self.cls.time is None or record["time"] > self.cls.time
            )
            if longer or record.get("gpu_type") != self.cls.gpu_type:
                return ladder[i:]
        return []

    def _take_over(self, claim: Claim, group: dict) -> bool:
        """Place the jobs of a ticket taken over from a lost holder again, under fresh attempts (RFC
        0005 section 5.5); return whether this worker runs it (False: split and released, or
        ``group`` stopped by a serve whose record failed).
        """
        open_entries: list[TicketJob] = []
        charged: dict[tuple[str, str], bool] = {}
        in_call: list[TicketJob] = []  # open jobs of the lost holder's in-flight call
        expired: list[TicketJob] = (
            []
        )  # jobs of the lost holder's call that passed its deadline
        for entry in claim.ticket.jobs:
            current = claim.current(entry)
            if current is None:
                continue
            g, record = current
            attempt = record["attempt"]
            found = self.pool.read_outcome(claim.queue, claim.digest, entry, attempt)
            kind = None if found is None else found.get("outcome")
            if kind in FINAL:
                continue
            if kind == "expired":
                expired.append(entry)
                continue
            if kind is not None:
                continue
            mark = self.pool.started(*entry.key, g)
            listed = self._call_jobs(None if mark is None else mark.get("worker"))
            this = {
                "checksum": entry.checksum,
                "fingerprint": entry.fingerprint,
                "attempt": attempt,
            }
            charged[entry.key] = (
                mark is not None and listed == [this] and not self._preempted(entry, g)
            )
            if mark is not None and this in listed:
                in_call.append(entry)
            open_entries.append(entry)
        # a job the store holds settles done, uncharged, before anything is split or run again
        for entry in list(open_entries):
            served = self._serve_stored(
                claim, entry, lambda e=entry: claim.takeover(e, charged=False), group
            )
            if served is Served.UNRECORDED:
                return False
            if served is Served.SERVED:
                open_entries.remove(entry)
                if entry in in_call:
                    in_call.remove(entry)
        expired = self._expired_left(claim, expired, group)
        if group.get("stop"):
            return False
        if len(expired) >= 2:
            # a batched call that passed its deadline is bisected, uncharged: only a lone job of
            # it is typed a timeout and moved up the ladder
            rest = [open_entries] if open_entries else []
            self._split_expired(claim, expired, rest, charged)
            return False
        for entry in expired:
            self._expired_job(claim, entry, group)
        if group.get("stop"):
            return False
        if len(open_entries) >= 2:
            rest = [e for e in open_entries if e not in in_call]
            if in_call and rest:
                # the lost call's jobs apart from the rest, halved: a batched call's crashing
                # job is alone after at most log2 of its call's size more calls
                self._split_apart(claim, in_call, [rest], charged)
            else:
                claim.split(charged=charged)
                self._release(claim)
            return False
        for entry in open_entries:
            claim.takeover(entry, charged=charged.get(entry.key, False))
        return True

    def _expired_left(
        self, claim: Claim, expired: list[TicketJob], group: dict
    ) -> list[TicketJob]:
        """The jobs of ``expired`` the store holds no result for; each one it holds (its call
        published it before the deadline was acted on) settles done under a fresh, uncharged
        ``takeover`` attempt. A lone expired job is left for `_expired_job`, which looks it up.
        Empty once a serve's record failed (``group`` is stopped).
        """
        if len(expired) < 2:
            return expired
        left = []
        for entry in expired:
            served = self._serve_stored(
                claim, entry, lambda e=entry: claim.takeover(e, charged=False), group
            )
            if served is Served.UNRECORDED:
                return []
            if served is Served.MISS:
                left.append(entry)
        return left

    def _split_expired(
        self,
        claim: Claim,
        expired: list[TicketJob],
        rest: list[list[TicketJob]],
        charged: dict,
    ) -> None:
        """`_split_apart` for jobs whose attempt expired: each first takes a fresh, uncharged
        ``takeover`` attempt in this ticket, which the move withdraws, so the ticket resolves.
        """
        for entry in expired:
            claim.takeover(entry, charged=False)
        self._split_apart(claim, expired, rest, charged)

    def _split_apart(
        self,
        claim: Claim,
        jobs: list[TicketJob],
        rest: list[list[TicketJob]],
        charged: dict,
    ) -> None:
        """Move ``jobs`` into two half-tickets and each group of ``rest`` into its own, on the
        ticket's queue (cause ``split``, each job under a fresh generation, charged as ``charged``
        says), and release the claim."""
        half = (len(jobs) + 1) // 2
        parts = [jobs[:half], jobs[half:], *rest]
        claim.move([p for p in parts if p], claim.queue, cause="split", charged=charged)
        self._release(claim)

    def _expired_pass(self, claim: Claim, group: dict) -> bool:
        """Type the jobs whose current attempt in this ticket expired (a claim released after its
        deadline passed, rather than left to go stale): two or more are split in halves, uncharged,
        apart from the ticket's open jobs, and the claim released (False); a lone one is typed a
        timeout (`_expired_job`). Return whether this worker runs the ticket."""
        expired = []
        for entry in claim.ticket.jobs:
            current = claim.current(entry)
            if current is None:
                continue
            found = self.pool.read_outcome(
                claim.queue, claim.digest, entry, current[1]["attempt"]
            )
            if found is not None and found.get("outcome") == "expired":
                expired.append(entry)
        expired = self._expired_left(claim, expired, group)
        if group.get("stop"):
            return False
        if len(expired) >= 2:
            others = claim.open_jobs()
            self._split_expired(claim, expired, [others] if others else [], {})
            return False
        for entry in expired:
            self._expired_job(claim, entry, group)
        return not group.get("stop")

    def _preempted(self, entry: TicketJob, g: int) -> bool:
        """Whether attempt ``g`` was cut short by its worker's drain within the job's
        ``preemption_budget``: an infrastructure event, retried uncharged."""
        if not self.pool.drained(*entry.key, g):
            return False
        preemptions = self.pool.charges(*entry.key)["preemptions"]
        return preemptions <= self.settings.preemption_budget

    def _call_jobs(self, token: str | None) -> list[dict]:
        """The jobs of worker ``token``'s in-flight call (a call record with no ``done``), as the
        record lists them; empty when there is none or it cannot be read."""
        if not isinstance(token, str) or len(token) != 32:
            return []
        try:
            record = self.pool.in_flight(token)
        except (OSError, ValueError):
            return []
        jobs = (record or {}).get("jobs") or []
        return jobs if isinstance(jobs, list) else []

    def _expired_job(self, claim: Claim, entry: TicketJob, group: dict) -> None:
        """A job whose attempt passed its deadline: under a fresh, uncharged ``takeover`` attempt,
        settle a result its call published, else type the timeout a resource fault."""
        attempt = claim.takeover(entry, charged=False)
        if self._serve_stored(claim, entry, lambda: attempt, group) is not Served.MISS:
            return
        fault = FaultRecord(
            "resource",
            "Timeout",
            "the call passed its deadline",
            "call",
            reason="timeout",
        )
        self._resource(claim, [entry], fault, "call")


def _current_attempt(claim: Claim, entry: TicketJob) -> str | None:
    """The attempt of ``entry``'s current generation; None when it has none."""
    current = claim.current(entry)
    return None if current is None else current[1]["attempt"]


def run_worker(
    root: os.PathLike,
    cls: "str | WorkerClass",
    *,
    providers: ty.Sequence["Provider | str"] = (),
    classify: Classifier | None = None,
    settings: PoolSettings = PoolSettings(),
    **kwargs: ty.Any,
) -> int:
    """Run a worker of class ``cls`` on the pool at ``root`` (see `Worker`); return its exit code:
    `EXIT_OK`, `EXIT_USAGE`, `EXIT_SETTINGS` (``PoolSettingsMismatch``), `EXIT_HARDWARE`
    (``WrongHardware``) or `EXIT_RECYCLE`."""
    return Worker(
        root, cls, providers=providers, classify=classify, settings=settings, **kwargs
    ).run()


def main(argv: ty.Sequence[str] | None = None) -> int:
    """``python -m pydra.workers.pool.worker --root <pool> --class <name>``."""
    parser = argparse.ArgumentParser(prog="python -m pydra.workers.pool.worker")
    parser.add_argument("--root", required=True, help="the pool directory")
    parser.add_argument("--class", dest="cls", required=True, help="the worker class")
    parser.add_argument("--settings", help="a JSON file of PoolSettings")
    parser.add_argument(
        "--provider",
        action="append",
        default=[],
        help="a provider as module:qualname (repeatable)",
    )
    parser.add_argument(
        "--substrate",
        action="store_true",
        help="started by a substrate: exit when no coordinator is live",
    )
    parser.add_argument(
        "--token", help="the worker's token (32 hex digits), named by its substrate"
    )
    parser.add_argument(
        "--codec", help="the payload codec as module:qualname; default PrivatePickle"
    )
    parser.add_argument(
        "--share",
        type=int,
        help="the workers sharing this worker's allocation, named by its substrate",
    )
    parser.add_argument(
        "--witness",
        type=int,
        help="the descriptor its substrate watches for the end of its processes",
    )
    args = parser.parse_args(argv)
    if args.witness is not None:
        from pydra.engine import procgroup

        procgroup.WITNESS = args.witness
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    settings = PoolSettings()
    if args.settings:
        settings = PoolSettings.from_json(json.loads(Path(args.settings).read_text()))
    return run_worker(
        args.root,
        args.cls,
        providers=args.provider,
        settings=settings,
        substrate=args.substrate,
        token=args.token,
        codec=load_codec(args.codec),
        share=args.share,
    )


def load_codec(reference: str | None) -> JobCodec | None:
    """The codec ``module:qualname`` names, made with no arguments; None for None."""
    if reference is None:
        return None
    codec = _resolve(reference)
    return codec() if isinstance(codec, type) else codec


if __name__ == "__main__":
    sys.exit(main())
