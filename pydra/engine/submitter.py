"""Handle execution backends."""

import asyncio
import errno
import stat
import typing as ty
import warnings
import os
import re
from pathlib import Path
from tempfile import mkdtemp
from urllib.parse import quote
from uuid import uuid4
from datetime import datetime
import logging
from concurrent.futures import ThreadPoolExecutor
from pydra.engine.graph import DiGraph  # noqa: F401
from pydra.utils.general import (
    get_fields,
    is_workflow,
)
from pydra.utils.hash import PersistentCache
from pydra.engine.audit import Audit
from pydra.engine.drivers import drive, drive_inline
from pydra.engine.executor import (
    Executor,
    InlineExecutor,
    WorkerExecutor,
    no_result_diagnosis,
)
from pydra.engine.job import Job
from pydra.engine.runner import (  # noqa: F401
    Failed,
    GraphRunner,
    JobErrorEntry,
    NodeExecution,
    NotRun,
    OnError,
    element_label,
    find_before_dispatch,
)
from pydra.engine.store import (
    RUNS_DIR,
    PickleStore,
    ResultStore,
    ReusePolicy,
    forget_outcome,
)
from pydra.utils.messenger import AuditFlag, Messenger
from pydra.utils.general import atomic_write, default_run_cache_root, default_store_root
from pydra.utils.storagedir import IS_WINDOWS
from pydra.compose import workflow
from pydra.engine.state import State
from pydra.workers.base import ExecutorWorker, Worker
from pydra.utils.routing import DEFAULT_WORKER, Router, default_router
from pydra.compose.base import Task, Outputs

logger = logging.getLogger("pydra.submitter")

IDENTITY_MARKER = ".pydra-identity"
"""The file at the root of a `PickleStore` naming the identity scheme its slots are
keyed under (RFC 0004 section 9.1)"""


_MARKER_WARNED: set[str] = set()  # the roots a marker line was logged for


_SCHEME = re.compile(r"[a-z][a-z0-9_-]*@[0-9]+")


MARKER_CAP = 256
"""Bytes of a ``.pydra-identity`` marker read: it names one scheme, tens of bytes, so a
longer file is garbled."""


def marker_scheme(text: str | None) -> str | None:
    """The scheme a marker's text names; None for no marker, or an empty or garbled one
    (not ``<name>@<N>``: a write cut short), which a root keyed before markers matches
    """
    if text is None:
        return None
    text = text.strip()
    return text if _SCHEME.fullmatch(text) else None


def scheme_version(named: str) -> int | None:
    """``N`` of ``pydra-identity@N``, else None"""
    prefix, _, version = named.partition("@")
    if prefix != "pydra-identity" or not version.isdigit():
        return None
    return int(version)


def _warn_once(root: Path, message: str, *args: ty.Any) -> None:
    key = os.fspath(root)
    if key not in _MARKER_WARNED:
        _MARKER_WARNED.add(key)
        logger.warning(message, root, *args)


def check_identity_marker(root: Path) -> None:
    """Read ``<root>/.pydra-identity``. When it names an older scheme, or is missing from a
    root that holds slots, log one line (their results are recomputed once) and write it. A
    marker naming a newer or an unknown scheme is left as it is, with one line; an empty or
    garbled one (not ``<name>@<N>``) counts as missing. A root that cannot be written is left
    as it is. Each root is logged at most once per process."""
    from pydra.utils.identity import IDENTITY_SCHEME

    path = Path(root) / IDENTITY_MARKER
    try:
        with open(path, encoding="utf-8") as f:
            named = marker_scheme(f.read(MARKER_CAP))
    except FileNotFoundError:
        named = None
    except (OSError, UnicodeDecodeError):
        return
    if named == IDENTITY_SCHEME:
        return
    if named is None:
        try:
            with os.scandir(root) as entries:
                held = any(e.name != IDENTITY_MARKER for e in entries)
        except OSError:
            held = False
        if held:
            _warn_once(
                root,
                "%s holds results keyed before %s: every job runs again once, and its "
                "results are then reused",
                IDENTITY_SCHEME,
            )
    else:
        version = scheme_version(named)
        if version is None or version >= scheme_version(IDENTITY_SCHEME):
            _warn_once(
                root,
                "%s is marked as keyed under %s, which this pydra (%s) does not write: "
                "its results are not reused here, and the marker is left as it is",
                named or "an unnamed scheme",
                IDENTITY_SCHEME,
            )
            return
        _warn_once(
            root,
            "%s holds results keyed under %s, not %s: every job runs again once, and "
            "its results are then reused",
            named,
            IDENTITY_SCHEME,
        )
    try:
        with atomic_write(path, "w") as f:
            f.write(IDENTITY_SCHEME + "\n")
    except OSError:
        pass


if ty.TYPE_CHECKING:
    from pydra.engine.result import Result
    from pydra.engine.resident import Footprint, Provider, ResidentSet
    from pydra.engine.hooks import TaskHooks
    from pydra.environments.base import Environment


TaskType = ty.TypeVar("TaskType", bound="Task")
OutputType = ty.TypeVar("OutputType", bound="Outputs")


WORKER_KWARG_FAIL_NOTE = "Attempting to instantiate worker submitter"


class WorkflowError(RuntimeError):
    """Raised when jobs of a workflow errored

    Attributes
    ----------
    errors : list[str]
        A description of each errored job, and of each element whose inputs could not
        be resolved
    entries : list[JobErrorEntry]
        A record of each errored job and of each element whose inputs could not be
        resolved, in the order of failure; see ``JobErrorEntry.phase``
    """

    def __init__(
        self,
        message: str,
        errors: list[str],
        entries: "list[JobErrorEntry] | None" = None,
    ):
        super().__init__(message)
        self.errors = errors
        self.entries = list(entries) if entries is not None else []

    def __reduce__(self):
        return (type(self), (self.args[0], self.errors, self.entries))


class RunIncomplete(WorkflowError):
    """Raised when a workflow's run ended with jobs that did not run: cancelled, never
    started or held by infrastructure (:class:`~pydra.engine.runner.NotRun`), with no
    job failed. The run is incomplete, not failed, and a later run resumes it from the
    store.

    Attributes
    ----------
    not_run : list[tuple[Job, NotRun]]
        The jobs that did not run, with their outcome
    """

    def __init__(
        self,
        message: str,
        errors: list[str],
        entries: "list[JobErrorEntry] | None" = None,
        not_run: "list[tuple[Job, NotRun]] | None" = None,
    ):
        super().__init__(message, errors, entries)
        self.not_run = list(not_run) if not_run is not None else []

    def __reduce__(self):
        return (
            type(self),
            (self.args[0], self.errors, self.entries, self.not_run),
        )


def check_in_process_budget(workers: "ty.Iterable[Worker]") -> None:
    """Raise `ValueError` when a worker that runs jobs outside the submitter's process
    (``Worker.in_process`` False) would ignore ``Submitter(resident_budget=...)``"""
    others = sorted({w.plugin_name() for w in workers if not w.in_process})
    if others:
        raise ValueError(
            f"resident_budget budgets the submitter's own process, which the {others} "
            f"worker(s) run no jobs in; leave it unset for them"
        )


class Submitter:
    """Send a job to the execution backend.

    Parameters
    ----------
    cache_root : os.PathLike, optional
        Cache directory where the working directory/results for the job will be
        stored. Under the default ``store="portable"`` it is the root of a ``private``
        :class:`~pydra.engine.portable.store.PortableStore` that may hold pickles (empty
        or such a root; default ``store`` in the user cache directory, see
        :func:`~pydra.utils.general.default_store_root`). Under ``store="pickle"`` it holds
        :class:`~pydra.engine.store.PickleStore` slots (default ``run-cache`` there), whose
        files are unpickled, so it trusts everyone who can write to it with code execution
        as the reading user: only use caches whose writers you trust. Given a store object
        (or an executor's store) and no ``cache_root``, it is that store's root when a job
        may write there (a ``PickleStore``, or a private or trusted ``PortableStore``),
        otherwise ``run-cache`` in the user cache directory
    worker : str, Worker or Executor, optional
        The worker to use, by default "cf". It runs every job the router does not send
        elsewhere, and is available to the router under the name ``"default"``. An
        executor object (:class:`~pydra.engine.executor.Executor`, such as a
        :class:`~pydra.workers.pool.pool.WarmPool`) is handed each run's jobs itself, its
        store (if any) is the submitter's, and its caller closes it. ``"pool"`` makes a
        ``WarmPool`` over the submitter's store from ``**kwargs`` (``substrate`` defaults
        to a ``LocalSubstrate``), closed with the submitter
    workers : dict[str, str or Worker], optional
        Further workers by name (each a worker name, class or object), for the router to
        choose between. The name ``"default"`` is reserved for ``worker``
    router : callable, optional
        Called with each :class:`~pydra.engine.job.Job` at dispatch, returns the name of
        the worker to run it on (or ``None`` for ``worker``). By default every job goes
        to ``worker``. See :func:`pydra.utils.routing.tag_router`
    environment: Environment, optional
        The execution environment to use, by default None
    readonly_caches : list[os.PathLike | Root], optional
        Alternate cache locations to check for pre-computed results, by default None.
        Under ``store="portable"`` each is read as ``shared`` (no pickle member is
        opened) unless given as a :class:`~pydra.engine.portable.trust.Root` with another
        trust. Under ``store="pickle"`` they are unpickled like ``cache_root``: only list
        caches whose writers you trust
    max_concurrent: int | float, optional
        The most jobs each worker runs at once, by default float("inf") (no cap). For a
        scheduler worker (slurm, sge) it is the most submitted or queued at once, each
        scheduler job and each task of an array counted once, as the scheduler counts
        it. It does not limit warm pools or the jobs of a batched call: their
        concurrency is the pool's own (workers per device and batch size)
    audit_flags : AuditFlag, optional
        Configure provenance tracking. available flags: :class:`~pydra.utils.messenger.AuditFlag`
        Default is no provenance tracking.
    messenger : :class:`Messenger` or :obj:`list` of :class:`Messenger` or None
        Messenger(s) used by Audit. Saved in the `audit` attribute.
        See available flags at :class:`~pydra.utils.messenger.Messenger`.
    messengers_args : dict[str, Any], optional
        Argument(s) used by `messegner`. Saved in the `audit` attribu
    clean_stale_locks : bool, optional
        Deprecated and ignored. A lease whose holder stopped renewing it is taken over
        once it is older than ``stale_after`` (see
        :class:`~pydra.engine.lease.LeaseSettings`), whichever host left it
    store : "portable", "pickle" or ResultStore, optional
        Where jobs run and their results are kept: ``"portable"`` (the default, except
        that an existing PickleStore ``cache_root`` or read-only cache keeps
        ``"pickle"`` with a `FutureWarning`) a
        :class:`~pydra.engine.portable.store.PortableStore` over ``cache_root``, opened
        ``private`` with ``pickle=True``, reading ``readonly_caches``; ``"pickle"`` a
        :class:`~pydra.engine.store.PickleStore` over ``cache_root`` and
        ``readonly_caches``; or a store object, which holds its own roots (a portable
        root on shared storage is passed this way, with ``trust="shared"`` and a
        ``work_dir``)
    reuse : str | ReusePolicy, optional
        Which stored results the default store reuses, given the execution context
        recorded beside each (see :func:`~pydra.engine.context.job_context`):
        ``"consistent"`` (default) those produced under the same Python major.minor,
        platform, environment and versions of the distributions the task reaches,
        ``"exact"`` only those produced in an equal context (including the full Python
        version and every installed distribution), ``"any"`` those produced in any
        context, a :class:`~pydra.engine.store.ReusePolicy` those whose context it
        accepts. A result whose context holds an unknown version is reused by no
        other process under ``"consistent"`` or ``"exact"``. Set the policy on the
        store itself when passing ``store``
    on_error : str, optional
        What to do when a job errors: "fail_fast" stops at the first error and raises
        it, "raise_at_end" keeps running every element that does not read an errored
        or unrunnable upstream element, and raises the errors together at the end. By
        default (None), the mode of the loop that expands the workflow: "fail_fast"
        for a synchronous ``worker`` such as *debug*, otherwise "raise_at_end" (workflows
        are always expanded by ``worker``, never routed, so the ``on_error`` attribute
        holds the mode used). Under "fail_fast" jobs that are already running
        on an asynchronous worker are not stopped (cancelling their futures does not
        stop the executor's processes), so they finish after the call returns, and
        their lock files remain until they do or until the pool is torn down with
        ``shutdown(cancel_futures=True)``
    telemetry : bool
        Whether to check for a newer version of pydra, once per session. The
        ``NO_ET`` environment variable also turns the check off
    chdir : bool
        Whether a job runs with the process working directory set to its cache
        directory, by default True. With ``chdir=False`` Python and workflow tasks run in
        the caller's working directory and the process directory never changes, so
        several jobs can share one process. Shell tasks run their command with the
        cache directory as its working directory, and relative outputs of shell tasks
        are resolved under it. A relative path a Python function writes lands in the
        caller's directory, not the job's cache directory, and is not moved: another job
        can overwrite it, so a cache hit can return a different file's content (a warning
        is emitted when a ``FileSet`` output lies outside the cache directory). The
        ``pre_run_task``/``post_run_task`` hooks see the caller's directory, and audit
        messages without an explicit ``message_dir`` go to ``<cache_dir>/messages``
    resolve_images : str, optional
        What to do with a container image that cannot be resolved to a digest, a local
        image id or a ``.sif`` content digest, or Lmod modules that cannot be resolved to
        full names: "best-effort" (default) runs the reference as written and the result
        is used by this process only, "require" raises ``ImageResolutionError``
    providers : iterable of Provider, optional
        Providers of the task fields marked ``provided`` (see
        :mod:`pydra.engine.resident`), besides those registered under the
        ``pydra.providers`` entry point group. Under ``debug`` loaded state is reused by
        later calls of the submitter; under ``cf`` each process holds its own
    resident_budget : Footprint, optional
        The host and device bytes the submitter's own resident set may hold; ``None``
        (default) is unbounded. Refused for a worker that runs jobs in other processes
        (``Worker.in_process`` False); a pool worker takes its budget from its class
    **kwargs : dict
        Keyword arguments to pass on to the worker initialisation

    Raises
    ------
    PoolFactsWouldSplitSlots
        A ``WarmPool`` over a store whose identity would key its pool facts.
    """

    cache_root: os.PathLike
    worker: Worker
    workers: dict[str, Worker]
    router: Router
    environment: "Environment | None"
    readonly_caches: list[os.PathLike]
    audit_flags: AuditFlag
    messengers: ty.Iterable[Messenger]
    messenger_args: dict[str, ty.Any]
    max_concurrent: int | float
    clean_stale_locks: bool
    store: ResultStore
    run_start_time: datetime | None
    propagate_rerun: bool
    on_error: OnError
    telemetry: bool
    # The error summary of the last call, one entry per errored job. It is per-instance
    # state reset by each call, so it is only meaningful when calls are not concurrent
    errors: list[str]
    # The records of the errored jobs of the last call, see ``errors``
    entries: list[JobErrorEntry]

    ON_ERROR_MODES = ty.get_args(OnError)
    STORE_NAMES = ("portable", "pickle")
    # a copy unpickled in a worker process, which holds one resident set
    _worker_copy = False

    def __init__(
        self,
        /,
        cache_root: os.PathLike | None = None,
        worker: str | ty.Type[Worker] | Worker | None = "debug",
        workers: "dict[str, str | ty.Type[Worker] | Worker] | None" = None,
        router: Router | None = None,
        environment: "Environment | None" = None,
        readonly_caches: list[os.PathLike] | None = None,
        audit_flags: AuditFlag = AuditFlag.NONE,
        messengers: ty.Iterable[Messenger] | None = None,
        messenger_args: dict[str, ty.Any] | None = None,
        max_concurrent: int | float = float("inf"),
        propagate_rerun: bool = True,
        clean_stale_locks: bool | None = None,
        store: "ResultStore | str | None" = None,
        reuse: str | ReusePolicy | None = None,
        on_error: OnError | None = None,
        telemetry: bool = True,
        chdir: bool = True,
        resolve_images: ty.Literal["best-effort", "require"] = "best-effort",
        providers: "ty.Iterable[Provider] | None" = None,
        resident_budget: "Footprint | None" = None,
        **kwargs,
    ):

        from pydra.environments import native

        if worker is None:
            worker = "debug"
        if workers is None:
            workers = {}
        if DEFAULT_WORKER in workers:
            raise ValueError(
                f"{DEFAULT_WORKER!r} is reserved for the 'worker' argument, "
                "name the extra worker something else"
            )
        if router is None:
            router = default_router
        elif not callable(router):
            raise TypeError(f"'router' must be callable, not {router!r}")

        if _is_executor(worker):
            pool_store = worker.store
            if pool_store is not None:
                if store is None or store == "portable":
                    store = pool_store
                elif store is not pool_store:
                    raise ValueError(
                        f"the executor {worker!r} publishes to {pool_store!r}, not to the "
                        f"store given, {store!r}; give the submitter the executor's store"
                    )
        if resolve_images not in ("best-effort", "require"):
            raise ValueError(
                f"resolve_images must be 'best-effort' or 'require', not {resolve_images!r}"
            )
        self.resolve_images = resolve_images
        self._resolved_refs: dict = {}  # environment references, resolved once per run
        self.chdir = chdir
        self.providers = tuple(providers) if providers is not None else ()
        from pydra.engine.resident import check_budget

        self.resident_budget = check_budget(resident_budget)
        self._resident_set = None
        self.telemetry = telemetry
        if telemetry:
            Job.check_etelemetry()

        self.audit = Audit(
            audit_flags=audit_flags,
            messengers=messengers,
            messenger_args=messenger_args,
        )
        if store is None:
            store = _default_store(cache_root, readonly_caches)
        if isinstance(store, str) and store not in self.STORE_NAMES:
            raise ValueError(
                f"'store' must be one of {self.STORE_NAMES} or a store object, "
                f"not {store!r}"
            )
        store_root = getattr(store, "cache_root", None)
        if not isinstance(store, str):
            if readonly_caches is not None:
                raise ValueError(
                    "readonly_caches cannot be combined with store, "
                    "give them to the store instead"
                )
            if cache_root is None:
                cache_root = _store_root(store)
            elif (
                store_root is not None
                and Path(cache_root).resolve() != Path(store_root).resolve()
            ):
                raise ValueError(
                    f"cache_root {str(cache_root)!r} differs from the store's "
                    f"cache_root {str(store_root)!r}"
                )
        if cache_root is None:
            cache_root = (
                default_store_root()
                if store == "portable"
                else default_run_cache_root()
            )
        cache_root = Path(cache_root).resolve()
        if store == "portable":
            _make_private_dir(cache_root)
        else:
            cache_root.mkdir(parents=True, exist_ok=True)

        self.cache_root = cache_root
        self.readonly_caches = readonly_caches
        if store == "pickle":
            store = PickleStore(
                cache_root, readonly_caches, reuse=reuse or "consistent"
            )
        elif store == "portable":
            store = _portable_store(cache_root, readonly_caches, reuse or "consistent")
        elif reuse is not None:
            raise ValueError(
                "'reuse' applies to the default store, set it on the store passed as "
                "'store' instead"
            )
        self.store = store
        self.propagate_rerun = propagate_rerun
        if max_concurrent < 1 or (
            isinstance(max_concurrent, float) and max_concurrent != float("inf")
        ):
            raise ValueError(
                "'max_concurrent' arg must be a positive integer or float('inf'), "
                f"not {max_concurrent}"
            )
        self.max_concurrent = max_concurrent
        self.environment = (
            environment if environment is not None else native.Environment()
        )
        self.loop = get_open_loop()
        self._own_loop = not self.loop.is_running()
        if on_error is not None and on_error not in self.ON_ERROR_MODES:
            raise ValueError(
                f"'on_error' must be one of {self.ON_ERROR_MODES}, not {on_error!r}"
            )
        made: list[Worker] = []
        try:
            worker = self._make_worker(worker, kwargs)
            made.append(worker)
            worker.plugin_name()  # a worker class must name its plugin
            extra = {}
            for name, spec in workers.items():
                extra[name] = self._make_worker(spec, {})
                made.append(extra[name])
            if resident_budget is not None:
                check_in_process_budget(made)
        except BaseException:
            for each in made:
                each.close()
            if self._own_loop:
                self.loop.close()
            raise
        self.worker = worker
        self.router = router
        self.workers = {DEFAULT_WORKER: worker, **extra}
        self._sync_pool = None
        # the default work directories of the attempts this submitter handed out, emptied
        # once their entries are published, removed by `close`
        self.run_start_time = None
        if clean_stale_locks is not None:
            warnings.warn(
                "Submitter(clean_stale_locks=...) is deprecated and has no effect: a "
                "lease whose holder stopped renewing it is taken over after "
                "LeaseSettings.stale_after",
                DeprecationWarning,
                stacklevel=2,
            )
        self.clean_stale_locks = False
        self._on_error_arg = on_error
        self.on_error = self._loop_on_error(self.worker.is_async)
        self.errors = []
        self.entries = []
        # a pool made by name took its arguments (its substrate holds live handles): none kept
        self.worker_kwargs = {} if isinstance(self.worker, ExecutorWorker) else kwargs
        for each in self.workers.values():
            each.loop = self.loop

    def _make_worker(
        self, worker: "str | ty.Type[Worker] | Worker", kwargs: dict[str, ty.Any]
    ) -> Worker:
        """Instantiate a worker from its name or class, or pass an object through; an executor
        is wrapped as an `ExecutorWorker` its caller owns, and ``"pool"`` makes a ``WarmPool``
        over this submitter's store that the submitter owns."""
        if isinstance(worker, Worker):
            return worker
        if _is_executor(worker):
            return ExecutorWorker(executor=worker, owned=False)
        if worker == "pool":
            from pydra.workers.pool.pool import WarmPool
            from pydra.workers.pool.substrate import LocalSubstrate

            args = dict(kwargs)
            if "substrate" not in args:
                args["substrate"] = LocalSubstrate()
            return ExecutorWorker(
                executor=WarmPool(store=self.store, **args), owned=True
            )
        if isinstance(worker, str):
            worker_cls = Worker.plugin(worker)
        elif isinstance(worker, type) and issubclass(worker, Worker):
            worker_cls = worker
        else:
            raise TypeError(
                "Worker must be a Worker object, name of a worker or a Worker "
                f"class, not {worker}"
            )
        try:
            return worker_cls(**kwargs)
        except TypeError as e:
            e.add_note(WORKER_KWARG_FAIL_NOTE)
            raise

    def _loop_on_error(self, is_async: bool) -> OnError:
        """The on_error mode of an expansion loop: the one passed to the submitter, or
        the default of the synchronous or asynchronous loop."""
        if self._on_error_arg is not None:
            return self._on_error_arg
        return "raise_at_end" if is_async else "fail_fast"

    def route_name(self, job: "Job[TaskType]") -> str:
        """The name of the worker a job runs on.

        Only leaf jobs are routed: a workflow job is expanded by the submitter's own
        ``worker``, whatever its resources, and its nodes are placed individually.
        """
        if is_workflow(job.task):
            return DEFAULT_WORKER
        name = self.router(job)
        if name is None:
            name = DEFAULT_WORKER
        if name not in self.workers:
            raise ValueError(
                f"The router sent job {job.name!r} to {name!r}, which is not one of "
                f"the submitter's workers: {sorted(self.workers)}"
            )
        return name

    def worker_for(self, job: "Job[TaskType]") -> Worker:
        """The worker a job runs on, see :meth:`route_name`"""
        return self.workers[self.route_name(job)]

    def __call__(
        self,
        task: "Task[OutputType]",
        hooks: "TaskHooks | None" = None,
        raise_errors: bool | None = None,
        rerun: bool = False,
    ) -> "Result[OutputType]":
        """Submitter run function.

        Parameters
        ----------
        task : :obj:`~pydra.compose.base.Task`
            The task to run
        hooks : :obj:`~pydra.engine.hooks.TaskHooks`, optional
            Job hooks, callable functions called as the job is setup and torn down,
            by default no functions are called at the hooks
        raise_errors : bool, optional
            Whether to raise errors, by default True if the 'debug' worker is used,
            otherwise False
        rerun : bool, optional
            Whether to force the re-computation of the job results even if existing
            results are found, by default False
        propagate_rerun : bool, optional
            Whether to propagate the rerun flag to all tasks in the workflow, by default True

        Returns
        -------
        result : Any
            The result of the job
        """
        from pydra.environments.base import Environment

        run_name = type(task).__name__
        if raise_errors is None:
            raise_errors = self.worker.plugin_name() == "debug"
        if not isinstance(raise_errors, bool):
            raise TypeError(
                f"'raise_errors' must be a boolean or None, not {type(raise_errors)}"
            )

        task._check_rules()
        from pydra.engine.resident import check_task

        check_task(task, self)  # a wiring error is raised before anything runs
        if isinstance(self.store, PickleStore):
            check_identity_marker(self.store.cache_root)
        # If the outer job is split, create an implicit workflow to hold the split nodes
        if task._splitter:
            state = State.of_task(task, "outer_split")

            def wrap_type(tp):
                tp = state.nest_output_type(tp)
                tp = state.combine_state_arrays(tp)
                return tp

            output_types = {o.name: wrap_type(o.type) for o in get_fields(task.Outputs)}

            @workflow.define(outputs=output_types)
            def Split(defn: Task, output_types: dict, environment: Environment | None):
                node = workflow.add(defn, environment=environment, hooks=hooks)
                return tuple(getattr(node, o) for o in output_types)

            task = Split(
                defn=task, output_types=output_types, environment=self.environment
            )

            environment = None
        elif task._combiner:
            raise ValueError(
                f"Job {self} is marked for combining, but not splitting. "
                "Use the `split` method to split the job before combining."
            )
        else:
            environment = self.environment

        job = Job(
            task,
            submitter=self,
            name="main",
            environment=environment,
            hooks=hooks,
        )
        self.errors = []
        self.entries = []
        try:
            run_start_time = self.run_start_time = datetime.now()
            if is_workflow(task):  # the runner leases, expands and commits it
                job.attempt = uuid4().hex
                self.store.note_attempt(job)
                self._run_workflow(job, rerun)
            elif rerun or not self._served(job):
                job.attempt = uuid4().hex
                self.store.note_attempt(job)
                self.submit(job, rerun=rerun)
        except Exception as exc:
            self.errors = exc.errors if isinstance(exc, WorkflowError) else []
            self.entries = exc.entries if isinstance(exc, WorkflowError) else []
            try:
                crash_file = str(job.error_file)
            except ValueError:  # a job never handed out has no work directory
                crash_file = "not recorded: the job was never given an attempt"
            error_msg = (
                f"Full crash report for {type(task).__name__!r} job is here: "
                + crash_file
            )
            exc.add_note(error_msg)
            # a run that failed leaving no errored result of its own raises: what the store
            # holds at the job's address is an earlier run's result, never this one's
            if raise_errors or not self._failed_here(job):
                raise exc
            logger.error("\nTask execution failed\n%s", error_msg)
        finally:
            self.run_start_time = None
        PersistentCache().clean_up()
        # the job has run: under a store with work directories, a result it did not store
        # is read from its `_committed.json`, waited for as long as the store's visibility
        # retry allows (RFC 0003 section 7.2)
        result = job.result(settled=True)
        if result is None:
            raise RuntimeError(no_result_diagnosis(job))
        forget_outcome(self.store, job)
        if self.store.links_results:
            self._create_run_ref(run_name, job.result_dir(result), run_start_time)
        return result

    def _create_run_ref(
        self,
        task_name: str,
        cache_dir: Path,
        started_at: datetime,
    ) -> None:
        """Create a timestamped reference for a top-level task execution."""
        runs_dir = self.cache_root / RUNS_DIR
        timestamp = started_at.strftime("%Y%m%d%H%M%S")
        reference_stem = f"{quote(task_name, safe='')}-{timestamp}"
        reference = runs_dir / reference_stem
        try:
            relative_target = os.path.relpath(cache_dir, start=runs_dir)
            runs_dir.mkdir(parents=True, exist_ok=True)
            counter = 0
            while True:
                if counter:
                    reference = runs_dir / f"{reference_stem}-{counter}"
                try:
                    reference.symlink_to(relative_target, target_is_directory=True)
                except FileExistsError:
                    counter += 1
                else:
                    break
        except (OSError, ValueError) as exc:  # ValueError: on another Windows drive
            logger.warning(
                "Could not create run reference %s -> %s: %s",
                reference,
                cache_dir,
                exc,
            )

    @staticmethod
    def _failed_here(job: "Job[TaskType]") -> bool:
        """Whether this call's run of ``job`` ended with an errored result of its own (its
        task or a node failed), which a failed call returns when not raising. Under a store
        with work directories that is a failure recorded for this attempt, never what the
        store holds at the job's address, which an earlier run may have stored; the job is
        then marked errored so that its result is the errored one."""
        held = job._held
        if job.errored or (held is not None and held.errored):
            return True
        if not job._has_work_dir:
            return bool(job.result())
        try:
            failed = job.store.has_error(job)
        except ValueError:  # never given an attempt
            failed = False
        if failed:
            job._errored = True
        return failed

    def _served(self, job: "Job[TaskType]") -> bool:
        """Whether the store serves the outer job of a call before it is leased, as
        ``ready()`` serves a job (RFC 0002 section 3.1): one existence check of its own
        address, and the entry read through the reuse hook only if there is one. A
        `Verify` marks the job, which then runs; a job given the answer of ``find(job)``
        is marked ``looked_up`` (see `Job.looked_up`)."""
        if not self.store.finds:
            return False
        found, complete = find_before_dispatch(self.store, job, lookup=False)
        result = job.accept_found(found, complete=complete)
        if result is None:
            return False
        GraphRunner._serve_stored(job, result)
        return True

    def collect(self) -> ty.Any:
        """Remove what the store keeps only for a while (`PortableStore.collect`: old staging,
        quarantined entries, default work directories past ``ages.work``); returns its
        report.

        Raises
        ------
        TypeError
            The store has no ``collect``.
        """
        return self.store.collect()

    def submit(self, job: "Job[TaskType]", rerun: bool = False) -> None:
        """Submit a job to the worker.

        Parameters
        ----------
        job : :obj:`~pydra.engine.job.Job`
            The job to submit
        rerun : bool, optional
            Whether to force the re-computation of the job results even if existing
            results are found, by default False
        """
        worker = self.worker_for(job)
        if worker.is_async:  # Only workflow tasks can be async
            self.loop.run_until_complete(worker.submit(job, rerun=rerun))
        else:
            worker.run(job, rerun=rerun)

    def resident_set(self) -> "ResidentSet":
        """The set of resident state of this submitter, created on first use"""
        if self._resident_set is None:
            from pydra.engine.resident import ResidentSet

            self._resident_set = ResidentSet(
                self.resident_budget.host, self.resident_budget.device
            )
        return self._resident_set

    def __getstate__(self):
        state = self.__dict__.copy()
        # Remove the unpicklable entries or those that should not be pickled
        # When unpickled (in another process) the submitter can't be called
        state["loop"] = None
        state["_resident_set"] = None
        state["_sync_pool"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__dict__.setdefault("providers", ())
        self.__dict__.setdefault("_resident_set", None)
        # an unpickled submitter lives in a worker process, which holds one set
        self._worker_copy = True
        # Restore the loop and workers
        self.loop = get_open_loop()
        for worker in self.workers.values():
            worker.loop = self.loop

    def _run_workflow(self, job: "Job[workflow.Task]", rerun: bool) -> None:
        """Run the outer workflow job: the runner takes its lease, expands it with every
        nested workflow and commits its result"""
        runner = self._runner(job, rerun, is_async=self.worker.is_async, own_job=True)
        self._drive_runner(runner, raise_first=not self.worker.is_async)
        if runner.root_error is not None:
            raise runner.root_error
        if runner.errors:
            raise workflow_error(job, runner.errors, runner.entries)
        if runner.not_run:
            raise run_incomplete(job, runner.not_run)

    def _drive_runner(self, runner: GraphRunner, raise_first: bool = True) -> None:
        if not any(w.is_async for w in self.workers.values()):
            executor = InlineExecutor(self.worker, self.worker_for)
            try:
                drive_inline(
                    runner,
                    executor,
                    on_error=runner.on_error,
                )
            finally:
                executor.close()
        else:  # some job may run on a worker that is not inline
            self.loop.run_until_complete(self._drive(runner))
            if (
                raise_first
                and runner.on_error == "fail_fast"
                and runner.first_error is not None
            ):
                raise runner.first_error

    def _runner(
        self,
        wf_job: "Job[workflow.Task]",
        rerun: bool,
        is_async: bool,
        own_job: bool = False,
    ) -> GraphRunner:
        runner = GraphRunner(
            wf_job.task,
            self.store,
            on_error=self._loop_on_error(is_async=is_async),
            rerun=rerun,
            propagate_rerun=self.propagate_rerun,
            submitter=self,
            job=wf_job,
            own_job=own_job,
        )
        return runner

    def expand_workflow(self, wf_job: "Job[workflow.Task]", rerun: bool) -> None:
        """Deprecated: expand and execute a workflow job synchronously. Use a
        :class:`~pydra.engine.runner.GraphRunner` with
        :func:`~pydra.engine.drivers.drive_inline`"""
        warnings.warn(
            "Submitter.expand_workflow is deprecated, use GraphRunner with drive_inline",
            DeprecationWarning,
            stacklevel=2,
        )
        self._expand(wf_job, rerun)

    def _expand(self, wf_job: "Job[workflow.Task]", rerun: bool) -> None:
        """Expand and execute a workflow job synchronously, in the calling thread"""
        runner = self._runner(wf_job, rerun, is_async=False)
        self._drive_runner(runner)
        if runner.errors:
            raise workflow_error(wf_job, runner.errors, runner.entries)
        if runner.not_run:
            raise run_incomplete(wf_job, runner.not_run)

    async def expand_workflow_async(
        self, workflow_task: "Job[workflow.Task]", rerun: bool
    ) -> None:
        """Deprecated: expand and execute a workflow job asynchronously. Use a
        :class:`~pydra.engine.runner.GraphRunner` with the asynchronous driver"""
        warnings.warn(
            "Submitter.expand_workflow_async is deprecated, use GraphRunner with drive",
            DeprecationWarning,
            stacklevel=2,
        )
        await self._expand_async(workflow_task, rerun)

    async def _expand_async(
        self, workflow_task: "Job[workflow.Task]", rerun: bool
    ) -> None:
        """
        Expand and execute a workflow job asynchronously.

        Parameters
        ----------
        job : :obj:`~pydra.engine.job.Job[workflow.Task]`
            Workflow Job object
        """
        runner = self._runner(workflow_task, rerun, is_async=self.worker.is_async)
        try:
            await self._drive(runner)
        finally:
            if runner.errors:
                if (
                    not self.worker.is_async
                    and runner.on_error == "fail_fast"
                    and runner.first_error is not None
                ):  # a nested workflow of a synchronous run raises the task's exception
                    raise runner.first_error
                raise workflow_error(workflow_task, runner.errors, runner.entries)
            if runner.not_run:
                raise run_incomplete(workflow_task, runner.not_run)

    async def _drive(self, runner: GraphRunner) -> None:
        """Run the runner's jobs on executors for the submitter's workers, on the
        running loop: an `ExecutorWorker`'s own executor, which outlives the run, or a
        `WorkerExecutor` made for this run and closed after it"""
        made = {
            name: WorkerExecutor(
                worker,
                blocking=None if worker.is_async else self._run_blocking,
                max_concurrent=self.max_concurrent,
            )
            for name, worker in self.workers.items()
            if not isinstance(worker, ExecutorWorker)
        }
        executors = {
            name: (
                worker.executor if isinstance(worker, ExecutorWorker) else made[name]
            )
            for name, worker in self.workers.items()
        }
        try:
            await drive(
                runner,
                executors,
                self.route_name,
                on_error=runner.on_error,
            )
        finally:
            for executor in made.values():
                executor.close()

    def get_runnable_tasks(self, graph: DiGraph) -> list["Job[TaskType]"]:
        """Deprecated: the jobs of the released nodes of an execution graph. Use
        :meth:`GraphRunner.ready`"""
        warnings.warn(
            "Submitter.get_runnable_tasks is deprecated, use GraphRunner.ready",
            DeprecationWarning,
            stacklevel=2,
        )
        return GraphRunner._runnable_jobs(graph)

    def read_succeeded(self, jobs: list["Job[TaskType]"]) -> list["Job[TaskType]"]:
        """Deprecated: complete the jobs with a success record and return the others.
        Use :meth:`GraphRunner.ready`"""
        warnings.warn(
            "Submitter.read_succeeded is deprecated, use GraphRunner.ready",
            DeprecationWarning,
            stacklevel=2,
        )
        return GraphRunner._read_succeeded_jobs(self.store, jobs)

    @staticmethod
    def pop_resolution_errors(
        exec_graph: DiGraph["NodeExecution"],
        entries: "list[JobErrorEntry] | None" = None,
    ) -> list[str]:
        """Deprecated: the errors of elements whose inputs could not be resolved, not
        collected before. Use :attr:`GraphRunner.errors`"""
        warnings.warn(
            "Submitter.pop_resolution_errors is deprecated, use GraphRunner.errors",
            DeprecationWarning,
            stacklevel=2,
        )
        return [e for n in exec_graph.nodes for e in n.pop_resolution_errors(entries)]

    def __enter__(self):
        return self

    def __exit__(self, type, value, traceback):
        self.close()

    def close(self):
        """
        Close submitter.

        Do not close previously queued loop.

        """
        errors = []
        self.store.release_attempts()
        if self._sync_pool is not None:
            self._sync_pool.shutdown()
            self._sync_pool = None
        if self._resident_set is not None:
            try:
                self._resident_set.close()
            except Exception as e:
                errors.append(e)
            self._resident_set = None
        for worker in {id(w): w for w in self.workers.values()}.values():
            try:
                worker.close()
            except Exception as e:
                errors.append(e)
        try:
            if self._own_loop:
                self.loop.close()
        finally:
            if errors:
                raise errors[0]

    async def _run_blocking(self, worker: Worker, job: "Job", rerun: bool) -> "Result":
        """Run a job on a synchronous worker without blocking the event loop.

        Synchronous jobs run one at a time on a single helper thread, so dispatch,
        result collection and the polling of other workers carry on meanwhile. As
        ``Job.run`` changes the process's working directory, a job should not rely on
        it while sibling jobs of an in-process worker run.
        """
        if self._sync_pool is None:
            self._sync_pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="pydra-sync-worker"
            )
        return await asyncio.get_running_loop().run_in_executor(
            self._sync_pool, lambda: worker.run(job, rerun=rerun)
        )

    @property
    def cache_root(self):
        """Get the location of the cache directory."""
        return self._cache_root

    @cache_root.setter
    def cache_root(self, location):
        if location is not None:
            self._cache_root = Path(location).resolve()
            self._cache_root.mkdir(parents=False, exist_ok=True)
        else:
            self._cache_root = mkdtemp()
            self._cache_root = Path(self._cache_root).resolve()


def _default_store(
    cache_root: "os.PathLike | None", readonly_caches: "list | None"
) -> str:
    """The store of a `Submitter` given no ``store``: ``"pickle"`` over an existing
    PickleStore cache, with a `FutureWarning`, otherwise ``"portable"``."""
    from pydra.engine.portable.layout import is_pickle_cache
    from pydra.engine.portable.trust import Root
    from pydra.utils.general import ensure_list

    roots = [] if cache_root is None else [Path(cache_root)]
    roots += [
        Path(ro) for ro in ensure_list(readonly_caches) if not isinstance(ro, Root)
    ]
    legacy = [str(root.resolve()) for root in roots if is_pickle_cache(root)]
    if legacy:
        warnings.warn(
            f"{', '.join(legacy)} is a PickleStore cache, so this Submitter keeps "
            'store="pickle"; the default will become store="portable", which refuses it. '
            'Pass store="pickle" to keep this store, or migrate the cache',
            FutureWarning,
            stacklevel=3,
        )
        return "pickle"
    old = default_run_cache_root()
    if cache_root is None and is_pickle_cache(old):
        warnings.warn(
            f"the default cache is now {default_store_root()}; results in the old default "
            f'{old} are not reused. Pass cache_root={str(old)!r} and store="pickle" to '
            "keep using them",
            FutureWarning,
            stacklevel=3,
        )
    return "portable"


def _is_executor(obj: ty.Any) -> bool:
    """Whether ``obj`` is an executor object rather than a worker name, class or object"""
    return not isinstance(obj, (str, type, Worker)) and isinstance(obj, Executor)


def _make_private_dir(path: Path) -> None:
    """Make ``path``, a portable root the submitter opens ``private``, ``0o700`` whatever the
    umask (under ``umask 002`` a directory is otherwise group-writable, which ``private``
    refuses). An existing directory is left as it is."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        return
    if not IS_WINDOWS:
        os.chmod(path, 0o700)


def _check_private(root: Path) -> None:
    """Refuse a root the current user does not own, or that others can write, with the ways
    on (POSIX; on Windows the store checks ``%LOCALAPPDATA%``)."""
    if IS_WINDOWS or not root.exists():  # one the store makes is its own
        return
    from pydra.utils.storagedir import StoreUnavailable

    st = os.stat(root)
    if st.st_uid == os.geteuid() and not st.st_mode & 0o022:
        return
    raise StoreUnavailable(
        errno.EACCES,
        f"the cache_root {str(root)!r} is not private (owner uid {st.st_uid}, mode "
        f"{stat.S_IMODE(st.st_mode):#o}), so it may not hold pickles: if it is yours, run "
        f"`chmod 700 {root}`; for a cache shared by a group, pass "
        f'store=PortableStore({str(root)!r}, trust="shared", work_dir=<a private '
        "directory>)",
    )


def _store_root(store: ty.Any) -> "os.PathLike | None":
    """The cache root a store object gives a `Submitter` given no ``cache_root``: a
    `~pydra.engine.store.PickleStore`'s ``cache_root``, or the root of a private or trusted
    `~pydra.engine.portable.store.PortableStore` (as under ``store="portable"``); None for
    any other, a shared root among them, whose other users must not read a job's run files.
    """
    root = getattr(store, "cache_root", None)
    if root is not None:
        return root
    from pydra.engine.portable.store import PortableStore

    if isinstance(store, PortableStore) and store.trust != "shared":
        return store.path
    return None


def _portable_store(
    root: Path, readonly_caches: "list | None", reuse: "str | ReusePolicy"
) -> ResultStore:
    """The store of ``Submitter(store="portable")``: ``root`` is the user's own cache, so it is
    opened ``private`` and may hold pickles (RFC 0003 section 6.4); each read-only cache is a
    portable root read ``shared`` unless given as a `~pydra.engine.portable.trust.Root`. On
    Windows, where a shared root is unsupported (RFC 0003 section 9), it is read ``private``,
    which is accepted only under ``%LOCALAPPDATA%``; elsewhere it is skipped with a warning.
    """
    from pydra.engine.portable.store import PortableStore
    from pydra.engine.portable.trust import Root
    from pydra.utils.general import ensure_list

    _check_private(root)
    readonly = [
        (
            ro
            if isinstance(ro, Root)
            else Root(Path(ro).resolve(), trust="private" if IS_WINDOWS else "shared")
        )
        for ro in ensure_list(readonly_caches)
    ]
    return PortableStore(
        root, trust="private", pickle=True, readonly=readonly, reuse=reuse
    )


def workflow_error(
    wf_job: "Job[workflow.Task]",
    errors: list[str],
    entries: "list[JobErrorEntry] | None" = None,
) -> WorkflowError:
    """The error raised at the end of a workflow whose jobs errored"""
    all_errors = "\n\n".join(errors)
    return WorkflowError(
        f"Workflow job {wf_job} failed with errors:\n\n{all_errors}\n\n"
        f"See output directory for details: {wf_job.cache_dir}",
        errors,
        entries,
    )


def run_incomplete(
    wf_job: "Job[workflow.Task]", not_run: "list[tuple[Job, NotRun]]"
) -> RunIncomplete:
    """The error raised at the end of a workflow whose run left jobs not run"""
    lines = []
    for job, outcome in not_run:
        name = element_label(job.name, job.state_index, job.state_key)
        held = ", held by infrastructure" if outcome.held else ""
        lines.append(f"Job {name!r} did not run{held}: {outcome.reason}")
    listed = "\n".join(lines)
    return RunIncomplete(
        f"Workflow job {wf_job} is incomplete: jobs did not run, and none failed. "
        f"A later run resumes it from the store.\n\n{listed}",
        [],
        [],
        not_run,
    )


async def prepare_runnable(runnable):
    return runnable.pickle_task()


# def _list_blocked_tasks(graph):
#     """Generates a list of tasks that can't be run and predecessors that are blocking
#     them to help debugging of broken workflows"""
#     blocked = []
#     for tsk in graph.sorted_nodes:
#         blocking = []
#         for pred in graph.predecessors[tsk.name]:
#             if not pred.done:
#                 matching_name = []
#                 for cache_loc in tsk.readonly_caches:
#                     for tsk_work_dir in cache_loc.iterdir():
#                         if (tsk_work_dir / "_job.pklz").exists():
#                             with open(tsk_work_dir / "_job.pklz", "rb") as f:
#                                 saved_tsk = pickle.load(f)
#                             if saved_tsk.name == pred.name:
#                                 matching_name.append(
#                                     f"{saved_tsk.name} ({tsk_work_dir.name})"
#                                 )
#                 blocking.append((pred, ", ".join(matching_name)))
#         if blocking:
#             blocked.append(
#                 f"\n{tsk.name} ({tsk.checksum}) is blocked by "
#                 + "; ".join(
#                     f"{pred.name} ({pred.checksum}), which matches names of [{matching}]"
#                     for pred, matching in blocking
#                 )
#             )
#     return blocked


def get_open_loop():
    """
    Get current event loop.

    If the loop is closed, a new
    loop is created and set as the current event loop.

    Returns
    -------
    loop : :obj:`asyncio.EventLoop`
        The current event loop

    """
    if os.name == "nt":
        loop = asyncio.ProactorEventLoop()  # for subprocess' pipes on Windows
    else:
        try:
            loop = asyncio.get_event_loop()
        # in case RuntimeError: There is no current event loop in thread 'MainThread'
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        else:
            if loop.is_closed():
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
    return loop
