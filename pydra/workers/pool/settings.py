"""The settings every process of a pool reads (RFC 0005 sections 4.3, 5.3)."""

from __future__ import annotations

import attrs

from pydra.engine.lease import LeaseSettings
from pydra.utils.retry import Backoff, Tries

__all__ = ["PoolSettings"]


def _fraction(_inst, attribute, value) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{attribute.name} is in [0, 1], not {value!r}")


def _positive(_inst, attribute, value) -> None:
    if value is not None and value <= 0:
        raise ValueError(f"{attribute.name} must be positive, not {value!r}")


def _within_poll_s(inst, attribute, value) -> None:
    if value > inst.poll_s:
        raise ValueError(
            f"{attribute.name} ({value!r}) must not exceed poll_s ({inst.poll_s!r}): "
            "lower it with poll_s"
        )


@attrs.frozen
class PoolSettings:
    """How a pool's processes poll, wait and bound calls. Each default and its derivation is
    in RFC 0005 section 5.3.

    Attributes
    ----------
    lease : LeaseSettings
        The pool's lease settings; a worker whose staleness fields differ refuses to start.
    poll_s : float
        Most seconds between two polls: a worker's for a claim, the coordinator's for outcomes. The
        coordinator lists the workers and the stop mark is looked for this often. A worker with
        nothing to claim for longer than this may take up to ``poll_s`` to notice a new ticket.
    first_poll_s : float
        Seconds to the first poll after progress, doubled at each poll up to ``poll_s``; default
        0.25, or ``poll_s`` when that is less. Progress is, for a worker, a ticket claimed and run;
        for the coordinator, a ticket written, first seen claimed or settling a job, or a worker
        first seen ready.
    poll_cost_factor : float
        A wait is at least this many times the seconds the last poll spent on its listings, up to
        ``poll_s``. The listings are a worker's for a claim, and the coordinator's of the marks,
        the claims and the outcomes of each ticket that settled more jobs: about
        ``1 / poll_cost_factor`` of its time, more once the factor asks for a wait past
        ``poll_s``. Reading what they show, each record once, comes on top. A submission is
        written at once, and leaves the listings until then.
    idle_polls : int
        Polls of ``poll_s`` with nothing to claim after which a worker exits.
    orphan_after_s : float
        Seconds without a live coordinator after which a substrate's worker exits.
    call_timeout : float, optional
        A call's bound for a job that declares no ``time``; None: no deadline.
    timeout_grace : float
        Seconds added to a call's deadline before its beater kills it.
    drain_s : float
        Seconds a worker given SIGTERM waits for its call before releasing its claims.
    coordinator_wait : float, optional
        Seconds a coordinator waits for another live one before ``PoolBusy``; None: no bound.
    max_queued_jobs : int, optional
        Tickets' jobs per queue not yet settled; None: 4 x ``quantum_jobs`` x ``max_workers``.
        Under ``quantum_jobs`` x ``max_workers``, a worker may wait for a ticket while others run.
    target_wall_s : float
        Seconds a queue's waiting jobs should take with the workers scaling starts.
    unmeasured_workers : int
        Workers wanted per queue while no per-job time is measured.
    preemption_budget : int
        Drains a job's attempts may be cut by, placed again uncharged; past it, a crash.
    squeue_timeout : float
        Seconds a worker waits for ``squeue`` to report its allocation's end when Slurm sets no
        ``SLURM_JOB_END_TIME``.
    recheck_fraction : float
        Fraction of settled jobs re-run alone and compared (RFC 0005 section 4.4); 0: none.
        The re-check runs in the coordinator's process, on its host's CPU, so a pool whose
        classes are not all cpu refuses a fraction above 0.
    start_deadline_s : float, optional
        Seconds of a failure streak after which a class with waiting jobs is broken; None: never.
    start_deadline_failures : int
        Failed attempts a streak needs, with ``start_deadline_s``, to break a class.
    max_warm_sessions : int
        Warm environments a worker keeps open (least recently used idle one closed first).
    probe_samples : int
        Calls a batch size needs before the batch probe judges it.
    probe_gain : float
        The cut in seconds per unit a doubled batch must give for the probe to keep doubling.
    by_reference : bool
        The pool reports done jobs by reference, so a worker serves a stored result reading its
        context alone; written by `WarmPool` from its ``by_reference``.
    store : dict, optional
        The payload (`~pydra.workers.pool.codec.write_payload`, ``StoreDescription``) of the
        plain-JSON description of the store the pool's jobs publish to, which a worker rebuilds
        and attaches each decoded job to; written by `WarmPool`. None: each job keeps the store
        it carries.
    """

    lease: LeaseSettings = attrs.field(factory=LeaseSettings)
    poll_s: float = attrs.field(default=5.0, validator=_positive)
    first_poll_s: float = attrs.field(validator=[_positive, _within_poll_s])
    poll_cost_factor: float = attrs.field(default=20.0, validator=_positive)
    idle_polls: int = attrs.field(default=12, validator=_positive)
    orphan_after_s: float = attrs.field(default=600.0, validator=_positive)
    call_timeout: float | None = attrs.field(default=None, validator=_positive)
    timeout_grace: float = attrs.field(default=60.0, validator=_positive)
    drain_s: float = attrs.field(default=20.0, validator=_positive)
    coordinator_wait: float | None = attrs.field(default=None, validator=_positive)
    max_queued_jobs: int | None = attrs.field(default=None, validator=_positive)
    target_wall_s: float = attrs.field(default=600.0, validator=_positive)
    unmeasured_workers: int = attrs.field(default=1, validator=_positive)
    preemption_budget: int = attrs.field(default=3, validator=attrs.validators.ge(0))
    squeue_timeout: float = attrs.field(default=60.0, validator=_positive)
    recheck_fraction: float = attrs.field(default=0.0, validator=_fraction)
    start_deadline_s: float | None = attrs.field(default=120.0, validator=_positive)
    start_deadline_failures: int = attrs.field(default=3, validator=_positive)
    max_warm_sessions: int = attrs.field(default=4, validator=_positive)
    probe_samples: int = attrs.field(default=3, validator=_positive)
    probe_gain: float = attrs.field(default=0.05, validator=_fraction)
    by_reference: bool = False
    store: dict | None = None

    @first_poll_s.default
    def _first_poll_s(self) -> float:
        return min(0.25, self.poll_s)

    def polling(self) -> Tries:
        """The waits between polls after progress: ``first_poll_s``, doubling up to ``poll_s``."""
        return Backoff(first=self.first_poll_s, cap=self.poll_s).tries()

    def cost_wait(self, cost: float) -> float:
        """The least seconds between a poll whose listings took ``cost`` seconds and the next."""
        return min(self.poll_cost_factor * cost, self.poll_s)

    def to_json(self) -> dict:
        record = attrs.asdict(self, recurse=False)
        record["lease"] = self.lease.to_json()
        return record

    @classmethod
    def from_json(cls, record: dict) -> "PoolSettings":
        """The settings `to_json` wrote; a missing field takes its default.

        Raises
        ------
        ValueError
            An unknown field.
        """
        known = {f.name for f in attrs.fields(cls)}
        unknown = set(record) - known
        if unknown:
            raise ValueError(f"unknown pool settings: {sorted(unknown)}")
        fields = dict(record)
        if "lease" in fields:
            fields["lease"] = LeaseSettings.from_json(fields["lease"])
        return cls(**fields)
