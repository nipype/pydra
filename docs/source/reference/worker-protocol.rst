Worker protocol
===============

A warm pool (``pydra.workers.pool``, RFC 0005) is a directory on shared storage. The submitting
process (the *coordinator*) and the workers never talk to each other directly: every exchange is a
file or a directory in the pool, and every exclusion is a
:class:`~pydra.engine.lease.DirectoryLease` judged on the storage's clock. This page is the
reference for that protocol: the layout, the records, and the rules each party follows. The
implementation is ``pydra.workers.pool.storage`` (the layout), ``pydra.workers.pool.pool`` (the
coordinator) and ``pydra.workers.pool.worker`` (the worker).


Layout
------

::

    <root>/                                   0700, owned by the pool's user
      pool.json                               "pool@1": pool id, the four LeaseSettings, codec,
                                              owner uid, segment size, probe results
      coordinator/<epoch>/                    one per coordinator, taken by mkdir:
                                              lease/, ended, faults.json
      classes/<name>.json                     a WorkerClass, as canonical JSON
      queues/<label>/                         label = sha256 of the queue name
        name                                  the queue name, written once
        tickets/<digest>.json                 a ticket; digest = sha256 of its canonical bytes
        segments/<seq>/slot-<n>               the index: a file holding a ticket digest
        segments/<seq>/jobs-<n>-<count>       the job count of slot n's ticket
        segments/<seq>/res-<n>                slot n's ticket is resolved
        segments/<seq>/retired                every slot of the segment is taken and resolved
        slotted/<digest>                      the ticket's first slot, "<seq>/<n>"
        claims/<digest>.lease/                the claim's DirectoryLease
        losses/<digest>/<n>                   a takeover of the ticket
        outcome/<digest>/<job>-<attempt>.json one per job and attempt; the first writer wins
        settled/<digest>-<count>              the ticket's outcome count reached <count>
        held-<epoch>-<label>                  a hold of a residency on this queue
        faults/<epoch>-<label>/<n>            an infrastructure fault of a residency in an epoch
      follow/<job>/<g>                        generation g of a job: the ticket that holds it
      follow/<job>/<g>.started                attempt <pool id>.<g> was started, and by whom
      workers/<token>/                        lease/, ready.json, samples.jsonl, calls/,
                                              ended.json
      payloads/<sha256>                       a job's payload, read by every attempt of the job
      calibration/                            measurements (the default DirectoryCalibration)
      private/                                settings, Slurm logs; 0700

``<job>`` is ``<checksum>-<fingerprint>`` when that is a plain lower-case name of at most 200
characters, else ``h-<sha256>`` of the two. A queue is named ``<class>``, or
``<class>#<residency digest>`` when the jobs' resident state is routed (the default), so that the
jobs of one model share a queue.

**Every file is created once and never modified.** It is staged under a private name, flushed,
linked to its name and its directory flushed. A create that meets ``EEXIST`` reads the file back
and counts it as its own when the bytes, which carry a fresh uuid, are its own (a lost reply to a
retransmitted request). ``ESTALE`` on a read is read as absent. No symlink is made and no
host-bound lock (``flock``, a lock file) is taken, so a coordinator or a worker killed on one host
can be taken over from any other.


Records
-------

Ticket (``pool-ticket@1``)
    Up to ``quantum_jobs`` jobs of one node and one queue: for each job its ``checksum`` and
    ``fingerprint`` (its address in the store), the pool ``attempt`` that put it, the runner's
    attempt (for reporting), its payload (``{"codec", "path", "sha256"}``) and its units; the
    residency the jobs need; the batch size; the binding roots; and the ``ladder``, the classes the
    jobs may move up to.
Follow generation
    ``{"ticket", "queue", "attempt", "cause", "phase", "prior", "charged", "uuid"}``. ``cause`` is
    ``put``, ``replaced``, ``split``, ``takeover``, ``restart`` or ``ladder``. The newest generation
    names the ticket that holds the job and the attempt it runs under, ``<pool id>.<g>``. Moving a
    job writes generation ``g + 1``; nothing is removed while the pool lives (``collect`` keeps the
    highest).
Outcome (``pool-outcome@1``)
    One per job and attempt: ``done``, ``failed`` (with the typed fault), ``held``, ``withdrawn``
    (``cancel`` or ``refused``, the latter re-placed one class up the ladder) or ``expired`` (a call
    past its deadline).
Worker records
    ``ready.json`` (written once the worker has checked the pool's settings and its hardware: the
    class, the device memory read, the GPUs and CPUs it may use), ``samples.jsonl`` (one sample per
    job: wall time, peak host and device memory, whether the residency was cold), ``calls/<seq>.json``
    before each call and ``<seq>.done`` after it. ``ended.json`` is written by the coordinator (see
    `Leases and liveness`_).
``faults.json``
    Written once by each coordinator into its epoch: the ``FaultBudgets``, the classifier as a
    ``module:qualname`` reference and the calibration directory. Every worker, however started,
    reads the newest epoch's.


Payloads and trust
------------------

The default codec, ``PrivatePickle``, cloudpickles each job once to ``payloads/<sha256>`` under the
pool's 0700 root. A worker reads a payload only after checking that ``payloads/`` belongs to its
own user and that no component of the path is writable by others, and that the digest matches the
ticket. A pool is single-user: ``pool.json`` records the owner's uid and a worker of another uid
refuses it. Another codec (a ``JobCodec``: ``encode(job)`` and ``decode(bytes, store)``) can carry
jobs as JSON in the ticket.


Leases and liveness
-------------------

Every exclusion is a named ``DirectoryLease`` (``DirectoryLease.at``, a path lease): the coordinator's lease per
epoch, each worker's lease and each ticket's claim. A lease is taken by ``mkdir`` and kept alive by
a heartbeat that makes and removes an entry in the holder's token directory every
``renew_fraction * stale_after`` seconds. Another process takes it over once the newest mark in it
is older than ``stale_after`` on the storage clock; takeover renames the holder's token directory,
so of several takers exactly one succeeds, and a holder that was taken over learns it at its next
heartbeat or when it calls ``prove()``.

The taker's own directory is in the lease before the holder's is moved, so the lease is never free
in between, and whoever holds it has recorded the loss. With ``X`` the holder's token and ``T``
the taker's, the lease directory holds, when the taker dies or stalls *after* each step:

.. list-table::
   :header-rows: 1
   :widths: 30 26 24 20

   * - Step of the taker
     - The lease holds
     - Who may go on
     - The loss of ``X``
   * - judged ``X``
     - ``X``
     - any taker, at once
     - counted by the one that wins
   * - made its directory, with its record
     - ``X``, ``gone-m(T)``
     - any taker, at once; ``X`` too, if it still runs
     - counted by the one that wins; none if ``X`` releases
   * - moved ``X`` (one rename, one winner)
     - ``gone-t(T)``, ``gone-m(T)``
     - this taker; another once ``gone-m(T)`` is stale
     - counted by the one that goes on
   * - gave its directory its name: holds the lease
     - ``gone-t(T)``, ``T``
     - this taker; another once ``T`` is stale
     - counted by the one that goes on
   * - recorded the loss (``losses/<digest>/<n>``)
     - ``gone-t(T)``, ``T``
     - as above
     - recorded; a later taker finds the token in ``losses/`` and does not record it again
   * - named it as counted
     - ``gone-X``, ``T``
     - as above
     - recorded
   * - removed it
     - ``T``
     - as above
     - recorded

``gone-m(T)`` and ``gone-t(T)`` are 32 hex digits derived from ``T``. A taker that takes over a
taker makes the same steps, with ``gone-m(T)`` or ``T`` as the entry it moves, and
records ``T`` as lost too. A taker that gives up, for example because
the loss could not be written, removes its own directory and leaves ``gone-t(T)``, which any other
takes at once. One that stalled past ``stale_after`` finds its directory gone at its next rename or
at the ``prove()`` before it removes anything, and changes nothing but its own directory.

On a network file system:

* moving ``X`` is one rename by name on the server and uses no listing. A listing or attributes from
  before a takeover only make a taker try, and its rename then finds nothing;
* a taker's look for another holder, after its own rename in the same directory, does use a listing.
  It matters only where another process listed the lease in the middle of these renames. The NFS
  client drops its cached listing of a directory it has changed itself;
* what a listing does not show yet of an earlier takeover is not counted by that taker. It stays, and
  the next one counts it.

A worker of a version without these steps can use the same pool. It clears ``gone-`` entries as
remains, so it may take a lease without a loss record, as before, and the taker it overtook
usually finds its directory or its record gone and gives up.

A ticket's claim names its worker, and is taken over before it is stale in one case: the worker's
directory holds ``ended.json``. A coordinator writes it for a worker process it started itself on
this host, ``attribute_delay`` after that process, its process group and the process groups of its
providers are known to have ended. The takeover is the same, loss record included. A worker that
judged a claim live does not judge it again for one renewal interval, but looks for the mark of
its holder at every poll: for each queue, one file opened for each worker that has a claim in it,
however many tickets that worker has, and usually not found. On a network file system each is one
lookup on the server, or none while the client still remembers that the file was missing, which
delays the notice by ``attribute_delay`` at most. The mark is not
written, and age decides, for a worker on another host or started by hand or by Slurm, on Windows,
after the coordinator stopped the worker by force, and where the worker's last call ran a shell task
in an environment whose command may outlive it (``Environment.detached``: a Docker container
outlives its client), or took a lease of the store's own (a
``PickleStore``, or a job that can resume).

.. warning::

   A process that a job starts in a session of its own (``start_new_session``, ``setsid``, a daemon,
   a container the job starts itself) is not seen. When the worker is killed, it may still run while
   the next worker runs the job again.

A named lease may also be taken under an open directory, with
``DirectoryLease.under(storage_dir, "name.lease", settings, mode=0o750)``, where ``storage_dir``
is a descriptor-backed :class:`~pydra.utils.storagedir.StorageDir`. Its on-disk form and protocol
are a path lease's, so the two exclude each other while the directory keeps its path. It differs
in that:

* each take works through a handle of the directory of its own, closed at release, so closing
  ``storage_dir`` does not affect a taken lease; ``holder()`` of a lease not taken reads through
  ``storage_dir``, which must be open;
* no operation, the storage probe included, follows a symlink: a symlink at the lease's name is
  judged as a stale legacy lock, and a symlinked ``holder.json`` reads as unreadable, which
  defers takeover to ``max_honoured_stale_after``;
* it keeps working after the directory is renamed; a path lease at the old path then no longer
  excludes it;
* it is beaten by its own thread, never by a ``LeaseBeater``;
* it needs POSIX: a path-backed ``StorageDir``, as on Windows, is refused with
  ``PlatformUnsupported``;
* a take after the directory was removed raises ``FileNotFoundError``.

For both forms, ``mode`` gives the lease and token directories that mode whatever the umask, and
anything that is not a directory where a holder's token directory should be (a file or a
symlink) is cleared as stale remains without being followed. A wait started with ``try_take()``
and given up is closed with ``__exit__``.

``pool.json`` records the four staleness fields of the pool's ``LeaseSettings`` (``stale_after``,
``renew_fraction``, ``attribute_delay``, ``timeout``); a process whose settings differ in any of
them refuses the pool. ``attribute_delay`` is how late a client may see a directory's mtime;
``pydracli pool probe <root>`` measures it and the pool refuses a root that is slower than it says.

A worker does not beat its leases from a thread of its own process, where a call holding the GIL
could starve the heartbeat. It starts a *beater* process (``LeaseBeater``) before importing any
provider, takes every lease with ``beat="external"`` and hands it to the beater, which beats any
number of token directories. Each call carries a deadline the beater enforces: past it, the beater
writes the call's ``expired`` outcomes and stops beating its claim. The worker pings its beater
while a call runs and proves its claims only while the beater answers; with a dead beater it writes
the expired outcomes itself and recycles.


The coordinator
---------------

1. **Epoch.** A new coordinator waits while another coordinator's lease is live
   (``PoolSettings.coordinator_wait`` bounds the wait), then takes the next epoch by ``mkdir`` and
   writes ``faults.json``. A coordinator that sees a newer epoch stops writing and reports its open
   jobs not run.
2. **Place.** Each job submitted is placed on a worker class and a queue (``place``, under the
   pool's ``Fit``); a job that fits no class is failed at once with its reasons.
3. **Follow or put.** A job already held by a live ticket (a predecessor's, on resume) is followed,
   not put again. Otherwise its payload is written, then its ticket, then its slot in the queue's
   index, at most ``max_queued_jobs`` unsettled jobs per queue; the rest wait in the process, and a
   ticket of them is written once settled jobs leave room for ``quantum_jobs`` (or for all that
   wait, or the whole queue, when that is fewer).
4. **Scale.** Every ``poll_s``, and when jobs are submitted, the coordinator lists its substrate's
   workers and starts the ones each class's waiting jobs want, while the substrate allows. A worker
   that leaves without a ready mark is a failed start; the class backs off. While the ready mark of
   a worker that left cannot be read, its class starts no other. A class is broken, and its
   jobs are held with the latest start error, after ``start_failures`` failed starts in a row, or
   at a failed start once the streak has ``start_deadline_failures`` failures and
   ``start_deadline_s`` has passed since its first, with no worker of the class live. A streak ends
   when the class has no waiting jobs. A ticket write that fails puts its jobs back to wait for the
   next write, and a queue's writes failing by the same rule break its class too; a job its codec
   cannot encode is ``Failed`` on its own. ``WarmPool.release_hold``, or a ``retry`` of a held job,
   lifts the break with a fresh streak. Each failed start, listing, write or encoding, and each
   broken or released class, is a pool event: a ``pydra.pool`` log record whose ``event`` attribute
   names it.
5. **Settle.** Each poll it lists ``settled/`` of each queue and reads a ticket's outcomes only
   when its count moved, reporting each job's newest outcome: a ``done`` job's result is read back
   from the store, or, for a pool made with ``by_reference=True``, the job's commit record
   (``_committed.json``) is read and the ``Committed`` naming its entry reported, without reading
   the entry. A job whose newest outcome is a file that is still not an outcome record at a second
   poll is ``Failed`` with a ``MalformedOutcome`` fault naming the file (``UnknownOutcome`` when its
   kind is one this version does not know); submitted again, it gets a new ticket. What a poll cannot
   read (a queue's marks, claims or holds, a ticket, an outcome, a job's generations, a worker's
   ready mark) is read again at the next poll and holds up nothing else. The error is logged
   (``poll_failed``), and again each ``stale_after`` while it lasts. Each ``poll_s`` it also reads
   the hold marks of the queues where a ticket it follows is not claimed, and reports the open jobs
   of a held residency ``NotRun(held=True)`` after the outcomes of that poll.
6. **Release a hold.** ``WarmPool.release_hold(worker_class, residency=label)`` withdraws, each
   under its claim, the jobs of the label's tickets that no run follows (every ticket of the queue
   for a warm environment's label), then removes the label's fault records and its marks. While a
   job of the label is open, or a worker has one of the tickets, the hold stays and it returns
   ``False``. ``pydracli pool release-hold`` makes the same release from another process: which
   tickets a live coordinator follows cannot be read, so while there is one the hold stays if it has
   any ticket. A coordinator puts a followed job again that another process withdrew.
7. **Close.** ``close`` writes the epoch's ``ended`` mark and, when the coordinator still holds the
   newest epoch, stops the workers its substrate lists.


The worker
----------

``pydracli pool worker --root <pool> --class <name>`` (or ``python -m pydra.workers.pool.worker``):

1. **Start.** Open the pool; refuse its settings if they differ; start the beater; take the worker
   lease; read the hardware and refuse a class whose ``gpu_type`` or ``gpus`` it does not match
   (exit 4); write ``ready.json``.
2. **Claim** tickets of the class's queues: the queue served last while its quantum
   (``quantum_jobs`` jobs or ``quantum_s`` seconds) lasts, then the queue whose oldest waiting
   ticket is oldest. A claim that takes a stale one over records the loss in ``losses/`` and places
   the open jobs again under fresh generations: a lone job under ``takeover``, two or more
   ``split``; a job whose attempt expired is looked up in the store first.
3. **Load** the ticket's residency through the process's resident set, on the granted device; the
   set's budget is the class's ``mem`` and its share of a device (``gpu_mem`` over
   ``workers_per_device``), each less the worker's baseline bytes once read, and charged with the
   bytes each provider measures right after its load. A failure there is a fault of the residency,
   never of a job. A load out of memory moves the jobs up the ladder
   (``phase: "load"``, uncharged) and is recorded as an ``UnfitRecord``.
4. **Run** each job under the attempt of its newest generation, with the claim as its
   de-duplication lease, proved before the result is published to the store.
5. **Settle** each job as it finishes: its sample, its outcome, the ticket's settled mark.
6. **Exit** after ``idle_polls`` empty polls of ``poll_s``; on SIGTERM after settling the finished jobs and
   releasing the rest; when started by a substrate, after ``orphan_after_s`` with no live
   coordinator; and recycling (exit 5) after a call's deadline passed or the beater died. Resident
   state is closed on exit, process groups included.


Faults
------

The classifier (``pydra.workers.pool.faults.classify`` by default) types each failure as content
(the task's own error; retried up to ``content_attempts`` runs), resource (out of memory or a
timeout; the job moves up its ladder, at most ``resource_moves`` times), infrastructure (a crash of
the state, a failed load; after ``infrastructure_replacements`` in one epoch the residency is held
on its queue) or policy. A crash alone in its call is charged to the job, up to
``crashes_charged``. The budgets are the coordinator's ``FaultBudgets``, read by every worker from
``faults.json``.


Outcomes seen by the run
------------------------

Every job submitted to a pool is reported exactly once: as its ``Result`` (or its ``Committed``
under ``by_reference=True``, which the caller reads through the store with
``store.read_committed(job, committed)``; a ``GraphRunner`` does so itself), as ``Failed`` (the
typed fault, or ``UnplaceableJob``), or as ``NotRun`` (``held=True`` for a broken class or a held
residency). Each call's facts (``pool-facts@1``: the class, the hardware, whether the residency was
cold, the calls since its load) reach the audit record and ``Result.runtime``; under a store whose
identity lists ``pool`` in ``recorded_only`` they also enter the execute context, where they are
recorded and never part of the job's identity, so a warm and a cold run share one slot in the
store. A pool refuses a store whose identity would key them.
