"""Job payloads of a worker pool (RFC 0005 section 5.2).

A ticket names each job's payload, never a pickle: either a file ``<pool root>/payloads/<sha256>``,
read only after the ownership walk of RFC 0003 section 6.4 passes for that directory and the digest
matches, or JSON carried in the ticket by a codec whose jobs are JSON.
"""

from __future__ import annotations

import hashlib
import json
import os
import typing as ty
from pathlib import Path

import attrs

from pydra.engine.portable.trust import EntryNotTrusted, check_private
from pydra.utils.digest import jcs
from pydra.utils.storagedir import IS_WINDOWS, StorageDir, StoreUnavailable
from pydra.workers.pool.storage import FILE_MODE, POLICY, PRIVATE_PICKLE, _create

if ty.TYPE_CHECKING:
    from pydra.engine.job import Job
    from pydra.environments.base import Environment

__all__ = [
    "JobCodec",
    "PayloadMismatch",
    "PAYLOADS",
    "PrivatePickle",
    "encode_payload",
    "job_fields",
    "read_payload",
    "store_payload",
    "worker_job",
    "write_payload",
]

PAYLOADS = "payloads"
"""The directory of a pool's payload files, under its root, each named by its sha256."""
JSON_MEDIA = "application/json"


class PayloadMismatch(ValueError):
    """A payload that is not the one its ticket names: another digest, or another codec."""


@ty.runtime_checkable
class JobCodec(ty.Protocol):
    """How a pool carries a job from the coordinator to a worker.

    ``name`` is recorded in each payload. A codec whose ``encode`` gives ``application/json`` has its
    jobs carried in the ticket; any other is written to the job's work directory.
    """

    name: str

    def encode(self, job: "Job") -> tuple[bytes, str]:
        """The job's bytes and their media type."""

    def decode(self, data: bytes, store: ty.Any) -> "Job":
        """The job `encode` gave ``data`` for, attached to ``store``."""


@attrs.frozen
class PrivatePickle:
    """The default codec: the job cloudpickled to ``_job.pklz`` in its ``0o700`` work directory, the
    trust ``_job.pklz`` has under the Slurm worker, made explicit and checked."""

    name: ty.ClassVar[str] = PRIVATE_PICKLE
    media_type: ty.ClassVar[str] = "application/vnd.pydra.job+cloudpickle"

    def encode(self, job: "Job") -> tuple[bytes, str]:
        import cloudpickle

        return cloudpickle.dumps(job), self.media_type

    def decode(self, data: bytes, store: ty.Any) -> "Job":
        import cloudpickle

        job = cloudpickle.loads(data)
        if store is not None:
            job.store = store
        return job


def _make_private_dir(path: Path) -> None:
    """Make ``path`` ``0o700`` if it is absent; an existing one is left as it is."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        return
    if not IS_WINDOWS:
        os.chmod(path, 0o700)


def write_payload(codec: JobCodec, job: "Job", root: os.PathLike) -> dict:
    """Encode ``job`` and return its payload for a ticket.

    A JSON encoding is returned inline as ``{"codec", "sha256", "json"}``, the digest taken of its
    JCS form. Any other is written once to ``<root>/payloads/<sha256>`` (``0o600``; the directory
    made ``0o700`` if absent) under the pool's ``root``, and ``{"codec", "path", "sha256"}`` is
    returned; it is read by every attempt of the job and removed only by
    `~pydra.workers.pool.storage.PoolRoot.collect` once no unsettled ticket names it.

    Raises
    ------
    PayloadMismatch
        The payload file holds other bytes than its name digests.
    """
    return store_payload(codec, *encode_payload(codec, job), root)


def encode_payload(codec: JobCodec, job: "Job") -> tuple[bytes, str]:
    """``job`` encoded by ``codec``, as ``(data, media type)``: the half of `write_payload` that
    touches no storage, so its errors are the job's own."""
    return codec.encode(job)


def store_payload(codec: JobCodec, data: bytes, media: str, root: os.PathLike) -> dict:
    """The ticket payload of ``data``, encoded by ``codec``: the half of `write_payload` that writes
    the payload file (see there).

    Raises
    ------
    PayloadMismatch
        The payload file holds other bytes than its name digests.
    """
    if media == JSON_MEDIA:
        value = json.loads(data)
        canonical = jcs(value)
        return {
            "codec": codec.name,
            "sha256": hashlib.sha256(canonical).hexdigest(),
            "json": value,
        }
    digest = hashlib.sha256(data).hexdigest()
    where = Path(root).absolute() / PAYLOADS
    _make_private_dir(where)
    with StorageDir.open_root(where, POLICY, trust="trusted") as handle:
        if _create(handle, digest, data) == "exists":
            raise PayloadMismatch(f"{where / digest} holds other bytes")
        handle.set_mode(FILE_MODE, digest)
    return {"codec": codec.name, "path": str(where / digest), "sha256": digest}


def read_payload(codec: JobCodec, payload: dict, store: ty.Any) -> "Job":
    """The job a ticket's ``payload`` names, decoded by ``codec`` and attached to ``store``.

    A file payload is read only when its work directory and the file pass the ownership walk
    (owned by this user and writable by no one else; on Windows, under the user's local application
    data) and its sha256 is the payload's.

    Raises
    ------
    EntryNotTrusted
        The walk failed.
    PayloadMismatch
        The codec or the digest is not the payload's.
    """
    if payload.get("codec") != codec.name:
        raise ValueError(
            f"the payload's codec is {payload.get('codec')!r}, not {codec.name!r}"
        )
    if "json" in payload:
        data = jcs(payload["json"])
    else:
        path = Path(payload["path"])
        try:
            handle = StorageDir.open_root(path.parent, POLICY, trust="private")
        except StoreUnavailable as err:
            raise EntryNotTrusted(str(err)) from err
        with handle:
            check_private(handle, [path.name])
            with handle.open_read(path.name) as f:
                data = f.read()
    if hashlib.sha256(data).hexdigest() != payload.get("sha256"):
        raise PayloadMismatch(
            f"the payload of {payload.get('path', 'a ticket')} is not its digest's"
        )
    return codec.decode(data, store)


def job_fields(job: "Job") -> dict[str, ty.Any]:
    """What a JSON codec carries of ``job`` beside its task, for `worker_job`: its name, record,
    checksum, absence triples, lookup context, environment and the reference it resolved, element
    (``state_index``, ``state_key``), workflow path (``workflow_path``, ``workflow_elements``),
    resources and ``rerun``; JSON throughout."""
    environment = job.environment
    resolved = attrs.asdict(job.resolved) if job.resolves_reference else None
    return {
        "name": job.name,
        "record": job.record,
        "checksum": job.checksum,
        "absent": [list(t) for t in job.absent],
        "context": job.context,
        "environment": {
            "type": f"{type(environment).__module__}:{type(environment).__qualname__}",
            "fields": {
                f.alias: getattr(environment, f.name)
                for f in attrs.fields(type(environment))
                if f.init
            },
        },
        "resolved": resolved,
        "state_index": job.state_index,
        "state_key": _lists(job.state_key),
        "workflow_path": list(job.workflow_path),
        "workflow_elements": _lists(job.workflow_elements),
        "resources": None if job.resources is None else attrs.asdict(job.resources),
        "rerun": job.rerun,
    }


def worker_job(task: ty.Any, fields: ty.Mapping[str, ty.Any], store: ty.Any) -> "Job":
    """The job `job_fields` gave ``fields`` for, of ``task``, attached to ``store`` on a worker
    copy of a submitter (the process's resident set, the worker's providers): its record,
    checksum, absence triples, context, environment and resolved reference are those carried,
    never rebuilt or resolved again.

    Raises
    ------
    TypeError
        ``store`` is None.
    PayloadMismatch
        The record and absence triples do not give the carried checksum, or the environment is
        not an `~pydra.environments.base.Environment`.
    """
    from pydra.engine.absent import absence_suffix
    from pydra.engine.job import Job
    from pydra.engine.submitter import Submitter
    from pydra.environments.base import ResolvedRef
    from pydra.utils.identity import record_checksum
    from pydra.utils.resources import ComputeResources

    if store is None:
        raise TypeError("worker_job needs the store the job publishes to, not None")
    absent = [tuple(t) for t in fields["absent"]]
    if record_checksum(fields["record"]) + absence_suffix(absent) != fields["checksum"]:
        raise PayloadMismatch(
            f"the record of {fields['name']!r} does not give its checksum"
        )
    submitter = Submitter(worker="debug", store=store)
    submitter._worker_copy = True
    resources = fields["resources"]
    job = Job.carried(
        task,
        submitter,
        fields["name"],
        record=fields["record"],
        checksum=fields["checksum"],
        absent=absent,
        environment=_environment(fields["environment"]),
        state_index=fields["state_index"],
        state_key=_tuples(fields["state_key"]),
        workflow_path=fields["workflow_path"],
        workflow_elements=_tuples(fields["workflow_elements"]),
        resources=None if resources is None else ComputeResources(**resources),
        rerun=fields["rerun"],
    )
    job._context = fields["context"]
    if fields["resolved"] is not None:
        job._resolved = (job.environment, ResolvedRef(**fields["resolved"]))
    job._received = True
    return job


def _environment(carried: ty.Mapping[str, ty.Any]) -> "Environment":
    """The environment `job_fields` carried: its class, imported by ``module:qualname``, made
    from its fields."""
    import importlib

    from pydra.environments.base import Environment

    module, _, qualname = carried["type"].partition(":")
    kind: ty.Any = importlib.import_module(module)
    for part in qualname.split("."):
        kind = getattr(kind, part)
    if not (isinstance(kind, type) and issubclass(kind, Environment)):
        raise PayloadMismatch(f"{carried['type']!r} is not an environment")
    return kind(**carried["fields"])


def _lists(value: ty.Any) -> ty.Any:
    return [_lists(v) for v in value] if isinstance(value, tuple) else value


def _tuples(value: ty.Any) -> ty.Any:
    return tuple(_tuples(v) for v in value) if isinstance(value, list) else value
