"""Job payloads of a worker pool: `JobCodec`, `PrivatePickle` and the ownership walk (RFC 0005 5.2)."""

import base64
import hashlib
import json
import os
import sys

import attrs
import cloudpickle
import pytest
from pathlib import Path

from pydra.engine.portable.trust import EntryNotTrusted
from pydra.utils.digest import jcs
from pydra.workers.pool.codec import (
    PAYLOADS,
    JobCodec,
    PayloadMismatch,
    PrivatePickle,
    read_payload,
    write_payload,
)
from pydra.workers.pool.storage import Ticket, TicketJob

POSIX = sys.platform != "win32"


@attrs.define
class FakeJob:
    """Stands in for a `Job`: the codecs only need something they can encode and give a store."""

    name: str
    store: object = None


@attrs.frozen
class JsonCodec:
    """A codec whose jobs are JSON, carried in the ticket with no pickle."""

    name = "fake-json@1"

    def encode(self, job):
        return json.dumps({"name": job.name}).encode(), "application/json"

    def decode(self, data, store):
        return FakeJob(json.loads(data)["name"], store)


def _work_dir(tmp_path, name="w1"):
    path = tmp_path / "work" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def test_private_pickle_round_trip(tmp_path):
    """`PrivatePickle` writes ``payloads/<sha256>`` 0o600 under the pool root, in a 0o700
    directory no run uses; the payload names it and its sha256, and the read gives the job back with
    the reader's store."""
    codec = PrivatePickle()
    assert isinstance(codec, JobCodec)
    wd = _work_dir(tmp_path)
    payload = write_payload(codec, FakeJob("a"), wd)
    assert set(payload) == {"codec", "path", "sha256"}
    data = cloudpickle.dumps(FakeJob("a"))
    assert payload["codec"] == "private-pickle@1" and payload["path"] == str(
        wd / PAYLOADS / hashlib.sha256(data).hexdigest()
    )
    assert Path(payload["path"]).read_bytes() == data
    assert payload["sha256"] == hashlib.sha256(data).hexdigest()
    if POSIX:
        assert oct(os.stat(wd / PAYLOADS).st_mode & 0o777) == "0o700"
        assert oct(os.stat(payload["path"]).st_mode & 0o777) == "0o600"
    job = read_payload(codec, payload, store="the store")
    assert job == FakeJob("a", "the store")
    assert write_payload(codec, FakeJob("a"), wd) == payload  # the same job again


@pytest.mark.skipif(not POSIX, reason="owners and modes are POSIX")
def test_pickle_in_group_writable_dir_refused(tmp_path):
    """A pickle is read only after the ownership walk: a work directory or a payload file that group
    or others can write is refused, and so is a file whose digest is not the ticket's.
    """
    codec = PrivatePickle()
    wd = _work_dir(tmp_path)
    payload = write_payload(codec, FakeJob("a"), wd)
    os.chmod(wd / PAYLOADS, 0o770)
    with pytest.raises(EntryNotTrusted):
        read_payload(codec, payload, store=None)
    os.chmod(wd / PAYLOADS, 0o700)
    os.chmod(payload["path"], 0o620)
    with pytest.raises(EntryNotTrusted):
        read_payload(codec, payload, store=None)
    os.chmod(payload["path"], 0o600)
    assert read_payload(codec, payload, store=None) == FakeJob("a")
    with pytest.raises(PayloadMismatch):
        read_payload(codec, {**payload, "sha256": "0" * 64}, store=None)
    with pytest.raises(ValueError, match="codec"):
        read_payload(JsonCodec(), payload, store=None)


def test_ticket_never_contains_pickle_payload(tmp_path):
    """A `PrivatePickle` payload in a ticket is a path and a digest: the ticket's bytes hold neither
    the pickle nor its base64; a JSON codec's job travels in the ticket as JSON."""
    codec = PrivatePickle()
    wd = _work_dir(tmp_path)
    job = FakeJob("secret-" + "x" * 64)
    payload = write_payload(codec, job, wd)
    ticket = Ticket(
        queue="cpu",
        node="wf/n",
        jobs=(
            TicketJob(
                checksum="python-" + "a" * 64, fingerprint="b" * 64, payload=payload
            ),
        ),
    )
    data = jcs(ticket.to_json())
    pickled = Path(payload["path"]).read_bytes()
    assert pickled == cloudpickle.dumps(job)
    assert pickled not in data and base64.b64encode(pickled) not in data
    assert b"secret-" not in data

    inline = write_payload(JsonCodec(), FakeJob("j"), wd)
    assert set(inline) == {"codec", "sha256", "json"} and inline["json"] == {
        "name": "j"
    }
    assert not (wd / "_job.json").exists()
    assert read_payload(JsonCodec(), inline, store=1) == FakeJob("j", 1)
    with pytest.raises(PayloadMismatch):
        read_payload(JsonCodec(), {**inline, "json": {"name": "k"}}, store=1)


# -- a job carried as JSON ----------------------------------------------------------------------------


@pytest.fixture
def filled(tmp_path):
    """A job the graph runner formed with a ``fill`` field, so its checksum carries an absence
    suffix, and its submitter."""
    from pydra.engine.runner import GraphRunner
    from pydra.engine.submitter import Submitter
    from pydra.engine.tests.test_absent import Modes, drive, handed_job

    with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
        runner = GraphRunner(
            Modes(xs=[1, -1, 3], x=-1),
            sub.store,
            submitter=sub,
            on_error="raise_at_end",
        )
        drive(runner)
        job = handed_job(runner, "S")
        assert job.absent and job.checksum != job.unsuffixed_checksum
        yield job, sub


def test_a_job_carried_as_json_keeps_its_checksum(filled):
    """`job_fields` is JSON, and `worker_job` gives the same job back on a worker copy of a
    submitter: its record, checksum, absence triples, context, element and path are carried, never
    rebuilt, so the checksum a ``fill`` field suffixed stays; a job built from the task alone
    loses the suffix."""
    from pydra.engine.job import Job
    from pydra.workers.pool.codec import job_fields, worker_job

    job, sub = filled
    fields = json.loads(json.dumps(job_fields(job)))
    carried = worker_job(job.task, fields, sub.store)
    assert carried.checksum == job.checksum and carried.record == job.record
    assert carried.absent == job.absent and carried.context == job.context
    assert (carried.name, carried.state_index, carried.state_key) == (
        job.name,
        job.state_index,
        job.state_key,
    )
    assert carried.workflow_path == job.workflow_path
    assert carried.workflow_elements == job.workflow_elements
    assert carried.resources == job.resources and carried.rerun == job.rerun
    assert carried.submitter._worker_copy and carried.store is sub.store
    assert Job(task=job.task, submitter=sub, name=job.name).checksum != job.checksum
    with pytest.raises(TypeError, match="store"):
        worker_job(job.task, fields, None)


@pytest.mark.parametrize("field", ["record", "checksum", "absent"])
def test_worker_job_refuses_a_record_not_digesting_to_its_checksum(filled, field):
    """A carried record, checksum or absence list that does not give the checksum is
    `PayloadMismatch`."""
    from pydra.workers.pool.codec import job_fields, worker_job

    job, sub = filled
    fields = json.loads(json.dumps(job_fields(job)))
    if field == "record":
        fields["record"]["job"] = {"forged": True}
    elif field == "checksum":
        fields["checksum"] = job.unsuffixed_checksum
    else:
        fields["absent"] = []
    with pytest.raises(PayloadMismatch):
        worker_job(job.task, fields, sub.store)


def test_job_on_another_submitter_is_the_same_job(filled, tmp_path):
    """`Job.on` gives the job under another submitter and store with the same record, checksum,
    absence triples, element and path, and that store's context; a task differing in a keyed
    field is refused."""
    from pydra.engine.submitter import Submitter

    job, _ = filled
    with Submitter(worker="debug", cache_root=tmp_path / "other") as other:
        moved = job.on(other, name="moved")
        assert moved.submitter is other and moved.store is other.store
        assert (moved.checksum, moved.record, moved.absent) == (
            job.checksum,
            job.record,
            job.absent,
        )
        assert (moved.state_index, moved.state_key, moved.workflow_path) == (
            job.state_index,
            job.state_key,
            job.workflow_path,
        )
        assert moved.name == "moved" and moved.context == job.context
        assert job.on(other, task=type(job.task)(a=0)).checksum == job.checksum
        with pytest.raises(ValueError, match="keyed"):
            job.on(other, task=type(job.task)(a=5))


def test_a_container_job_carried_runs_the_image_its_record_names(tmp_path, monkeypatch):
    """A shell job in a container keeps its environment and resolved image through `job_fields`,
    `worker_job` and `Job.on`: the image a moved tag now resolves to is never run, the one the
    record names is."""
    from pydra.compose import shell
    from pydra.engine.job import Job
    from pydra.engine.submitter import Submitter
    from pydra.environments import base, docker
    from pydra.workers.pool.codec import job_fields, worker_job

    digests = iter(["sha256:" + "a" * 64, "sha256:" + "b" * 64])

    def resolve(self):
        digest = next(digests, "sha256:" + "b" * 64)
        return base.ResolvedRef(f"docker@1:{digest}", f"{self.image}@{digest}")

    monkeypatch.setattr(docker.Docker, "resolve", resolve)
    Echo = shell.define("echo <text:str>")
    env = docker.Docker(image="busybox", tag="1.36")
    with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
        job = Job(task=Echo(text="hi"), submitter=sub, name="echo", environment=env)
        named = "sha256:" + "a" * 64
        assert job.record["job"]["environment"] == f"docker@1:{named}"
        fields = json.loads(json.dumps(job_fields(job)))
        with Submitter(worker="debug", cache_root=tmp_path / "other") as other:
            for moved in (worker_job(job.task, fields, sub.store), job.on(other)):
                assert moved.environment == env and moved.checksum == job.checksum
                assert moved.resolved.run == f"busybox@{named}"


def _decoded(job, store, **inputs):
    """``job`` as a JSON codec decodes it: a task built again from ``inputs``, the job's fields
    carried."""
    from pydra.workers.pool.codec import job_fields, worker_job

    fields = json.loads(json.dumps(job_fields(job)))
    return worker_job(type(job.task)(**inputs), fields, store)


def test_a_decoded_job_accepting_an_absent_runs(tmp_path):
    """A decoded job whose field accepts an ``Absent`` runs on it and keeps its checksum."""
    from pydra.compose import python
    from pydra.engine.absent import Absent
    from pydra.engine.job import Job
    from pydra.engine.submitter import Submitter

    @python.define(inputs={"a": python.arg(type=int, absent="accept")})
    def Accepts(a) -> str:
        return type(a).__name__

    with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
        job = Job(task=Accepts(a=Absent("unset")), submitter=sub, name="acc")
        checksum = job.checksum
        decoded = _decoded(job, sub.store, a=Absent("unset"))
        assert decoded.run().outputs.out == "Absent"
        assert (
            decoded.checksum
            == checksum
            == Job(task=Accepts(a=Absent("unset")), submitter=sub, name="acc").checksum
        )


@pytest.mark.parametrize("change", [False, True])
def test_a_decoded_job_checks_its_file_against_its_record(tmp_path, change):
    """A decoded job with a File input runs when the file is as recorded, and reports the
    field when the file changed during the run."""
    from fileformats.generic import File

    from pydra.compose import python
    from pydra.engine.job import Job
    from pydra.engine.submitter import Submitter

    @python.define
    def Appends(f: File, change: bool) -> int:
        if change:
            with open(f, "a") as handle:
                handle.write("x")
        return 1

    path = tmp_path / "in.txt"
    path.write_text("x")
    with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
        job = Job(task=Appends(f=path, change=change), submitter=sub, name="app")
        decoded = _decoded(job, sub.store, f=path, change=change)
        if not change:
            assert decoded.run().outputs.out == 1
            return
        with pytest.raises(RuntimeError, match="(?s)hashes have changed.*- f:"):
            decoded.run()
        # committed errored: a later submission runs it again, never serves it
        with pytest.raises(RuntimeError, match="hashes have changed"):
            _decoded(job, sub.store, f=path, change=change).run()
        assert path.read_text() == "xxx"


def test_a_nested_job_carries_its_element_path(tmp_path):
    """A nested leaf's `workflow_elements` survive JSON as tuples, and `Job.on` keeps them."""
    from pydra.engine.submitter import Submitter
    from pydra.engine.tests.test_runner_reporting import TwoDeep, runner_for
    from pydra.workers.pool.codec import job_fields, worker_job

    with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
        runner = runner_for(sub, TwoDeep(xs=[5, 7]))
        leaves = []
        while not leaves:
            leaves = [j for j in runner.ready().dispatch if j.name == "n"]
        leaf = min(leaves, key=lambda j: j.workflow_path)
        assert leaf.workflow_elements == (("mid", None), ("m", 0))
        fields = json.loads(json.dumps(job_fields(leaf)))
        assert worker_job(leaf.task, fields, sub.store).workflow_elements == (
            ("mid", None),
            ("m", 0),
        )
        assert leaf.on(sub).workflow_elements == leaf.workflow_elements
