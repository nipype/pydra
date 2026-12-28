import logging
import sys
from datetime import datetime
from pathlib import Path

import cloudpickle as cp
import pytest

from pydra.compose import workflow
from pydra.engine.job import Job, load_and_run, save
from pydra.engine.result import Result
from pydra.engine.submitter import Submitter
from pydra.engine.tests.utils import Multiply, RaiseXeq1


@pytest.mark.skipif(
    sys.platform.startswith("win"), reason="symlinks not supported on Windows"
)
def test_result_falls_back_to_cache_dir_ref(tmp_path):
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    cache_dir_ref = tmp_path / "workflow" / "_nodes" / "mult"
    submitter = Submitter(cache_root=cache_root, store="pickle")
    cache_dir_ref.parent.mkdir(parents=True)
    cache_dir_ref.symlink_to("missing-cache-dir", target_is_directory=True)

    original = Job(
        name="mult",
        task=Multiply(x=2, y=10),
        submitter=submitter,
        cache_dir_ref=cache_dir_ref,
    )
    original.create_cache_dir_ref()
    original.run()

    assert cache_dir_ref.resolve() == original.cache_dir

    lookup = Job(
        name="mult",
        task=Multiply(x=2, y=10),
        submitter=submitter,
        cache_dir_ref=cache_dir_ref,
    )
    lookup._checksum = "changed-checksum"

    result = lookup.result()

    assert result is not None
    assert result.outputs.out == 20
    assert result.cache_dir == cache_dir_ref.resolve()


def test_cache_dir_ref_oserror_is_nonfatal(tmp_path, monkeypatch, caplog):
    cache_dir_ref = tmp_path / "workflow" / "_nodes" / "mult"
    job = Job(
        name="mult",
        task=Multiply(x=2, y=10),
        submitter=Submitter(cache_root=tmp_path, store="pickle"),
        cache_dir_ref=cache_dir_ref,
    )
    path_exists = Path.exists

    def raise_for_reference(path):
        if path == cache_dir_ref:
            raise OSError(22, "Invalid argument", path)
        return path_exists(path)

    monkeypatch.setattr(Path, "exists", raise_for_reference)

    with caplog.at_level(logging.WARNING, logger="pydra"):
        job.create_cache_dir_ref()

    assert "Could not create cache reference" in caplog.text


@pytest.mark.skipif(
    sys.platform.startswith("win"), reason="symlinks not supported on Windows"
)
def test_top_level_run_refs(tmp_path, monkeypatch):
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 11, 30, 16, 57, 59, tzinfo=tz)

    monkeypatch.setattr("pydra.engine.submitter.datetime", FixedDateTime)

    @workflow.define
    def Worky(x, y):
        mult = workflow.add(Multiply(x=x, y=y), name="mult")
        return mult.out

    with Submitter(cache_root=tmp_path, store="pickle") as submitter:
        first = submitter(Multiply(x=2, y=10))
        second = submitter(Multiply(x=2, y=10))
        workflow_result = submitter(Worky(x=2, y=10))

    run_refs = {path.name: path for path in (tmp_path / "runs").iterdir()}

    assert set(run_refs) == {
        "Multiply-20261130165759",
        "Multiply-20261130165759-1",
        "Worky-20261130165759",
    }
    assert run_refs["Multiply-20261130165759"].resolve() == first.cache_dir
    assert run_refs["Multiply-20261130165759-1"].resolve() == second.cache_dir
    assert run_refs["Worky-20261130165759"].resolve() == workflow_result.cache_dir


def test_save(tmpdir):
    outdir = Path(tmpdir)
    with pytest.raises(ValueError):
        save(tmpdir)
    foo = Job(name="mult", task=Multiply(x=1, y=2), submitter=Submitter(store="pickle"))
    # save job
    save(outdir, job=foo)
    del foo
    # load saved job
    job_pkl = outdir / "_job.pklz"
    foo: Job = cp.loads(job_pkl.read_bytes())
    assert foo.name == "mult"
    assert foo.inputs["x"] == 1 and foo.inputs["y"] == 2
    # execute job and save result
    res: Result = foo.run()
    assert res.outputs.out == 2
    save(outdir, result=res)
    del res
    # load saved result
    res_pkl = outdir / "_result.pklz"
    res: Result = cp.loads(res_pkl.read_bytes())
    assert res.outputs.out == 2


def test_load_and_run(tmpdir):
    """testing load_and_run for pickled job"""
    job_pkl = Path(tmpdir.join("task_main.pkl"))
    # Note that tasks now don't have state arrays and indices, just a single resolved
    # set of parameters that are ready to run
    job = Job(
        name="mult", task=Multiply(x=2, y=10), submitter=Submitter(store="pickle")
    )
    with job_pkl.open("wb") as fp:
        cp.dump(job, fp)
    resultfile = load_and_run(job_pkl=job_pkl)
    # checking the result files
    result = cp.loads(resultfile.read_bytes())
    assert result.outputs.out == 20


def test_load_and_run_exception_run(tmpdir):
    """testing raising exception and saving info in crashfile when when load_and_run"""
    job_pkl = Path(tmpdir.join("task_main.pkl"))
    cache_root = Path(tmpdir.join("cache"))
    cache_root.mkdir()

    job = Job(
        task=RaiseXeq1(x=1),
        name="raise",
        submitter=Submitter(worker="cf", store="pickle", cache_root=cache_root),
    )

    with job_pkl.open("wb") as fp:
        cp.dump(job, fp)

    with pytest.raises(Exception) as excinfo:
        load_and_run(job_pkl=job_pkl)
    exc_msg = excinfo.value.args[0]
    assert "i'm raising an exception!" in exc_msg
    # checking if the crashfile has been created
    assert "crash" in excinfo.value.__notes__[0]
    errorfile = Path(excinfo.value.__notes__[0].split("here: ")[1])
    assert errorfile.exists()

    resultfile = errorfile.parent / "_result.pklz"
    assert resultfile.exists()
    # checking the content
    result_exception = cp.loads(resultfile.read_bytes())
    assert result_exception.errored is True

    job = Job(
        task=RaiseXeq1(x=2), name="wont_raise", submitter=Submitter(store="pickle")
    )

    with job_pkl.open("wb") as fp:
        cp.dump(job, fp)

    # the second job should be fine
    resultfile = load_and_run(job_pkl=job_pkl)
    result_1 = cp.loads(resultfile.read_bytes())
    assert result_1.outputs.out == 2


def test_load_and_run_wf(tmpdir, worker):
    """testing load_and_run for pickled job"""
    wf_pkl = Path(tmpdir.join("wf_main.pkl"))

    @workflow.define
    def Workflow(x, y=10):
        multiply = workflow.add(Multiply(x=x, y=y))
        return multiply.out

    job = Job(
        name="mult",
        task=Workflow(x=2),
        submitter=Submitter(store="pickle", cache_root=tmpdir, worker=worker),
    )

    with wf_pkl.open("wb") as fp:
        cp.dump(job, fp)

    resultfile = load_and_run(job_pkl=wf_pkl)
    # checking the result files
    result = cp.loads(resultfile.read_bytes())
    assert result.outputs.out == 20
