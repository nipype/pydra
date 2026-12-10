from dateutil import parser
import secrets
import re
import subprocess as sp
import time
import attrs
import typing as ty
import os
from unittest.mock import patch
import pytest
from pydra.compose import workflow, shell
from fileformats.generic import Directory
from pydra.engine.job import Job
from pydra.engine.submitter import Submitter
from pydra.workers import debug
from pydra.environments import singularity
from pydra.compose import python
from pathlib import Path
from datetime import datetime
from pydra.engine.result import Result
from pydra.utils.resources import ComputeResources
from pydra.engine.tests.utils import (
    need_sge,
    need_slurm,
    need_singularity,
    BasicWorkflow,
    BasicWorkflowWithThreadCount,
    BasicWorkflowWithThreadCountConcurrent,
)
import logging

logger = logging.getLogger("pydra.worker")


@python.define
def AddOne(x):
    return x + 1


@python.define
def RendezvousAddOne(x, me: str, peer: str, sync_dir: str):
    """Add one once the peer task is also running, so the two tasks provably overlap"""
    import time
    from pathlib import Path

    import os

    sync = Path(sync_dir)
    (sync / me).write_text(str(os.getpid()))
    deadline = time.monotonic() + 60  # bound only
    while not (sync / peer).exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"{peer} never started: tasks did not run concurrently")
        time.sleep(0.01)
    return x + 1


@python.define
def OrderedAddOne(x: int, sync_dir: str) -> int:
    """Element 0 only returns after element 1 has returned, and element 1 only returns
    once element 0 is running: the two overlap and complete out of order"""
    import os
    import time
    from pathlib import Path

    sync = Path(sync_dir)
    (sync / f"started_{x}").write_text(str(os.getpid()))

    def wait_for(name):
        deadline = time.monotonic() + 60  # bound only
        while not (sync / name).exists():
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"{name} never appeared: tasks did not run concurrently"
                )
            time.sleep(0.01)

    wait_for("started_1" if x == 0 else "started_0")
    if x == 0:
        wait_for("done_1")
    else:
        (sync / "done_1").touch()
    return x + 1


def _pids(sync_dir, names):
    return {int(Path(sync_dir, n).read_text()) for n in names}


@python.define
def SleepAddOne(x):
    time.sleep(1)
    return x + 1


def test_callable_wf(any_worker, tmpdir):
    wf = BasicWorkflow(x=5)
    outputs = wf(cache_root=tmpdir)
    assert outputs.out == 9
    del wf, outputs

    # providing any_worker
    wf = BasicWorkflow(x=5)
    outputs = wf(worker="cf")
    assert outputs.out == 9
    del wf, outputs

    # providing plugin_kwargs
    wf = BasicWorkflow(x=5)
    outputs = wf(worker="cf", n_procs=2)
    assert outputs.out == 9
    del wf, outputs

    # providing wrong plugin_kwargs
    wf = BasicWorkflow(x=5)
    with pytest.raises(TypeError, match="an unexpected keyword argument"):
        wf(worker="cf", sbatch_args="-N2")

    # providing submitter
    wf = BasicWorkflow(x=5)

    with Submitter(worker=any_worker, cache_root=tmpdir) as sub:
        res = sub(wf)
    assert res.outputs.out == 9


def test_concurrent_wf(any_worker, tmpdir):
    # concurrent workflow
    # A --> C
    # B --> D
    # On cf, A and B must overlap in separate processes (each waits for the other to start)
    concurrent = any_worker == "cf"
    sync_dir = tmpdir / "sync"
    sync_dir.mkdir()

    @workflow.define(outputs=["out1", "out2"])
    def Workflow(x, y, sync_dir):
        if concurrent:
            taska = workflow.add(
                RendezvousAddOne(x=x, me="a", peer="b", sync_dir=sync_dir), name="taska"
            )
            taskb = workflow.add(
                RendezvousAddOne(x=y, me="b", peer="a", sync_dir=sync_dir), name="taskb"
            )
        else:
            taska = workflow.add(AddOne(x=x), name="taska")
            taskb = workflow.add(AddOne(x=y), name="taskb")
        taskc = workflow.add(AddOne(x=taska.out), name="taskc")
        taskd = workflow.add(AddOne(x=taskb.out), name="taskd")
        return taskc.out, taskd.out

    wf = Workflow(x=5, y=10, sync_dir=str(sync_dir))

    kwargs = {"n_procs": 2} if concurrent else {}
    with Submitter(worker=any_worker, cache_root=tmpdir / "cache", **kwargs) as sub:
        results = sub(wf)
    if concurrent:
        assert len(_pids(sync_dir, "ab")) == 2
        assert os.getpid() not in _pids(sync_dir, "ab")

    assert not results.errored, " ".join(results.errors["error message"])
    outputs = results.outputs
    assert outputs.out1 == 7
    assert outputs.out2 == 12


@pytest.mark.real_worker
def test_concurrent_wf_nprocs(tmpdir):
    # concurrent workflow
    # setting n_procs in Submitter that is passed to the worker;
    # A and B must overlap (each waits for the other to start)
    # A --> C
    # B --> D
    @workflow.define(outputs=["out1", "out2"])
    def Workflow(x, y, sync_dir):
        taska = workflow.add(
            RendezvousAddOne(x=x, me="a", peer="b", sync_dir=sync_dir), name="taska"
        )
        taskb = workflow.add(
            RendezvousAddOne(x=y, me="b", peer="a", sync_dir=sync_dir), name="taskb"
        )
        taskc = workflow.add(AddOne(x=taska.out), name="taskc")
        taskd = workflow.add(AddOne(x=taskb.out), name="taskd")
        return taskc.out, taskd.out

    sync_dir = tmpdir / "sync"
    sync_dir.mkdir()
    wf = Workflow(x=5, y=10, sync_dir=str(sync_dir))
    with Submitter(worker="cf", n_procs=2, cache_root=tmpdir / "cache") as sub:
        res = sub(wf)

    assert not res.errored, " ".join(res.errors["error message"])
    outputs = res.outputs
    assert outputs.out1 == 7
    assert outputs.out2 == 12
    assert len(_pids(sync_dir, "ab")) == 2
    assert os.getpid() not in _pids(sync_dir, "ab")


@pytest.mark.real_worker
def test_split_overlap_out_of_order(tmpdir):
    """Two split elements run in two processes at once, and the later one finishes first;
    outputs must still come back in input order"""
    sync_dir = tmpdir / "sync"
    sync_dir.mkdir()
    wf = OrderedAddOne(sync_dir=str(sync_dir)).split(x=[0, 1])
    with Submitter(worker="cf", n_procs=2, cache_root=tmpdir / "cache") as sub:
        res = sub(wf)

    assert not res.errored, " ".join(res.errors["error message"])
    assert res.outputs.out == [1, 2]
    pids = _pids(sync_dir, ["started_0", "started_1"])
    assert len(pids) == 2
    assert os.getpid() not in pids


def test_wf_in_wf(any_worker, tmpdir):
    """WF(A --> SUBWF(A --> B) --> B)"""

    # workflow task
    @workflow.define
    def SubWf(x):
        sub_a = workflow.add(AddOne(x=x), name="sub_a")
        sub_b = workflow.add(AddOne(x=sub_a.out), name="sub_b")
        return sub_b.out

    @workflow.define
    def WfInWf(x):
        a = workflow.add(AddOne(x=x), name="a")
        subwf = workflow.add(SubWf(x=a.out), name="subwf")
        b = workflow.add(AddOne(x=subwf.out), name="b")
        return b.out

    wf = WfInWf(x=3)

    with Submitter(worker=any_worker, cache_root=tmpdir) as sub:
        results = sub(wf)

    assert not results.errored, " ".join(results.errors["error message"])
    outputs = results.outputs
    assert outputs.out == 7


def test_wf2(any_worker, tmpdir):
    """workflow as a node
    workflow-node with one task and no splitter
    """

    @workflow.define
    def Wfnd(x):
        add2 = workflow.add(AddOne(x=x))
        return add2.out

    @workflow.define
    def Workflow(x):
        wfnd = workflow.add(Wfnd(x=x))
        return wfnd.out

    wf = Workflow(x=2)

    with Submitter(worker=any_worker, cache_root=tmpdir) as sub:
        res = sub(wf)

    assert res.outputs.out == 3


def test_wf_with_state(any_worker, tmpdir):
    @workflow.define
    def Workflow(x):
        taska = workflow.add(AddOne(x=x), name="taska")
        taskb = workflow.add(AddOne(x=taska.out), name="taskb")
        return taskb.out

    wf = Workflow().split(x=[1, 2, 3])

    with Submitter(cache_root=tmpdir, worker=any_worker) as sub:
        res = sub(wf)

    assert res.outputs.out[0] == 3
    assert res.outputs.out[1] == 4
    assert res.outputs.out[2] == 5


def test_debug_wf():
    # Use serial any_worker to execute workflow instead of CF
    wf = BasicWorkflow(x=5)
    outputs = wf(worker="debug")
    assert outputs.out == 9


@need_slurm
def test_slurm_wf(tmpdir):
    wf = BasicWorkflow(x=1)
    # submit workflow and every task as slurm job
    with Submitter(worker="slurm", cache_root=tmpdir) as sub:
        res = sub(wf)

    outputs = res.outputs
    assert outputs.out == 5
    script_dir = tmpdir / "slurm_scripts"
    assert script_dir.exists()
    # ensure each task was executed with slurm
    assert len([sd for sd in script_dir.listdir() if sd.isdir()]) == 2


@pytest.mark.skip(
    reason=(
        "There currently isn't a way to specify a worker to run a whole workflow within "
        "a single SLURM job"
    )
)
@need_slurm
def test_slurm_wf_cf(tmpdir):
    # submit entire workflow as single job executing with cf worker
    wf = BasicWorkflow(x=1)
    with Submitter(worker="slurm", cache_root=tmpdir) as sub:
        res = sub(wf)
    outputs = res.outputs
    assert outputs.out == 5
    script_dir = tmpdir / "slurm_scripts"
    assert script_dir.exists()
    # ensure only workflow was executed with slurm
    sdirs = [sd for sd in script_dir.listdir() if sd.isdir()]
    assert len(sdirs) == 1
    # slurm scripts should be in the dirs that are using uid in the name
    assert sdirs[0].basename == wf.uid


@need_slurm
def test_slurm_wf_state(tmpdir):
    wf = BasicWorkflow().split(x=[5, 6])
    with Submitter(worker="slurm", cache_root=tmpdir) as sub:
        res = sub(wf)

    assert res.outputs.out == [9, 10]
    script_dir = tmpdir / "slurm_scripts"
    assert script_dir.exists()
    sdirs = [sd for sd in script_dir.listdir() if sd.isdir()]
    assert len(sdirs) == 2 * len(wf.x)


@need_slurm
def test_slurm_max_jobs(tmp_path):
    @workflow.define(outputs=["out1", "out2"])
    def Workflow(x, y):
        taska = workflow.add(SleepAddOne(x=x), name="taska")
        taskb = workflow.add(SleepAddOne(x=y), name="taskb")
        taskc = workflow.add(SleepAddOne(x=taska.out), name="taskc")
        taskd = workflow.add(SleepAddOne(x=taskb.out), name="taskd")
        return taskc.out, taskd.out

    wf = Workflow(x=5, y=10)

    with Submitter(worker="slurm", cache_root=tmp_path, max_concurrent=1) as sub:
        res = sub(wf)

    assert not res.errored, " ".join(res.errors["error message"])

    jobids = []
    time.sleep(0.5)  # allow time for sacct to collect itself
    for fl in (tmp_path / "slurm_scripts").glob("**/slurm-*.out"):
        jid = re.search(r"(?<=slurm-)\d+", str(fl))
        assert jid.group()
        jobids.append(jid.group())
        time.sleep(0.2)
        del jid
        with open(fl, "r") as f:
            print(f.read())

    assert jobids

    # query sacct for job eligibility timings
    queued = []
    for jid in sorted(jobids):
        out = sp.run(["sacct", "-Xnj", jid, "-o", "Eligible"], capture_output=True)
        et = out.stdout.decode().strip()
        queued.append(parser.parse(et))
        del out, et

    # compare timing between queued jobs
    prev = None
    for et in sorted(queued, reverse=True):
        if prev is None:
            prev = et
            continue
        assert (prev - et).seconds >= 2


@need_slurm
def test_slurm_args_1(tmpdir):
    """testing sbatch_args provided to the submitter"""
    task = SleepAddOne(x=1)
    # submit workflow and every task as slurm job
    with Submitter(worker="slurm", cache_root=tmpdir, sbatch_args="-N1") as sub:
        res = sub(task)

    assert res.outputs.out == 2
    script_dir = tmpdir / "slurm_scripts"
    assert script_dir.exists()


@need_slurm
def test_slurm_args_2(tmpdir):
    """testing sbatch_args provided to the submitter
    exception should be raised for invalid options
    """
    task = SleepAddOne(x=1)
    # submit workflow and every task as slurm job
    with pytest.raises(RuntimeError, match="Error returned from sbatch:"):
        with Submitter(
            worker="slurm", cache_root=tmpdir, sbatch_args="-N1 --invalid"
        ) as sub:
            sub(task)


@need_singularity
@need_slurm
@pytest.mark.skip(reason="TODO, xfail incorrect")
@pytest.mark.xfail(
    reason="slurm can complain if the number of submitted jobs exceeds the limit"
)
@pytest.mark.parametrize("n", [10, 50, 100])
def test_singularity_st_2(tmp_path, n):
    """splitter over args (checking bigger splitters if slurm available)"""
    args_n = list(range(n))
    image = "docker://alpine"
    Singu = shell.define("echo")
    singu = Singu().split("args", args=args_n)
    with Submitter(
        worker="slurm",
        environment=singularity.Environment(image=image),
        cache_root=tmp_path,
    ) as sub:
        res = sub(singu)

    assert "1" in res.outputs.stdout[1]
    assert str(n - 1) in res.outputs.stdout[-1]
    assert res.outputs.return_code[0] == res.outputs.return_code[1] == 0


@python.define
def Sleep(x, job_name_part):
    time.sleep(x)
    import subprocess as sp

    # getting the job_id of the first job that sleeps
    job_id = 999
    while job_id != "":
        time.sleep(3)
        id_p1 = sp.Popen(["squeue"], stdout=sp.PIPE)
        id_p2 = sp.Popen(["grep", job_name_part], stdin=id_p1.stdout, stdout=sp.PIPE)
        id_p3 = sp.Popen(["awk", "{print $1}"], stdin=id_p2.stdout, stdout=sp.PIPE)
        job_id = id_p3.communicate()[0].decode("utf-8").strip()

    return x


@python.define
def Cancel(job_name_part):
    import subprocess as sp

    # getting the job_id of the first job that sleeps
    job_id = ""
    while job_id == "":
        time.sleep(1)
        id_p1 = sp.Popen(["squeue"], stdout=sp.PIPE)
        id_p2 = sp.Popen(["grep", job_name_part], stdin=id_p1.stdout, stdout=sp.PIPE)
        id_p3 = sp.Popen(["awk", "{print $1}"], stdin=id_p2.stdout, stdout=sp.PIPE)
        job_id = id_p3.communicate()[0].decode("utf-8").strip()

    # # canceling the job
    proc = sp.run(["scancel", job_id, "--verbose"], stdout=sp.PIPE, stderr=sp.PIPE)
    # cancelling the job returns message in the sterr
    return proc.stderr.decode("utf-8").strip()


@pytest.mark.skip(reason="this test is hanging, need to work out why")
@need_slurm
def test_slurm_cancel_rerun_1(tmpdir):
    """testing that tasks run with slurm is re-queue
    Running wf with 2 tasks, one sleeps and the other trying to get
    job_id of the first task and cancel it.
    The first job should be re-queue and finish without problem.
    (possibly has to be improved, in theory cancel job might finish before cancel)
    """

    @workflow.define(outputs=["out", "canc_out"])
    def Workflow(x, job_name_cancel, job_name_resqueue):
        sleep1 = workflow.add(Sleep(x=x, job_name_part=job_name_cancel), name="sleep1")
        cancel1 = workflow.add(Cancel(job_name_part=job_name_resqueue), name="cancel1")
        return sleep1.out, cancel1.out

    wf = Workflow(x=10, job_name_resqueue="sleep1", job_name_cancel="cancel1")

    with Submitter(worker="slurm", cache_root=tmpdir) as sub:
        res = sub(wf)

    outputs = res.outputs
    assert outputs.out == 10
    # checking if indeed the sleep-task job was cancelled by cancel-task
    assert "Terminating" in outputs.canc_out
    assert "Invalid" not in outputs.canc_out
    script_dir = tmpdir / "slurm_scripts"
    assert script_dir.exists()


@need_slurm
def test_slurm_cancel_rerun_2(tmpdir):
    """testing that tasks run with slurm that has --no-requeue
    Running wf with 2 tasks, one sleeps and the other gets
    job_id of the first task and cancel it.
    The first job is not able t be rescheduled and the error is returned.
    """

    @workflow.define(outputs=["out", "canc_out"])
    def Workflow(x, job_name):
        sleep2 = workflow.add(Sleep(x=x, job_name_part=job_name), name="sleep2")
        cancel2 = workflow.add(Cancel(job_name_part=job_name), name="cancel2")
        return sleep2.out, cancel2.out

    wf = Workflow(x=10, job_name="sleep2")

    with pytest.raises(Exception):
        with Submitter(
            worker="slurm", cache_root=tmpdir, sbatch_args="--no-requeue"
        ) as sub:
            sub(wf, raise_errors=True)


@need_sge
def test_sge_wf(tmpdir):
    """testing that a basic workflow can be run with the SGEWorker"""
    wf = BasicWorkflow(x=1)
    # submit workflow and every task as sge job
    with Submitter(worker="sge", cache_root=tmpdir) as sub:
        res = sub(wf)

    outputs = res.outputs
    assert outputs.out == 9
    script_dir = tmpdir / "sge_scripts"
    assert script_dir.exists()
    # ensure each task was executed with sge
    assert len([sd for sd in script_dir.listdir() if sd.isdir()]) == 2


@need_sge
def test_sge_wf_cf(tmp_path):
    """testing the SGEWorker can submit SGE tasks while the workflow
    uses the concurrent futures any_worker"""
    # submit entire workflow as single job executing with cf worker
    wf = BasicWorkflow(x=1)
    with Submitter(worker="sge", cache_root=tmp_path) as sub:
        res = sub(wf)
    outputs = res.outputs
    assert outputs.out == 9
    script_dir = tmp_path / "sge_scripts"
    assert script_dir.exists()
    # ensure only workflow was executed with slurm
    sdirs = [sd for sd in script_dir.listdir() if sd.isdir()]
    assert len(sdirs) == 1
    # sge scripts should be in the dirs that are using uid in the name
    assert Path(sdirs[0]).name == wf.uid


@need_sge
def test_sge_wf_state(tmpdir):
    """testing the SGEWorker can be used with a workflow with state"""
    wf = BasicWorkflow().split(x=[5, 6])
    with Submitter(worker="sge", cache_root=tmpdir) as sub:
        res = sub(wf)
    assert res.output.out[0] == 9
    assert res.output.out[1] == 10
    script_dir = tmpdir / "sge_scripts"
    assert script_dir.exists()
    sdirs = [sd for sd in script_dir.listdir() if sd.isdir()]
    assert len(sdirs) == 2 * len(wf.x)


def qacct_output_to_dict(qacct_output):
    stdout_dict = {}
    for line in qacct_output.splitlines():
        key_value = line.split(None, 1)
        if key_value[0] not in stdout_dict:
            stdout_dict[key_value[0]] = []
        if len(key_value) > 1:
            stdout_dict[key_value[0]].append(key_value[1])
        else:
            stdout_dict[key_value[0]].append(None)

    print(stdout_dict)
    return stdout_dict


@need_sge
def test_sge_set_threadcount(tmpdir):
    """testing the number of threads for an SGEWorker task can be set
    using the input_spec variable sgeThreads"""
    wf = BasicWorkflowWithThreadCount(x=5)

    jobids = []
    with Submitter(worker="sge", cache_root=tmpdir) as sub:
        sub(wf)
        jobids = list(sub.worker.jobid_by_task_uid.values())
        jobids.sort()

    print(f"jobids: {jobids}")

    out_job0 = (
        sp.run(["qacct", "-j", jobids[0]], capture_output=True).stdout.decode().strip()
    )
    out_job1 = (
        sp.run(["qacct", "-j", jobids[1]], capture_output=True).stdout.decode().strip()
    )

    out_job0_dict = qacct_output_to_dict(out_job0)
    out_job1_dict = qacct_output_to_dict(out_job1)

    assert int(out_job0_dict["slots"][0]) == 4
    assert int(out_job1_dict["slots"][0]) == 1


@need_sge
def test_sge_limit_maxthreads(tmpdir):
    """testing the ability to limit the number of threads used by the SGE
    at one time with the max_threads argument to SGEWorker"""
    wf = BasicWorkflowWithThreadCountConcurrent().split(x=[5, 6])

    jobids = []
    with Submitter(worker="sge", max_threads=8, cache_root=tmpdir) as sub:
        sub(wf)
        jobids = list(sub.worker.jobid_by_task_uid.values())
        jobids.sort()

    out_job0 = (
        sp.run(["qacct", "-j", jobids[0]], capture_output=True).stdout.decode().strip()
    )
    out_job1 = (
        sp.run(["qacct", "-j", jobids[1]], capture_output=True).stdout.decode().strip()
    )
    out_job2 = (
        sp.run(["qacct", "-j", jobids[2]], capture_output=True).stdout.decode().strip()
    )
    out_job3 = (
        sp.run(["qacct", "-j", jobids[3]], capture_output=True).stdout.decode().strip()
    )

    qacct_output_to_dict(out_job0)
    out_job1_dict = qacct_output_to_dict(out_job1)
    out_job2_dict = qacct_output_to_dict(out_job2)
    qacct_output_to_dict(out_job3)

    job_1_endtime = datetime.strptime(
        out_job1_dict["end_time"][0], "%a %b %d %H:%M:%S %Y"
    )
    # Running both task_1_1 and task_1_2 at once would exceed max_threads,
    # so task_1_2 waits for task_1_1 to complete
    job_2_starttime = datetime.strptime(
        out_job2_dict["start_time"][0], "%a %b %d %H:%M:%S %Y"
    )
    assert job_1_endtime < job_2_starttime


@need_sge
def test_sge_no_limit_maxthreads(tmpdir):
    """testing unlimited threads can be used at once by SGE
    when max_threads is not set"""
    wf = BasicWorkflowWithThreadCountConcurrent().split(x=[5, 6])

    jobids = []
    with Submitter(worker="sge", max_threads=None, cache_root=tmpdir) as sub:
        sub(wf)
        jobids = list(sub.worker.jobid_by_task_uid.values())
        jobids.sort()

    out_job0 = (
        sp.run(["qacct", "-j", jobids[0]], capture_output=True).stdout.decode().strip()
    )
    out_job1 = (
        sp.run(["qacct", "-j", jobids[1]], capture_output=True).stdout.decode().strip()
    )
    out_job2 = (
        sp.run(["qacct", "-j", jobids[2]], capture_output=True).stdout.decode().strip()
    )

    qacct_output_to_dict(out_job0)
    out_job1_dict = qacct_output_to_dict(out_job1)
    out_job2_dict = qacct_output_to_dict(out_job2)

    job_1_endtime = datetime.strptime(
        out_job1_dict["end_time"][0], "%a %b %d %H:%M:%S %Y"
    )
    # Running both task_1_1 and task_1_2 at once would not exceed max_threads,
    # so task_1_2 does not wait for task_1_1 to complete
    job_2_starttime = datetime.strptime(
        out_job2_dict["start_time"][0], "%a %b %d %H:%M:%S %Y"
    )
    assert job_1_endtime > job_2_starttime


def test_hash_changes_in_task_inputs_file(tmp_path):
    @python.define
    def cache_dir_as_input(out_dir: Directory) -> Directory:
        (out_dir.fspath / "new-file.txt").touch()
        return out_dir

    task = cache_dir_as_input(out_dir=tmp_path)
    with pytest.raises(RuntimeError, match="Input field hashes have changed"):
        task(cache_root=tmp_path)


def test_hash_changes_in_task_inputs_unstable(tmp_path):
    @attrs.define
    class Unstable:
        value: int  # type: ignore

        def __bytes_repr__(self, cache) -> ty.Iterator[bytes]:
            """Random 128-bit bytestring"""
            yield secrets.token_bytes(16)

    @python.define
    def unstable_input(unstable: Unstable) -> int:
        return unstable.value

    task = unstable_input(unstable=Unstable(1))
    with pytest.raises(RuntimeError, match="Input field hashes have changed"):
        task(cache_root=tmp_path)


@python.define
def OutputDirAsOutput(out_dir: Path) -> Directory:
    (out_dir / "new-file.txt").touch()
    return out_dir


@workflow.define(outputs=["out_dir"])
def ChangesItsDirectory(in_dir: Directory):
    task = workflow.add(OutputDirAsOutput(out_dir=in_dir), name="task")
    return task.out


def test_hash_changes_in_workflow_inputs(tmp_path, monkeypatch):
    """A workflow whose Directory input a node changes through a Path field fails, and a
    resubmission on the original content runs the workflow again instead of serving it
    """
    in_dir = tmp_path / "in_dir"
    in_dir.mkdir()
    # content no other test's directory has: a constructed workflow is reused by content
    (in_dir / "seed.txt").write_text("sync")
    cache_root = tmp_path / "cache_root"
    cache_root.mkdir()

    wf = ChangesItsDirectory(in_dir=in_dir)
    with pytest.raises(RuntimeError, match="Input field hashes have changed.*"):
        wf(cache_root=cache_root)
    (in_dir / "new-file.txt").unlink()
    started = []
    start = Job._start_workflow
    monkeypatch.setattr(
        Job,
        "_start_workflow",
        lambda self, lease: started.append(self) or start(self, lease),
    )
    wf(cache_root=cache_root)
    assert len(started) == 1


def test_hash_changes_in_workflow_inputs_run_async(tmp_path, monkeypatch):
    """`run_async` commits a workflow whose Directory input a node changed as errored, so a
    resubmission on the original content runs it again instead of serving it"""
    from pydra.compose.workflow import Task as WorkflowTask

    in_dir = tmp_path / "in_dir"
    in_dir.mkdir()
    (in_dir / "seed.txt").write_text("async")
    wf = ChangesItsDirectory(in_dir=in_dir)
    with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
        with pytest.raises(RuntimeError, match="Input field hashes have changed"):
            sub.loop.run_until_complete(
                Job(task=wf, submitter=sub, name="wf").run_async()
            )
        (in_dir / "new-file.txt").unlink()
        ran = []
        run = WorkflowTask._run_async

        async def counting(self, job, rerun):
            ran.append(job)
            await run(self, job, rerun)

        monkeypatch.setattr(WorkflowTask, "_run_async", counting)
        sub.loop.run_until_complete(Job(task=wf, submitter=sub, name="wf").run_async())
    assert len(ran) == 1


@python.define
def to_tuple(x, y):
    return (x, y)


class BYOAddVarWorker(debug.Worker):
    """A dummy worker that adds 1 to the output of the task"""

    _plugin_name = "byo_add_env_var"

    def __init__(self, add_var, **kwargs):
        super().__init__(**kwargs)
        self.add_var = add_var

    def run(
        self,
        task: "Job",
        rerun: bool = False,
    ) -> "Result":
        with patch.dict(os.environ, {"BYO_ADD_VAR": str(self.add_var)}):
            return super().run(task, rerun)


@python.define
def AddEnvVarTask(x: int) -> int:
    return x + int(os.environ.get("BYO_ADD_VAR", 0))


def test_byo_worker(tmp_path):

    task1 = AddEnvVarTask(x=1)

    with Submitter(worker=BYOAddVarWorker, add_var=10, cache_root=tmp_path) as sub:
        assert sub.worker.plugin_name() == "byo_add_env_var"
        result = sub(task1)

    assert result.outputs.out == 11

    task2 = AddEnvVarTask(x=2)

    new_cache_root = tmp_path / "new"

    with Submitter(worker="debug", cache_root=new_cache_root) as sub:
        result = sub(task2)

    assert result.outputs.out == 2


def test_bad_builtin_worker():

    with pytest.raises(ValueError, match="No worker matches 'bad-worker'"):
        Submitter(worker="bad-worker")


def test_bad_byo_worker1():

    import pydra.workers.base as base

    class BadWorker(base.Worker):

        def run(self, task: Job, rerun: bool = False) -> Result:
            pass

    with pytest.raises(ValueError, match="Cannot infer plugin name of Worker "):
        Submitter(worker=BadWorker)


def test_bad_byo_worker2():

    class BadWorker:
        pass

    with pytest.raises(
        TypeError,
        match="Worker must be a Worker object, name of a worker or a Worker class",
    ):
        Submitter(worker=BadWorker)


def _squeue_job_ids(name):
    out = sp.run(
        ["squeue", "-h", "--me", "-n", name, "-o", "%i %t"],
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.split()
    return list(zip(out[0::2], out[1::2]))


@need_slurm
@pytest.mark.timeout(300)
def test_slurm_cancelled_not_requeued(tmp_path):
    """A cancelled job fails the submission and is not requeued.

    The job is cancelled as soon as it is queued, so the test does not depend on
    how long it waits to start.

    Only the job id this test submitted is ever cancelled.
    """
    import threading

    @python.define
    def Sleeper(x: int) -> int:
        time.sleep(120)
        return x

    name = f"a1-{secrets.token_hex(4)}"
    seen: list[str] = []

    def cancel_when_running():
        deadline = time.time() + 120
        while time.time() < deadline:
            jobs = _squeue_job_ids(name)
            if jobs:
                seen.append(jobs[0][0])
                sp.run(["scancel", jobs[0][0]], timeout=30)
                return
            time.sleep(1)

    thread = threading.Thread(target=cancel_when_running, daemon=True)
    thread.start()
    try:
        with pytest.raises(RuntimeError, match="cancelled"):
            with Submitter(
                worker="slurm",
                cache_root=tmp_path,
                sbatch_args=f"-J {name} --time=00:03:00",
            ) as sub:
                sub(Sleeper(x=1))
    finally:
        thread.join(timeout=150)
        try:
            queued = {j for j, _ in _squeue_job_ids(name)}
        except Exception:
            queued = set()
        for jobid in queued | set(seen):
            try:
                sp.run(["scancel", jobid], timeout=30)
            except Exception:
                pass
    assert len(seen) >= 1, "the job was never seen in the queue"
    jobid = seen[0]
    records = sp.run(
        ["sacct", "-j", jobid, "-D", "-X", "-n", "-P", "-o", "State"],
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout.splitlines()
    assert len(records) == 1, f"job {jobid} was requeued: {records}"
    assert records[0].startswith("CANCELLED")


@need_slurm
@pytest.mark.timeout(600)
def test_slurm_allocation_matches_node_resources(tmp_path):
    """The node's resources, not the definition's, are what Slurm allocates.

    The allocation is read back with ``sacct`` for the one job id this test
    submitted, and only that id is ever cancelled.
    """

    @python.define(resources=ComputeResources(cpus=1, mem="64M", time=60))
    def AddOne(x: int) -> int:
        return x + 1

    @workflow.define(outputs=["out"])
    def Wf(x: int):
        return workflow.add(
            AddOne(x=x),
            resources=ComputeResources(cpus=4, mem="128M", time=120),
        ).out

    name = f"f1-{secrets.token_hex(4)}"
    jobids: list[str] = []
    try:
        with Submitter(
            worker="slurm",
            cache_root=tmp_path,
            sbatch_args=f"-J {name} --time=00:03:00",
        ) as sub:
            res = sub(Wf(x=1))
        assert res.outputs.out == 2
        jobids = [
            re.search(r"(?<=slurm-)\d+", f.name).group()
            for f in (tmp_path / "slurm_scripts").glob("**/slurm-*.out")
        ]
        assert len(jobids) == 1, jobids
        time.sleep(2)  # allow sacct to collect itself
        (record,) = sp.run(
            [
                "sacct",
                "-j",
                jobids[0],
                "-X",
                "-n",
                "-P",
                "-o",
                "AllocCPUS,ReqMem,Timelimit",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout.splitlines()
        alloc_cpus, req_mem, time_limit = record.split("|")
        # the definition asked for 1 cpu; hyperthreading can at most double that
        assert int(alloc_cpus) >= 4
        assert req_mem.startswith("128M")
        assert time_limit == "00:02:00"
    finally:
        try:
            queued = {j for j, _ in _squeue_job_ids(name)}
        except Exception:
            queued = set()
        for jobid in queued | set(jobids):
            try:
                sp.run(["scancel", jobid], timeout=30)
            except Exception:
                pass
