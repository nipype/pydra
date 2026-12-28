"""The links to results a PickleStore's cache root holds: ``runs/<task>-<time>`` and
``<workflow slot>/_nodes/<node>``."""

import errno
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

from pydra.compose import python, shell, workflow
from pydra.engine.job import Job
from pydra.engine.links import make_link
from pydra.engine.runner import NodeExecution
from pydra.engine.store import NODES_DIR, RUNS_DIR, PickleStore
from pydra.engine.submitter import Submitter, WorkflowError
from pydra.workers.debug import DebugWorker


def _can_link() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.symlink(tmp, os.path.join(tmp, "link"), target_is_directory=True)
        except OSError:
            return False
    return True


pytestmark = pytest.mark.skipif(
    not _can_link(), reason="this user or filesystem makes no symlinks"
)


@python.define
def Add(x: int, y: int = 1) -> int:
    return x + y


@python.define
def Items(n: int) -> list[int]:
    return list(range(n))


@workflow.define
def Chain(x: int) -> int:
    first = workflow.add(Add(x=x), name="first")
    second = workflow.add(Add(x=first.out), name="second")
    return second.out


def submitter(root: Path, **kwargs) -> Submitter:
    root.mkdir(exist_ok=True)
    return Submitter(cache_root=root, worker="debug", store="pickle", **kwargs)


def test_links_are_not_slots(tmp_path: Path):
    with submitter(tmp_path) as sub:
        result = sub(Chain(x=1))
    assert (tmp_path / RUNS_DIR).is_dir()
    slots = list(PickleStore(tmp_path).slots())
    assert result.cache_dir in slots
    assert len(slots) == 3
    assert not [s for s in slots if RUNS_DIR in s.relative_to(tmp_path).parts]


def test_a_job_yet_to_run_is_not_served_through_its_link(tmp_path: Path):
    """The link is by name; what may be reused is decided by checksum"""
    link = tmp_path / "workflow" / NODES_DIR / "add"
    with submitter(tmp_path / "cache") as sub:
        other = Job(name="add", task=Add(x=1), submitter=sub, cache_dir_ref=link)
        other.create_cache_dir_ref()
        assert other.run().outputs.out == 2
        job = Job(name="add", task=Add(x=10), submitter=sub, cache_dir_ref=link)
        assert job.run().outputs.out == 11


def test_a_refused_result_is_not_served_through_the_link(tmp_path: Path):
    class Refusing(PickleStore):
        def lookup(self, checksum, context, task, stored=None):
            return None

    link = tmp_path / "workflow" / NODES_DIR / "add"
    with submitter(tmp_path / "cache") as sub:
        job = Job(name="add", task=Add(x=1), submitter=sub, cache_dir_ref=link)
        job.create_cache_dir_ref()
        job.run()
        sub.store = Refusing(tmp_path / "cache")
        again = Job(name="add", task=Add(x=1), submitter=sub, cache_dir_ref=link)
        assert again.result() is None


def test_links_of_a_copied_cache_stay_in_it(tmp_path: Path):
    """A result records the directory it was made in, which a copied cache is not"""
    with submitter(tmp_path / "old") as sub:
        sub(Add(x=1))
    shutil.copytree(tmp_path / "old", tmp_path / "new", symlinks=True)
    with submitter(tmp_path / "new") as sub:
        result = sub(Chain(x=1))
        sub(Add(x=1))
    links = [result.cache_dir / NODES_DIR / "first"]
    links += (tmp_path / "new" / RUNS_DIR).glob("Add-*")
    assert len(links) == 3
    for link in links:
        assert link.resolve().is_relative_to(tmp_path / "new"), link


def test_links_follow_a_result_served_from_another_cache(tmp_path: Path):
    with submitter(tmp_path / "old") as sub:
        made = sub(Add(x=1))
    with submitter(tmp_path / "new", readonly_caches=[tmp_path / "old"]) as sub:
        result = sub(Chain(x=1))
    assert (result.cache_dir / NODES_DIR / "first").resolve() == made.cache_dir


def test_a_cache_on_another_drive_costs_the_link_only(tmp_path: Path, monkeypatch):
    """`os.path.relpath` raises ValueError between two Windows drives"""

    def relpath(path, start=None):
        raise ValueError("path is on mount 'D:', start on mount 'C:'")

    monkeypatch.setattr(os.path, "relpath", relpath)
    with submitter(tmp_path) as sub:
        assert sub(Chain(x=1)).outputs.out == 3


def test_a_system_without_links_is_reported_once(tmp_path: Path, monkeypatch, caplog):
    def symlink_to(self, target, target_is_directory=False):
        raise OSError(errno.EPERM, "Operation not permitted", str(self))

    monkeypatch.setattr(Path, "symlink_to", symlink_to)
    monkeypatch.setattr("pydra.engine.links._none_reported", False)
    with caplog.at_level(logging.WARNING, logger="pydra"):
        with submitter(tmp_path) as sub:
            assert sub(Chain(x=1)).outputs.out == 3
    assert len([r for r in caplog.records if "reference" in r.getMessage()]) == 1


def test_elements_split_over_an_upstream_output_are_linked(tmp_path: Path):
    @workflow.define
    def Fan(n: int) -> list[int]:
        items = workflow.add(Items(n=n), name="items")
        add = workflow.add(Add().split(x=items.out).combine("x"), name="add")
        return add.out

    with submitter(tmp_path) as sub:
        result = sub(Fan(n=3))
    links = result.cache_dir / NODES_DIR / "add"
    assert sorted(p.name for p in links.iterdir()) == ["0", "1", "2"]
    outputs = [
        PickleStore(tmp_path).slots(p.resolve().parent.name) for p in links.iterdir()
    ]
    assert all(list(o) for o in outputs)


def test_a_workflow_that_lost_its_lease_makes_no_links(tmp_path: Path, monkeypatch):
    """The slot then belongs to the process that took the lease over"""
    start, slots = Job._start_workflow, []

    def lose(self, lease):
        result = start(self, lease)
        slots.append(self.cache_dir)
        lease.lost = "taken over"
        return result

    monkeypatch.setattr(Job, "_start_workflow", lose)
    with submitter(tmp_path) as sub:
        with pytest.raises(WorkflowError, match="taken over"):
            sub(Chain(x=1))
    assert not (slots[0] / NODES_DIR).exists()


def test_a_rerun_removes_links_and_not_what_they_name(tmp_path: Path):
    with submitter(tmp_path / "old") as sub:
        made = sub(Add(x=1))
    with submitter(tmp_path / "new", readonly_caches=[tmp_path / "old"]) as sub:
        sub(Chain(x=1))
        again = sub(Chain(x=1), rerun=True)
    assert (made.cache_dir / "_result.pklz").exists()
    link = again.cache_dir / NODES_DIR / "first"
    assert link.resolve().is_relative_to(tmp_path / "new")


def test_a_link_is_replaced_where_a_rename_onto_one_is_refused(
    tmp_path: Path, monkeypatch
):
    """Windows renames nothing onto a link to a directory"""
    replace = os.replace

    def refuse(source, target):
        if os.path.islink(target):
            raise PermissionError(errno.EACCES, "Access is denied", str(target))
        replace(source, target)

    monkeypatch.setattr(os, "replace", refuse)
    old, new, link = tmp_path / "old", tmp_path / "new", tmp_path / "link"
    old.mkdir()
    new.mkdir()
    make_link(link, old)
    make_link(link, new, update=True)
    assert link.resolve() == new.resolve()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["link", "new", "old"]


class LosesAdd(DebugWorker):
    """Leaves no result for the job named ``Add``"""

    _plugin_name = "debug"

    def run(self, job, rerun=False):
        return None if job.name == "Add" else super().run(job, rerun=rerun)


@pytest.fixture(params=["ignored case", "planted"])
def link_of_another(request, tmp_path: Path, monkeypatch):
    """The link of node ``Add`` names another job's slot: that of ``add``, as on a disk
    that ignores case, or one it was given by hand"""
    if request.param == "ignored case":
        ref = NodeExecution._cache_dir_ref

        def lower(self, *args):
            path = ref(self, *args)
            return path.with_name(path.name.lower())

        monkeypatch.setattr(NodeExecution, "_cache_dir_ref", lower)
        return
    with submitter(tmp_path) as sub:
        other = sub(Add(x=5)).cache_dir
    start = Job._start_workflow

    def plant(self, lease):
        result = start(self, lease)
        make_link(self.cache_dir / NODES_DIR / "Add", other)
        return result

    monkeypatch.setattr(Job, "_start_workflow", plant)


def test_a_lost_result_is_not_taken_from_the_link_of_another(
    tmp_path: Path, link_of_another
):
    @workflow.define(outputs=["p", "q"])
    def Two(x: int, y: int):
        p = workflow.add(Add(x=x), name="add")
        q = workflow.add(Add(x=y), name="Add")
        return p.out, q.out

    with Submitter(cache_root=tmp_path, worker=LosesAdd(), store="pickle") as sub:
        with pytest.raises(
            RuntimeError, match="nodes of the 'Two' workflow are not done"
        ):
            sub(Two(x=1, y=100))


def test_elements_without_a_checksum_are_recorded_and_the_lease_released(
    tmp_path: Path,
):
    Tool = shell.define(
        "tool <x:int>",
        version_command=[sys.executable, "-c", "print('no version here')"],
        version_pattern=r"tool (\d+)",
    )

    @workflow.define
    def Fan(n: int) -> list[int]:
        items = workflow.add(Items(n=n), name="items")
        tool = workflow.add(Tool().split(x=items.out).combine("x"), name="tool")
        return tool.return_code

    with submitter(tmp_path) as sub:
        result = sub(Fan(n=3), raise_errors=False)
    assert result.errored
    assert "no version here" in str(result.errors)
    assert (result.cache_dir / "_error.pklz").exists()
    assert not list(tmp_path.glob("**/*.lock"))
