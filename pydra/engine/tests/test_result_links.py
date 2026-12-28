"""The links to results a PickleStore's cache root holds: ``runs/<task>-<time>`` and
``<workflow slot>/_nodes/<node>``."""

import sys
from pathlib import Path

import pytest

from pydra.compose import python, workflow
from pydra.engine.store import RUNS_DIR, PickleStore
from pydra.engine.submitter import Submitter

pytestmark = pytest.mark.skipif(
    sys.platform.startswith("win"), reason="symlinks need a privilege on Windows"
)


@python.define
def Add(x: int, y: int = 1) -> int:
    return x + y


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
