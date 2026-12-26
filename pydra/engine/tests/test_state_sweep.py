"""Generated reader shapes against an independent oracle (`state_oracle`): every shape
gives the oracle's elements and values, or is refused with a `PydraStateError` whose
reason is on the allowlist. The runner is driven in memory, so no job touches the disk;
the shapes of one choice of upstreams are one test."""

import itertools
import json
import re
from pathlib import Path

import pytest

from pydra.engine.absent import Absent
from pydra.engine.runner import Failed, GraphRunner
from pydra.engine.state import PydraStateError
from pydra.engine.tests import state_oracle as oracle
from pydra.engine.tests.utils import MemoryStore, compute

# why a shape may be refused
ALLOWED_REFUSALS = {
    "a keyed operand split over an axis the node does not hold": re.compile(
        r"pairs its elements with those of '\w+', which is split over an axis the node "
        r"does not hold exactly once"
    ),
    "a partial upstream read through a splitter that cannot be expanded per element": (
        re.compile(
            r"reads partial node '\w+' through a splitter that cannot be expanded"
        )
    ),
    "two upstreams sharing a split, neither holding the other's elements": re.compile(
        r"reads '\w+' and .+?, which share the split .* without either holding"
    ),
    "an inner split over values of unequal lengths outside a partial node": re.compile(
        r"splits '[\w.]+' over upstream values of unequal lengths"
    ),
    "a key-aligned upstream in a node that cannot be expanded per element": re.compile(
        r"pairs upstream states \[.*\] with a field in a splitter that cannot be expanded"
    ),
}

MODES = {
    chosen: [mode for _, mode in group]
    for chosen, group in itertools.groupby(oracle.shapes(), key=lambda shape: shape[0])
}

# the refused shapes, exactly: the choices of upstreams by the "mode-data" they are refused in
REFUSED = {
    chosen: set(refused.split())
    for refused, choices in json.loads(
        Path(__file__).with_name("state_refusals.json").read_text()
    ).items()
    for chosen in choices.split()
}


def _flatten(value):
    if isinstance(value, str):
        return [value]
    if isinstance(value, Absent):
        return ["ABSENT"]
    return [v for item in value for v in _flatten(item)]


def _run(task, root):
    """The reader's values, sorted, or the `PydraStateError` that refused the shape"""
    failure = None
    try:
        runner = GraphRunner(task, MemoryStore(root), on_error="raise_at_end")
        while jobs := runner.ready().dispatch:
            for job in jobs:
                try:
                    outcome = compute(job)
                except Exception as error:
                    outcome = Failed(error)
                    failure = failure or error
                runner.complete(job, outcome)
    except PydraStateError as error:
        return error
    if failure is not None:
        raise failure
    if runner.failed:
        errors = [e for node in runner.exec_graph.nodes for e in node.errored.values()]
        assert errors and all(isinstance(e, PydraStateError) for e in errors), errors
        return errors[0]
    wf = runner.workflow
    out = wf.outputs.out._get_value(workflow=wf, graph=runner.exec_graph)
    return sorted(_flatten(out))


def _mismatch(chosen, mode, data, root) -> str | None:
    """Why the shape neither matches the oracle nor is refused as pinned, None if it does"""
    rs = oracle.DATA[data]
    want = oracle.expected(chosen, mode, rs)
    if want is None:  # not a valid request
        return None
    task = oracle.build(chosen, mode, "Sweep_" + "_".join(chosen) + "_" + mode)(r=rs)
    got = _run(task, root)
    pinned = f"{mode}-{data}" in REFUSED.get("-".join(chosen), ())
    if isinstance(got, PydraStateError):
        allowed = any(p.search(str(got)) for p in ALLOWED_REFUSALS.values())
        return None if allowed and pinned else f"refused: {got}"
    if want == oracle.REFUSE:
        return "a request the oracle refuses ran"
    if got != want:
        return f"got {got}, want {want}"
    return "ran, but is pinned in state_refusals.json as refused" if pinned else None


@pytest.mark.parametrize("chosen", MODES, ids="-".join)
def test_shapes_match_oracle_or_are_refused(chosen, tmp_path):
    wrong, first = {}, None
    for mode, data in itertools.product(MODES[chosen], oracle.DATA):
        try:
            why = _mismatch(chosen, mode, data, tmp_path)
        except Exception as error:
            why, first = repr(error), first or error
        if why is not None:
            wrong[f"{mode}-{data}"] = why
    if wrong:
        raise AssertionError(wrong) from first
