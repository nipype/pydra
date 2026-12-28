"""The graph runner: the state of a workflow's execution graph, and the rule by which
its jobs are released, completed and marked unrunnable. Drivers (see
:class:`~pydra.engine.submitter.Submitter`) loop over a :class:`GraphRunner`, taking the
jobs it hands out, running them and reporting each outcome."""

import asyncio
import concurrent.futures
import typing as ty
from traceback import format_exc, format_exception
import re
from collections import defaultdict
from datetime import datetime
import logging
import time
from urllib.parse import quote
from uuid import uuid4
import attrs
import cloudpickle as cp
from pydra.engine.graph import DiGraph
from pydra.engine.progress import (
    UNSET,
    TrackedDict,
    TrackedSet,
    changed,
    changes,
    tracked,
)
from pydra.engine.lazy import DROP, LazyField, LazyOutField, substitute_lazy
from pydra.engine.state import entry_key
from pathlib import Path
from pydra.engine.job import ElementPath, Job
from pydra.engine.resident import UnregisteredProvider
from pydra.engine.absent import (
    NOT_ROUTED,
    WHOLE,
    Absent,
    AbsentNotAccepted,
    absence_identity,
    contains_absent,
    resolving,
    task_definition,
)
from pydra.engine.lease import LeaseLost
from pydra.engine.store import NODES_DIR, forget_outcome, known_lost
from pydra.engine.loop import MAX_ADVANCES, LoopState, advance, loop_label
from pydra.engine.partial import (
    ALL,
    GroupRead,
    PartialExpansion,
    classify,
    key_text,
)
from pydra.engine.result import Result
from pydra.engine.state import PydraStateError, is_sequence
from pydra.utils.general import get_fields, is_workflow
from pydra.utils.typing import StateArray

logger = logging.getLogger("pydra.submitter")

if ty.TYPE_CHECKING:
    from pydra.compose.base import Task, Outputs
    from pydra.engine.portable.store import Committed
    from pydra.engine.node import Node
    from pydra.engine.plan import Plan
    from pydra.engine.store import ResultStore
    from pydra.engine.workflow import Workflow
    from pydra.engine.submitter import Submitter


TaskType = ty.TypeVar("TaskType", bound="Task")
OutputType = ty.TypeVar("OutputType", bound="Outputs")

OnError = ty.Literal["raise_at_end", "fail_fast"]


@attrs.frozen
class JobErrorEntry:
    """The error of one job of a workflow, as plain picklable values

    Attributes
    ----------
    job_name : str
        The name of the job
    state_index : int | None
        The index of the job's element within its split, None if it has none
    exception_type : str or None
        The qualified name of the exception's class, ``module.Class``; None for a
        ``"stopped"`` entry, which records no exception
    message : str
        ``str()`` of the exception
    traceback : str
        The formatted traceback
    phase : str
        ``"run"`` if the job ran and errored, ``"resolution"`` if its inputs could
        not be resolved from its upstream results, so it never ran, ``"expansion"`` if
        a block of a partial node could not be expanded, so it has no element,
        ``"keying"`` if its checksum could not be computed (its version command, its
        environment reference under ``resolve_images="require"``, or an input value
        raised), so it never ran,
        ``"lease"`` if the lease of a workflow job could not be taken, ``"commit"`` if
        its result could not be committed (the lease was lost), ``"stopped"`` if the
        job was handed out but the run ended before it completed (its message names
        the failure that stopped the run), ``"nodes"`` for a nested workflow job that
        failed because its own nodes errored (each has an entry of its own)
    state_key : tuple | None
        The key of the element on a partial node, whose ``state_index`` is then None
    block : tuple | None
        The key of the block that could not be expanded (phase ``"expansion"``)
    path : ElementPath
        The workflow jobs that hold the job, outermost first (`Job.workflow_elements`)
    reported : bool
        Whether the driver reported it: a `Failed` or an errored result given to
        `GraphRunner.complete`
    """

    job_name: str
    state_index: int | None
    exception_type: str | None
    message: str
    traceback: str
    phase: str = "run"
    state_key: tuple | None = None
    block: tuple | None = None
    path: ElementPath = ()
    reported: bool = False


def element_label(
    name: str, state_index: int | None, state_key: tuple | None = None
) -> str:
    """The name of an element in messages: ``B[1,0]`` on a partial node (its key),
    ``B(3)`` on any other split node, ``B`` without a split"""
    if state_key is not None:
        return f"{name}[{key_text(state_key)}]"
    if state_index is not None:
        return f"{name}({state_index})"
    return name


class Logged(dict):
    """A dict that also lists each key set, in order (``log``, append-only), so that a
    reader can take the keys set since it last looked without scanning the dict"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.log: list = list(self)

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        try:
            self.log.append(key)
        except AttributeError:  # being unpickled or copied: items come before state
            self.log = [key]


def _settle(
    value: ty.Any, combined: bool, mode: str, fill: ty.Any, slot: int
) -> tuple[ty.Any, list[tuple[int, str]], tuple[int, int, Absent] | None]:
    """Apply an input field's ``absent`` mode to a value it read (RFC 0002 section 2.3(a))

    Parameters
    ----------
    value : Any
        The value read
    combined : bool
        Whether it is a combined read, a list of upstream elements
    mode, fill : str, Any
        The field's ``absent`` mode and fill value
    slot : int
        ``WHOLE`` for the field's own value, else the value's element index in the
        field's value (a lazy field inside it), where an absent value is dropped or filled

    Returns
    -------
    value : Any
        The value under the mode, ``DROP`` if it is dropped from the field's value
    found : list[tuple[int, str]]
        The element index and cause of each ``Absent`` accepted, dropped or filled
    propagated : tuple[int, int, Absent] or None
        The element index, the index in the value read and the ``Absent`` that
        propagates, None if none does
    """
    if isinstance(value, Absent):
        found = [(slot, value.cause)]
        if mode == "accept":
            return value, found, None
        if mode == "fill":
            return fill, found, None
        if mode == "drop" and combined:  # a combined read of a wholly absent node
            return [], found, None
        if mode == "drop" and slot != WHOLE:
            return DROP, found, None
        return value, [], (slot, WHOLE, value)  # a whole value has no elements to drop
    if not combined or not isinstance(value, (list, StateArray)):
        return value, [], None
    where = [i for i, v in enumerate(value) if isinstance(v, Absent)]
    if not where:
        return value, [], None
    base = 0 if slot == WHOLE else slot
    if mode == "propagate":
        return value, [], (base + where[0], where[0], value[where[0]])
    found = [(base + i, value[i].cause) for i in where]
    if mode == "drop":
        value = type(value)(v for v in value if not isinstance(v, Absent))
    elif mode == "fill":
        value = type(value)(fill if isinstance(v, Absent) else v for v in value)
    return value, found, None


class NodeExecution(ty.Generic[TaskType]):
    """A wrapper around a workflow node containing the execution state of the tasks that
    are generated from it.

    A node is classified once its upstream nodes have started (``mode``):

    * ``"static"``: its elements are known when it starts, indexed by int as before;
    * ``"partial"``: it splits over an upstream output (or reads a partial node through
      its state), so it is expanded one *block* per upstream element as each succeeds.
      Its elements are keyed by ``state_key``, a tuple of coordinates that never
      changes; ``state_index`` is filled in when the node is *sealed* (every block
      expanded);
    * ``"barrier"``: a shape that cannot be expanded per block, which waits for every
      upstream node to be done as before;
    * ``"error"``: a combiner that cannot apply, reported as a resolution error.
    """

    name: str
    node: "Node"
    submitter: "Submitter"

    # List of tasks that were completed successfully
    successful: dict[ty.Any, "Job[TaskType]"]
    # List of tasks that failed
    # (an element whose inputs could not be resolved is mapped to the exception)
    errored: dict[ty.Any, "Job[TaskType] | Exception"]
    # Elements that couldn't be run due to upstream errors, mapped to the upstream
    # nodes whose errored or unrunnable elements they read (keyed by None if the whole
    # node couldn't be started, by a ``Block`` for a block that failed unexpanded)
    unrunnable: dict[ty.Any, list["NodeExecution"]]
    # List of tasks that are queued
    queued: dict[ty.Any, "Job[TaskType]"]
    # List of tasks that are queued
    running: dict[ty.Any, tuple["Job[TaskType]", datetime]]
    # Elements that are waiting on upstream elements, mapped to the upstream nodes and
    # what of them they read (a range of all of a static node's indices, or ``ALL``,
    # stands for reading all of its elements)
    blocked: dict[ty.Any, list[tuple["NodeExecution", ty.Any]]] | None

    # Jobs of the elements, created when they are released or first read
    _tasks: dict[ty.Any, "Job[TaskType] | None"] | None

    workflow: "Workflow"
    # The nested workflows that hold the node, outermost first
    path: tuple[str, ...]

    graph: DiGraph["NodeExecution"] | None

    # The jobs completed absent and not yet collected by the runner
    _absent: list["Job[TaskType]"]
    # The Absent a splitter input resolved to, which leaves the node no elements
    absent: "Absent | None"
    # The node whose state it inherits that absence from, None if its own splitter input
    absent_inherits: str | None

    # Descriptions of input-resolution errors not yet collected by ``Submitter``
    _resolution_errors: list[str]
    _resolution_entries: "list[JobErrorEntry]"
    # The progress of the predecessors when the blocked elements were last checked
    _progress: tuple | None

    # the tables whose changes are progress for `GraphRunner.ready` (`progress.changed`)
    _TRACKED = frozenset(
        {
            "blocked",
            "successful",
            "errored",
            "unrunnable",
            "queued",
            "_mode",
            "_partial",
        }
    )

    def __setattr__(self, name, value):
        if name in self._TRACKED:
            value = tracked(value)
            if self.__dict__.get(name, UNSET) != value:
                changed()
        super().__setattr__(name, value)

    def __init__(
        self,
        node: "Node",
        submitter: "Submitter",
        workflow: "Workflow",
        path: tuple[str, ...] = (),
        elements: ElementPath = (),
        cache_dir: Path | None = None,
    ):
        self.name = node.name
        # the slot of the workflow job, where links to the node's jobs are made
        self.cache_dir = cache_dir
        self.path = path
        self.elements = elements
        self.node = node
        self.submitter = submitter
        # Initialize the state dictionaries
        self._tasks = None
        self.blocked = None
        self.successful = Logged()
        self.errored = Logged()
        self.queued = {}
        self.running = {}  # Not used in logic, but may be useful for progress tracking
        self.unrunnable = Logged()
        self.workflow = workflow
        self.graph = None
        self._resolution_errors = []
        self._resolution_entries = []
        self._progress = None
        self._mode: str | None = None
        self._mode_error: Exception | None = None
        self._node_error: Exception | None = None
        # the blocks, keys and groups of a partial node
        self._partial: PartialExpansion | None = None
        self._absent = []
        self.absent = None
        self.absent_inherits = None
        # the split inputs of a barrier node that read an Absent upstream element as an
        # empty sub-state, each with the upstream node
        self._emptied: dict[str, str] = {}

    @property
    def state(self):
        return self.node.state

    def __repr__(self):
        return (
            f"NodeExecution(name={self.name!r}, blocked={list(self.blocked or ())}, "
            f"queued={list(self.queued)}, running={list(self.running)}, "
            f"successful={list(self.successful)}, errored={list(self.errored)}, "
            f"unrunnable={list(self.unrunnable)})"
        )

    @property
    def inputs(self) -> "Node.Inputs":
        return self.node.inputs

    @property
    def _task(self) -> "Node":
        return self.node._task

    @property
    def is_partial(self) -> bool:
        return self._mode == "partial"

    @property
    def tasks(self) -> list["Job[TaskType]"]:
        """The jobs of all elements, in state order, creating any that do not exist
        yet (all upstream elements they read must have succeeded)"""
        if self._tasks is None:
            raise RuntimeError("Tasks have not been generated")
        indices = sorted(self._tasks) if self.is_partial else self._tasks
        return [self.job(index) for index in indices]

    def job(self, index: ty.Any) -> "Job[TaskType]":
        """The job of one element of the node, created on first use. The upstream
        elements that its lazy inputs read must have completed by then.

        Parameters
        ----------
        index : int, tuple or None
            The state index of the element (its key on a partial node; an int on a
            sealed partial node is its flat index), None if the node has no state
        """
        if self.is_partial and isinstance(index, int):
            index = self._partial.keys_by_rank[index]
        if (job := self._tasks[index]) is None:
            job = self._tasks[index] = self._new_job(index)
        return job

    def _new_job(self, index: ty.Any) -> "Job[TaskType]":
        """The job of an element, formed without being kept (:meth:`job` keeps it)"""
        if self.is_partial:
            state_index, state_key = self._partial.rank.get(index), index
        else:
            state_index, state_key = index, None
        task, propagated, accepted = self._resolve(index)
        job = Job(
            task=task,
            submitter=self.submitter,
            environment=self.node._environment,
            name=self.node.name,
            hooks=self.node._hooks,
            resources=self.node._resources,
            state_index=state_index,
            state_key=state_key,
            cache_dir_ref=self._cache_dir_ref(state_index, state_key),
        )
        job.workflow_path = self.path
        job.workflow_elements = self.elements
        job._accepted_absent = accepted
        if propagated is not None:
            # its identity is the absence record: the task's checksum is never computed
            job._propagated_absent, identity, how = propagated
            job._gated = how == "gated"
            job._unsuffixed_checksum = job._checksum = identity
        return job

    def _cache_dir_ref(
        self, state_index: int | None, state_key: tuple | None = None
    ) -> Path | None:
        """Where the link to the slot of an element's job is made; None if it is not"""
        if self.cache_dir is None or (state_key is not None and state_index is None):
            return None
        node_ref = self.cache_dir / NODES_DIR / quote(self.name, safe="")
        return node_ref if state_index is None else node_ref / str(state_index)

    # ------------------------------------------------------------------------------
    # Classification

    @property
    def mode(self) -> str | None:
        """``"static"``, ``"partial"``, ``"barrier"`` or ``"error"`` once classified
        (when every upstream node has started), else None"""
        return self._mode

    def _classify(self) -> str:
        """Classify the node (see :func:`~pydra.engine.partial.classify`); its upstream
        nodes must have started"""
        if self._mode is None:
            self._mode = "static"  # while the upstream nodes are classified
            mode, detail = classify(self)
            if mode == "partial":
                self._partial = detail
            elif mode == "error":
                self._mode_error = detail
            self._mode = mode
        return self._mode

    # ------------------------------------------------------------------------------
    # Whole-node absence (RFC 0002 section 2.3(a))

    def _inherit_absent(self) -> bool:
        """Make the node absent as a whole if its state inherits that of a wholly absent
        node; whether it did"""
        for upstream in (self.state.other_states or {}) if self.state else ():
            if (inherited := self.graph.node(upstream).absent) is not None:
                self._become_absent(inherited, upstream)
                return True
        return False

    def _become_absent(self, absent: Absent, inherits: str | None = None) -> None:
        """Make the node absent as a whole: it has no elements, is never classified,
        expanded, routed, placed or looked up, and every read of it is ``absent``. Only
        called before the node has an element (a partial node that has expanded no
        block)"""
        self.absent = absent
        self.absent_inherits = inherits
        self._mode = "static"
        self._partial = None
        self._tasks = {}
        self.blocked = {}

    # ------------------------------------------------------------------------------
    # Starting

    def start(self) -> None:
        """Prepare the state of the node and record, for each of its elements, the
        upstream elements it reads"""
        indices: range | list[int | None]
        try:
            self._check_absent_combine()
        except AbsentGroupError as exc:
            self._fail_node(exc)
            return
        if self.state:
            self._inherit_absent()
            values = {}
            for name, value in self.node.state_values.items():
                if self.absent is not None:
                    break
                if name in self.node.state.current_splitter_rpn:
                    if name in ("*", "."):
                        continue
                    if isinstance(value, LazyField):
                        values[name] = value._get_value(
                            workflow=self.workflow, graph=self.graph
                        )
                    else:
                        values[name] = value
                    if isinstance(values[name], Absent):
                        # absent as a whole: no elements, and readers get the Absent
                        self.absent = values[name]
                        break
                    if isinstance(value, LazyOutField):
                        _check_splittable(self.name, name, values[name])
            if self.absent is not None:
                indices = []
            elif self._mode == "barrier":
                try:
                    self._check_barrier(values)
                    self.state.prepare_states(values)
                    self.state.prepare_inputs()
                except PydraStateError as exc:
                    self._fail_node(exc)
                    return
                except Exception as exc:  # today's State cannot prepare this shape
                    error = PydraStateError(
                        f"Node {self.name!r} could not prepare its state: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    error.__cause__ = exc
                    self._fail_node(error)
                    return
                indices = range(len(self.state.states_ind))
            else:
                self.state.prepare_states(values)
                self.state.prepare_inputs()
                indices = range(len(self.state.states_ind))
        else:
            indices = [None]
        self._tasks = dict.fromkeys(indices)
        self.blocked = {}
        for index in indices:
            upstream = self._upstream(index)
            for node, inds in upstream:
                if isinstance(inds, range):
                    missing = [] if len(inds) == len(node._tasks) else list(inds)
                elif isinstance(inds, list):
                    missing = [i for i in inds if i not in node._tasks]
                else:
                    missing = []
                if missing:
                    raise RuntimeError(
                        f"Element {index} of node {self.name!r} reads elements {missing} "
                        f"of node {node.name!r}, which has elements {list(node._tasks)}"
                    )
            self.blocked[index] = upstream

    def _absent_axes(self) -> dict[str, tuple[bool, str]]:
        """The split inputs, of this node or of a node its state inherits, along which an
        upstream element's ``Absent`` left a sub-state empty. Each maps to whether a
        reader combining it forms the absent group (a chain of partial nodes does) and
        the upstream node whose element was absent"""
        axes = {name: (False, source) for name, source in self._emptied.items()}
        if self.is_partial:
            for ident, _, record in self._partial.absent:
                if ident[0] == "block":
                    for name, lf in self._partial.spec.inner.items():
                        axes.setdefault(name, (True, lf._node.name))
        for upstream in (self.state.other_states or {}) if self.state else ():
            node = self.graph.node(upstream)
            for name, (formed, source) in node._absent_axes().items():
                formed = formed and node.is_partial
                if axes.get(name, (True,))[0]:
                    axes[name] = (formed, source)
        return axes

    def _check_absent_combine(self) -> None:
        """Refuse a combine that keeps a group only an absent sub-state of an upstream
        node would fill, when this node cannot form that group and give its reader the
        ``Absent`` (it, or a node between, is not partial): raises ``AbsentGroupError``
        """
        state = self.state
        if not state or not state.combiner or not state.splitter_rpn_final:
            return
        axes = {}
        for upstream in state.other_states or {}:
            node = self.graph.node(upstream)
            for name, (formed, source) in node._absent_axes().items():
                formed = formed and node.is_partial and self.is_partial
                if axes.get(name, (True,))[0]:
                    axes[name] = (formed, source)
        for name in state.combiner:
            if name in axes and not axes[name][0]:
                raise AbsentGroupError(
                    f"Node {self.name!r} combines {name!r}, along which an element of "
                    f"{axes[name][1]!r} is an Absent: the reader of that element's group "
                    "must receive the Absent, and only a chain of partial nodes forms it"
                )

    def _check_barrier(self, values: dict) -> None:
        """Refuse what today's ``State`` gets silently wrong: a ragged or mixed inner
        input, an inner source that is combined, an upstream element that is an
        ``Absent``, or a partial upstream node whose elements today's ``State`` cannot
        index (raises ``PydraStateError``)"""
        for name, value in self.node.state_values.items():
            if name not in values or not isinstance(value, LazyOutField):
                continue
            source = self.graph.node(value._node.name)
            if (
                source.state
                and source.state.combiner
                and source.state.splitter_rpn_final
            ):
                raise PydraStateError(
                    f"Node {self.name!r} splits {name!r} over the output of combined node "
                    f"{source.name!r}, which only a partial node can index"
                )
            items = list(values[name]) if is_sequence(values[name]) else []
            emptied = source.name in (self.state.other_states or {}) and any(
                isinstance(i, Absent) for i in items
            )
            if emptied:
                if self.state.combiner:
                    raise AbsentGroupError(
                        f"Node {self.name!r} splits {name!r} over an upstream element of "
                        f"{source.name!r} that is an Absent and combines "
                        f"{self.state.combiner}: a reader of that element's absent "
                        "sub-state receives its Absent, which only a partial node can "
                        "give"
                    )
                # an absent sub-state is an empty one (in place: ``State`` reads it)
                items = [[] if isinstance(i, Absent) else i for i in items]
                values[name] = type(values[name])(items)
                if not self.is_partial:  # a partial node forms its absent groups
                    self._emptied[name] = source.name
            kinds = {len(i) if is_sequence(i) else None for i in items}
            if len(kinds) > 1:
                note = " (an Absent upstream element is empty)" if emptied else ""
                raise PydraStateError(
                    f"Node {self.name!r} splits {name!r} over upstream values of unequal "
                    f"lengths {sorted(kinds, key=str)}{note}, which only a partial node "
                    "can index"
                )
        for name in self.state.other_states:
            node = self.graph.node(name)
            if node.is_partial:
                if (error := node._legacy_prepare()) is not True:
                    raise PydraStateError(
                        f"Node {self.name!r} reads partial node {name!r} through a splitter "
                        f"that cannot be expanded per element: {error}"
                    )

    def _fail_node(self, exc: Exception) -> None:
        """Record an error of the whole node, which runs no element"""
        self._node_error = exc
        self.errored[None] = exc
        self._tasks = {}
        self.blocked = {}
        try:
            raise exc
        except Exception:
            trace = format_exc()
        self._resolution_errors.append(
            f"Node {self.name!r}, its state could not be prepared, errored:\n{trace}"
        )
        self._resolution_entries.append(
            error_entry(self.name, None, exc, phase="resolution")
        )

    # ------------------------------------------------------------------------------
    # What a node shows its readers (partial nodes delegate to ``self._partial``)

    def _final_keys(self) -> list:
        """The final keys of the node that exist now"""
        if self.is_partial:
            return self._partial.final_keys()
        if not self.state:
            return [None]
        return list(range(len(self.state.states_ind_final)))

    def _final_fields(self, key) -> dict:
        """The coordinate of each final path of one final key"""
        if self.is_partial:
            return self._partial.final_fields(key)
        if key is None or not self.state:
            return {}
        return {(n,): c for n, c in self.state.states_ind_final[key].items()}

    def _final_status(self, key) -> str:
        """``"ok"``, ``"failed"`` or ``"pending"`` for the elements of one final key"""
        spec = self._read_indices(key)
        if _has_failed(self, spec):
            return "failed"
        if _has_succeeded(self, spec):
            return "ok"
        return "pending"

    def _absent_substates(self) -> list:
        """Each absent sub-state of a partial node, own or inherited, with the fields it
        fixes in the node's path space and its ``(Absent, producer)``"""
        return self._partial.absent if self.is_partial else []

    def _failed_blocks(self) -> list[tuple[ty.Any, dict]]:
        """Each failed or errored block of a partial node, own or inherited, with the
        fields it fixes in the node's path space"""
        return self._partial.failed if self.is_partial else []

    @property
    def _block_errors(self) -> list[str]:
        """The errors of the blocks of a partial node that could not be expanded"""
        return self._partial.block_errors if self._partial is not None else []

    @property
    def settled(self) -> bool:
        """Whether every element the node will have is known: its sources are settled,
        every source key has a registered block, and no block is pending. A node that is
        not partial is settled once started"""
        if not self.is_partial:
            return bool(self.started)
        return self._partial.settled()

    @property
    def sealed(self) -> bool:
        """Whether the node is settled with every block expanded and every source
        sealed; the elements of a partial node then get their flat ``state_index``"""
        if not self.is_partial:
            return bool(self.started)
        return self._partial.sealed()

    def _may_produce(self, assignment: dict) -> bool:
        """Whether an element whose final coordinates agree with ``assignment`` may still
        appear (conservative: True when it cannot be ruled out)"""
        if not self.is_partial:
            return not self.started
        return self._partial.may_produce(assignment)

    def _has_open_group(self, assignment: dict) -> bool:
        return self.is_partial and self._partial.has_open_group(assignment)

    def _blocks_summary(self) -> str:
        """The blocks of a partial node that are not expanded, for ``stuck()``"""
        return self._partial.summary() if self.is_partial else ""

    def _token(self) -> tuple:
        """The progress of the node as its readers see it"""
        token = (len(self.successful), len(self.errored), len(self.unrunnable))
        if self.is_partial:
            token += self._partial.token()
        return token

    def _legacy_prepare(self) -> "bool | Exception":
        """Prepare a partial node's ``State`` as today's barrier path would, for a
        barrier reader (see ``PartialExpansion.legacy_prepare``)"""
        return self._partial.legacy_prepare()

    def read_value(self, retrieve: ty.Callable[["Job"], ty.Any], state_index: ty.Any):
        """The value of a partial node's output for a reader (see
        ``LazyOutField._get_value``): one element, one group, or all of them once
        sealed"""
        return self._partial.read_value(retrieve, state_index)

    @property
    def started(self) -> bool:
        return (
            self.successful
            or self.errored
            or self.unrunnable
            or self.queued
            or self.blocked is not None
        )

    @property
    def done(self) -> bool:
        self.update_status()
        if not self.started:
            return False
        if self.is_partial and not self.settled:
            return False
        # Check to see if any previously queued tasks have completed
        return not (self.queued or self.blocked or self.running)

    @property
    def has_errored(self) -> bool:
        self.update_status()
        return bool(self.errored)

    def update_status(self) -> None:
        """Updates the status of the tasks in the node."""
        if not self.started:
            return
        # A job handed to an executor is not polled: it is classified when its outcome
        # is reported to ``GraphRunner.complete``, which holds the result on the job
        for index, job in list(self.queued.items()):
            status = self._reported_status(job)
            if status is None:
                continue
            if status == "done":
                self.successful[index] = self.queued.pop(index)
            elif status == "errored":
                self.errored[index] = self.queued.pop(index)
            elif job.run_start_time:
                self.running[index] = (
                    self.queued.pop(index),
                    job.run_start_time,
                )
        for index, (job, _) in list(self.running.items()):
            status = self._reported_status(job)
            if status == "done":
                self.successful[index] = self.running.pop(index)[0]
            elif status == "errored":
                self.errored[index] = self.running.pop(index)[0]

    @staticmethod
    def _reported_status(job: "Job") -> str | None:
        """``"done"`` or ``"errored"`` for a job whose outcome is known, ``"pending"``
        for one that is not handed out, ``None`` for one still awaiting its report"""
        held = job._held
        if held is not None:
            return "errored" if held.errored else "done"
        if job.errored:
            return "errored"
        if job._awaiting_run:
            return None
        try:
            return "done" if job.done else "pending"
        except ValueError:  # raised by Job.done if the job has errored
            return "errored"

    @property
    def all_failed(self) -> bool:
        pending = self.is_partial and not self.settled
        return (self.unrunnable or self.errored or self._block_errors) and not (
            self.successful or self.blocked or self.queued or pending
        )

    def _lazy_reads(self, index: ty.Any) -> ty.Iterator[tuple[str, LazyField, ty.Any]]:
        """The lazy inputs of one element that are read from upstream (i.e. are not
        state values), then each lazy field inside an input's value by its entry key
        (:attr:`Node.entries`), with the state index each is read at, followed by the
        node's gates
        (:attr:`Node.gates`), which the element waits for as it does for its inputs

        Parameters
        ----------
        index : int, tuple or None
            The state index of the element (its key on a partial node), None if the
            node has no state
        """
        if self.is_partial:
            vals = self._partial.vals[index]
            inputs_ind = self._partial.inputs_ind[index]
        else:
            vals = self.state.states_val[index] if index is not None else {}
            inputs_ind = self.state.inputs_ind[index] if index is not None else {}
        for name, value in self.node.lazy_inputs + list(self.node.gates.items()):
            state_key = f"{self.name}.{name}"
            if isinstance(value, LazyField) and state_key not in vals:
                yield name, value, inputs_ind.get(state_key)

    def _split_task(self, index: ty.Any) -> "Task[OutputType]":
        """Resolve the task of one element of the node from its state values and the
        upstream values its lazy inputs read

        Parameters
        ----------
        index : int, tuple or None
            The state index of the element (its key on a partial node), None if the
            node has no state
        """
        return self._resolve(index)[0]

    def _resolve(self, index: ty.Any) -> tuple[
        "Task[OutputType]",
        tuple[Absent, str, str] | None,
        list[tuple[str, int, str]],
    ]:
        """Resolve the task of one element, applying first its gates (RFC 0002 section
        2.3(b)) and then each input field's ``absent`` mode (section 2.3(a)). A
        whole-value ``Absent`` propagates under ``"drop"`` too, as it has no elements to
        drop.

        Parameters
        ----------
        index : int, tuple or None
            The state index of the element (its key on a partial node), None if the
            node has no state

        Returns
        -------
        task : Task
            The element's task, a ``"drop"`` field's combined value without its absent
            elements and a ``"fill"`` field's with each replaced by the fill
        propagated : tuple[Absent, str, str] or None
            The ``Absent`` the element completes with, the job's identity
            (:func:`~pydra.engine.absent.absence_identity`) and how: ``"gated"`` with
            ``Absent("not-routed")`` when a gate switches it off, ``"absent"`` with the
            ``Absent`` of a gate that is one, or else of the first propagating field in
            declaration order; None if it runs
        accepted : list[tuple[str, int, str]]
            The ``(field, element index, cause)`` of every accepted, replaced or filled
            ``Absent``

        Raises
        ------
        AbsentNotAccepted
            An ``Absent`` is left inside the value of a field that does not accept it.
        """
        # step 1, the gates, read before any data input is resolved: a gated-off
        # element is never looked up, shared or committed, nor are its data coerced
        reads = {}
        gates = {n: v for n, v in self.node.gates.items() if isinstance(v, bool)}
        data = []
        for name, value, state_index in self._lazy_reads(index):
            reads[name] = (value, state_index)
            if name not in self.node.gates:
                data.append(name)
                continue
            gates[name] = value._get_value(
                workflow=self.workflow, graph=self.graph, state_index=state_index
            )
        # the ``unless`` gates in order, then ``when``: the first that does not pass decides
        order = [n for n in self.node.gates if n != "_when"] + ["_when"]
        for name, value in ((n, gates[n]) for n in order if n in gates):
            if not isinstance(value, (bool, Absent)):
                raise GateTypeError(
                    f"The gate {name[1:]!r} of node {self.name!r} resolved to a "
                    f"{type(value).__name__} ({value!r}): a gate must be a bool or an "
                    "Absent, not a reference to one"
                )
            if isinstance(value, Absent):
                absent, how, cause = value, "absent", value.cause
            elif value is not (name == "_when"):
                path = "/".join((*self.path, self.name))
                absent, how, cause = (
                    Absent(NOT_ROUTED, source=path),
                    "gated",
                    NOT_ROUTED,
                )
            else:
                continue
            task = self._skipped_task(index, data, absent)
            identity = absence_identity(
                task_definition(task),
                self._producer(reads.get(name), WHOLE),
                (name, WHOLE, cause),
            )
            return task, (absent, identity, how), []
        resolved, got, combined = {}, {}, set()
        with resolving():
            resolved.update(self._split_values(index))
            for name in data:
                value, state_index = reads[name]
                got[name] = value._get_value(
                    workflow=self.workflow, graph=self.graph, state_index=state_index
                )
                if self._reads_combined(value, state_index):
                    combined.add(name)
        # step 2, propagation of Absent inputs: each value read is settled under its
        # field's mode, a lazy field inside an input's value as an element of that value
        accepted, propagated, modes = [], None, {}
        for field in get_fields(self.node._task):
            name = field.name
            mode = modes[name] = field.absent or "propagate"
            if name in self.node.nested_reads:
                settled, offset = [], 0
                for position, _ in self.node.nested_reads[name]:
                    key = entry_key(name, position)
                    value, found, propagated = _settle(
                        got[key], key in combined, mode, field.fill, position + offset
                    )
                    if propagated is not None:
                        propagated = (name, key, *propagated)
                        break
                    if key in combined and isinstance(got[key], (list, StateArray)):
                        offset += len(got[key]) - 1
                    accepted += [(name, i, cause) for i, cause in found]
                    settled.append(value)
                if propagated is not None:
                    break
                leaves = iter(settled)
                resolved[name] = substitute_lazy(
                    self.node._task[name], lambda _: next(leaves)
                )
                continue
            original = got.get(name, resolved.get(name, self.node._task[name]))
            value, found, propagated = _settle(
                original, name in combined, mode, field.fill, WHOLE
            )
            if propagated is not None:
                propagated = (name, name, *propagated)
                break
            accepted += [(name, i, cause) for i, cause in found]
            if name in got or value is not original:
                resolved[name] = value
        if propagated is not None:
            name, key, element, read_element, absent = propagated
            task = self._skipped_task(index, data, absent)
            producer = self._producer(reads.get(key), read_element)
            identity = absence_identity(
                task_definition(task), producer, (name, element, absent.cause)
            )
            return task, (absent, identity, "absent"), []
        with resolving():
            task = attrs.evolve(self.node._task, **resolved)
        for name, mode in modes.items():
            if mode != "accept" and contains_absent(getattr(task, name)):
                raise AbsentNotAccepted(
                    f"{self.name}.{name} holds an Absent; declare absent='accept' (or "
                    "'fill') on the field, or read the value element by element"
                )
        return task, None, accepted

    def _split_values(self, index: ty.Any) -> dict[str, ty.Any]:
        """The value of each split input for one element"""
        if index is None:
            return {}
        if self.is_partial:
            vals = self._partial.vals[index]
        else:
            vals = self.state.states_val[index]
        keys = {name: f"{self.name}.{name}" for name in self.node.input_names}
        return {name: vals[key] for name, key in keys.items() if key in vals}

    def _skipped_task(
        self, index: ty.Any, data: list[str], absent: Absent
    ) -> "Task[OutputType]":
        """The task of an element that completes with ``absent`` instead of running: it
        keeps its static inputs and static split values; each input read from upstream
        (``data``, a split value taken from an upstream output) holds ``absent``"""
        fields = [n for n in data if n not in self.node.entries]
        values = dict.fromkeys([*fields, *self.node.nested_reads], absent)
        for name, value in self._split_values(index).items():
            upstream = isinstance(self.node._task[name], LazyOutField)
            values[name] = absent if upstream else value
        with resolving():
            return attrs.evolve(self.node._task, **values)

    def _producer(
        self, read: tuple[LazyField, int | None] | None, element: int
    ) -> str | None:
        """The unsuffixed checksum of the upstream job a propagated ``Absent`` was read
        from (the element of a combined read), None if it was not read from one"""
        if read is None or not isinstance(read[0], LazyOutField):
            return None
        value, state_index = read
        upstream = self.graph.node(value._node.name)
        indices = upstream._read_elements(upstream._read_indices(state_index))
        if element != WHOLE and element < len(indices):
            # a position in the value read; for a read of every group it is a group's,
            # not an element's (identity only: a propagated job is never stored)
            position = indices[element]
        elif indices:
            position = indices[0]
        elif upstream.is_partial:  # an absent group: the job its Absent came from
            return upstream._partial.absent_producer(state_index)
        else:
            return None
        return upstream.job(position).unsuffixed_checksum

    def _reads_combined(self, value: LazyField, state_index: int | None) -> bool:
        """Whether a lazy input reads a combined value, a list of upstream elements,
        rather than one element's value"""
        if not isinstance(value, LazyOutField):
            return False
        upstream = self.graph.node(value._node.name)
        return bool(upstream.state) and (
            bool(upstream.state.combiner) or state_index is None
        )

    def _upstream(self, index: ty.Any) -> list[tuple["NodeExecution", ty.Any]]:
        """The upstream nodes, and what of them, that ``_split_task`` reads to resolve
        one element

        Parameters
        ----------
        index : int, tuple or None
            The state index of the element (its key on a partial node), None if the
            node has no state
        """
        upstream = []
        for _, value, state_index in self._lazy_reads(index):
            if isinstance(value, LazyOutField):
                node = self.graph.node(value._node.name)
                upstream.append((node, node._read_indices(state_index)))
        return upstream

    def _read_indices(self, state_index: ty.Any) -> ty.Any:
        """What of this node a downstream lazy field reads at the given state index
        (see ``LazyOutField._get_value``)

        Parameters
        ----------
        state_index : int, tuple or None
            The state index the lazy field is read at, None to read all elements, which
            are returned as a range (``ALL`` on a partial node) so that readers need not
            store every index
        """
        if self.absent is not None:  # absent as a whole: it has no elements
            return range(0)
        if self.is_partial:
            return self._partial.read_spec(state_index)
        if not self.state:
            return [None]
        if state_index is None or (self.state.combiner and not self.state.ind_l_final):
            return range(len(self.state.states_ind))
        return list(self.state.final_combined_ind_mapping[state_index])

    def _read_elements(self, spec: ty.Any) -> list:
        """The elements of this node a read spec from :meth:`_read_indices` names"""
        if spec is ALL:
            if self.is_partial and self._partial.is_sealed:
                return list(self._partial.keys_by_rank)
            return sorted(self._tasks) if self.is_partial else list(self._tasks)
        if isinstance(spec, GroupRead):
            return sorted(self._partial.groups.get(spec.key, ()))
        return list(spec)

    def get_runnable_tasks(self, graph: DiGraph) -> list["Job[TaskType]"]:
        """For a given node, release the elements whose upstream elements have
        completed successfully, and mark unrunnable the elements that read an errored
        or unrunnable upstream element.

        Parameters
        ----------
        graph : :obj:`~pydra.engine.graph.DiGraph`
            Graph object

        Returns
        -------
        runnable : list[Job]
            List of jobs that are ready to run
        """
        predecessors: list[NodeExecution] = graph.predecessors[self.node.name]
        # ``done`` refreshes a predecessor's status, so it is read for every predecessor
        # before any ``errored``/``unrunnable`` check: one that has just failed is then
        # seen as errored rather than as done-and-successful
        preds_done = [p.done for p in predecessors]
        if not self.started:
            # a predecessor that failed as a whole fails this node before it is
            # classified (classifying reads the predecessors' prepared states)
            if whole := [
                p
                for p in predecessors
                if (p._tasks is None and p.unrunnable) or p._node_error is not None
            ]:
                self.unrunnable = Logged({None: whole})
                self.blocked = {}
            elif all(p.started for p in predecessors) and self._inherit_absent():
                pass  # absent as a whole, in any mode: it has no elements
            elif all(p.started for p in predecessors):
                mode = self._classify()
                if mode == "barrier" and (
                    unrunnable := [
                        p
                        for p in predecessors
                        if p.errored or p.unrunnable or p._block_errors
                    ]
                ):
                    self.unrunnable = Logged({None: unrunnable})
                    self.blocked = {}
                elif mode == "error":
                    self._fail_node(self._mode_error)
                elif mode == "partial":
                    try:
                        self._check_absent_combine()
                    except AbsentGroupError as exc:
                        self._mode, self._partial = "error", None
                        self._fail_node(exc)
                    else:
                        self._partial.start()
                elif mode == "static" or all(preds_done):
                    self.start()
        if not self.started:
            return []
        progress = tuple(p._token() for p in predecessors)
        pending = self.is_partial and not self.settled
        if (self.blocked or pending) and progress != self._progress:
            self._progress = progress
            if self.is_partial and not self._tasks and self._inherit_absent():
                return []
            if self.is_partial:
                self._partial.register()
                self._partial.expand_ready()
            indices = sorted(self.blocked) if self.is_partial else list(self.blocked)
            for index in indices:
                upstream = self.blocked[index]
                if unrunnable := list(
                    dict.fromkeys(p for p, inds in upstream if _has_failed(p, inds))
                ):
                    del self.blocked[index]
                    self.unrunnable[index] = unrunnable
                elif all(_has_succeeded(p, inds) for p, inds in upstream):
                    del self.blocked[index]
                    self._release(index)
        if self.is_partial:
            self.sealed  # assigns the flat indices as soon as the node is sealed
        return list(self.queued.values())

    def _release(self, index: ty.Any) -> None:
        """Queue the job of an element whose upstream elements have all succeeded, or
        record the element as errored if its inputs cannot be resolved from them. An
        element whose propagating input holds an ``Absent`` completes absent at once: it
        is never looked up, shared, dispatched or committed."""
        try:
            job = self.job(index)
            if job._propagated_absent is not None:
                self._complete_absent(index, job)
                return
            self.queued[index] = job
            job._awaiting_run = True
        except (UnregisteredProvider, GateTypeError):
            raise  # a wiring error, not an error of the element
        except Exception as exc:
            if self.is_partial:
                name = element_label(self.name, None, index)
                entry = error_entry(
                    self.name, None, exc, phase="resolution", state_key=index
                )
            else:
                name = element_label(self.name, index)
                entry = error_entry(self.name, index, exc, phase="resolution")
            self.errored[index] = exc
            self._resolution_errors.append(
                f"Job {name!r}, inputs could not be resolved, errored:\n{format_exc()}"
            )
            self._resolution_entries.append(entry)

    def _complete_absent(self, index: ty.Any, job: "Job[TaskType]") -> None:
        """Complete a job with the ``Absent`` it propagates as every output"""
        absent = job._propagated_absent
        outputs = job.task.Outputs(
            **{f.name: absent for f in get_fields(job.task.Outputs)}
        )
        job._held = Result(
            cache_dir=Path(job.cache_root),
            outputs=outputs,
            task=job.task,
            stored=False,
        )
        job._awaiting_run = False
        self.successful[index] = job
        self._absent.append(job)

    def pop_absent(self) -> list["Job[TaskType]"]:
        """The jobs completed absent since the last call"""
        jobs, self._absent = self._absent, []
        return jobs

    def pop_resolution_errors(
        self, entries: "list[JobErrorEntry] | None" = None
    ) -> list[str]:
        """The input-resolution errors recorded since the last call, and their records
        added to ``entries`` if given"""
        errors, self._resolution_errors = self._resolution_errors, []
        records, self._resolution_entries = self._resolution_entries, []
        if entries is not None:
            entries.extend(records)
        return errors


STORE_READERS = 4
"""Store reads a runner runs at once off its driver's thread: enough to overlap the latency
of reads on shared storage without flooding it; an unmeasured default."""


def find_before_dispatch(
    store: "ResultStore",
    job: Job,
    lookup: bool,
    outputs: ty.Collection[str] | None = None,
) -> tuple[ty.Any, bool]:
    """What ``store.find`` answers for ``job`` before it is leased, and whether that is the
    complete answer of ``find(job)``: with ``lookup`` it is; otherwise the store is asked
    ``find(job)`` only if the job's own address may hold an entry (`present`). ``outputs``
    is passed to ``find``.
    ``(None, False)`` when there is nothing at the address or the store cannot be read
    (the job is then looked up under its lease)."""
    try:
        if lookup or store.present(job):
            return store.find(job, outputs=outputs), True
        return None, False
    except Exception as exc:
        logger.debug("Looking up %s before dispatch: %s", job.checksum, exc)
        return None, False


def _check_splittable(node: str, state_key: str, value: ty.Any) -> None:
    """Refuse an upstream output a splitter splits over that is not a sequence, such as a
    reference an external driver completed the upstream job with (RFC 0002 section 3.5)
    """
    if hasattr(value, "__len__") and hasattr(value, "__getitem__"):
        return
    field = state_key.rpartition(".")[2]
    raise TypeError(
        f"Node {node!r} splits over {field!r}, whose upstream value is a "
        f"{type(value).__name__} ({value!r}): a value a splitter splits over must be a "
        "real sequence, not a reference to one"
    )


class AbsentGroupError(PydraStateError):
    """A combine that would keep the group of an upstream element whose output is an
    ``Absent`` (RFC 0002 section 2.3(a)), on a path that cannot give that group's reader
    the ``Absent``: a barrier node, or a node that is not partial, lies between"""


class GateTypeError(TypeError):
    """A gate that resolved to a value other than a ``bool`` or an ``Absent``, such as a
    reference an external driver completed the predicate's job with (RFC 0002 section
    3.5). It is raised from :meth:`GraphRunner.ready`, not recorded as the element's
    resolution error"""


def _has_failed(node: NodeExecution, indices: ty.Any) -> bool:
    """Whether any of the elements of a node that a reader reads has errored or is
    unrunnable"""
    if indices is ALL:
        return bool(node.errored or node.unrunnable or node._block_errors)
    if isinstance(indices, GroupRead):
        return node._partial.group_failed(indices.key)
    if not node.is_partial and len(indices) == len(node._tasks):
        return bool(node.errored or node.unrunnable)
    return any(i in node.errored or i in node.unrunnable for i in indices)


def _has_succeeded(node: NodeExecution, indices: ty.Any) -> bool:
    """Whether the elements of a node that a reader reads have all succeeded"""
    if indices is ALL:
        if node.is_partial and not node.sealed:
            return False
        return len(node.successful) == len(node._tasks)
    if isinstance(indices, GroupRead):
        return node._partial.group_succeeded(indices.key)
    if not node.is_partial and len(indices) == len(node._tasks):
        return len(node.successful) == len(node._tasks)
    return all(i in node.successful for i in indices)


def job_error(job: "Job", exc: BaseException) -> str:
    """Describe the error of a job"""
    error_msg = "".join(format_exception(type(exc), exc, exc.__traceback__))
    if match := re.match(r'.*"""(.*)""".*', error_msg, flags=re.DOTALL | re.MULTILINE):
        error_msg = match.group(1)
    task_name = element_label(
        job.name,
        job.state_index if job.state_key is None else None,
        job.state_key,
    )
    try:
        task = repr(job.task)
    except Exception as repr_exc:
        task = f"<{type(job.task).__name__}: repr raised {repr_exc!r}>"
    return f"Job {task_name!r}, {task}, errored:{error_msg}"


class RecordedError(RuntimeError):
    """An error recorded by a worker that could not be read back as the exception raised:
    its message is the traceback's last line, :attr:`exception_type` the type's
    qualified name (None if not recorded)"""

    def __init__(self, message: str, exception_type: str | None = None):
        super().__init__(message)
        self.exception_type = exception_type


def result_error(job: "Job", result: "Result") -> BaseException:
    """The error of an errored result as its worker recorded it (``_error.pklz``): the
    exception itself where it was pickled, else a `RecordedError`; a `RuntimeError`
    naming the missing record when there is none. The recorded traceback is kept as
    ``recorded_traceback``."""
    recorded = result.errors or {}
    error = recorded.get("error message")
    if isinstance(error, BaseException):
        return error
    if isinstance(error, str):
        error = [error]
    if error:
        text = "".join(error)
        try:
            exc = cp.loads(recorded["exception pickle"])
        except Exception:  # not recorded, or its class cannot be loaded here
            exc = None
        if not isinstance(exc, BaseException):
            last = text.rstrip().splitlines()[-1] if text.strip() else ""
            exc = RecordedError(last, recorded.get("error type"))
        exc.recorded_traceback = text  # type: ignore[attr-defined]
        return exc
    return RuntimeError(
        f"Job {job.name!r} errored and left no error record in {str(job.cache_dir)!r}"
    )


def error_entry(
    job_name: str,
    state_index: int | None,
    exc: BaseException,
    phase: str = "run",
    state_key: tuple | None = None,
    block: tuple | None = None,
    path: ElementPath = (),
    reported: bool = False,
) -> JobErrorEntry:
    """The record of an exception"""
    exc_class = type(exc)
    exception_type = exc.exception_type if isinstance(exc, RecordedError) else None
    return JobErrorEntry(
        job_name=job_name,
        state_index=state_index,
        exception_type=exception_type
        or f"{exc_class.__module__}.{exc_class.__qualname__}",
        message=str(exc),
        traceback=getattr(exc, "recorded_traceback", None)
        or "".join(format_exception(exc_class, exc, exc.__traceback__)),
        phase=phase,
        state_key=state_key,
        block=block,
        path=path,
        reported=reported,
    )


def job_entry(
    job: "Job", exc: BaseException, phase: str = "run", reported: bool = False
) -> JobErrorEntry:
    """The record of an exception of a job: by its ``state_key`` on a partial node, by
    its ``state_index`` on any other"""
    index = None if job.state_key is not None else job.state_index
    return error_entry(
        job.name,
        index,
        exc,
        phase=phase,
        state_key=job.state_key,
        path=job.workflow_elements,
        reported=reported,
    )


@attrs.frozen
class Failed:
    """The outcome of a job that could not be run: the error that stopped it, as raised"""

    error: BaseException


@attrs.frozen
class NotRun:
    """The outcome of a job that did not run and did not fail: cancelled, never started, or
    held by infrastructure (``held``). The job stays pending and its readers stay blocked
    until :meth:`GraphRunner.retry` hands it out again; no error is recorded.

    Attributes
    ----------
    reason : str
        Why the job did not run
    held : bool
        Whether the cause was infrastructure (a held queue or environment)
    """

    reason: str
    held: bool


# None: the worker returned no result, which the store holds; a Committed names the entry
# the job's result is in, which the store reads
Outcome = ty.Union["Result", "Committed", Failed, NotRun, None]


def _held_outcome(job: Job, outcome: Outcome) -> "Result | Failed | None":
    """``outcome`` as a job holds it: a `Committed` is set as ``job.committed`` and the
    result it names is read through the store, a failure to read it a `Failed`"""
    from pydra.engine.portable.store import Committed

    if not isinstance(outcome, Committed):
        return outcome
    job.committed = outcome
    try:
        return job.store.read_committed(job, outcome)
    except Exception as exc:
        return Failed(exc)


@attrs.frozen
class Settled:
    """A job the runner completed itself, without dispatching it

    Attributes
    ----------
    job : Job
        The job
    how : str
        ``"stored"`` (its result was read from the store), ``"shared"`` (it has the
        checksum of a job that was handed out, whose outcome it takes),
        ``"workflow-stored"`` (a workflow job whose stored result was used, so it was not
        expanded), ``"gated"`` (a gate switched it off, so every output of its result
        is ``Absent("not-routed")``), ``"absent"`` (a propagating input or its gate held
        an ``Absent``, which is every output of its result). A gated or absent job was
        never looked up, shared or committed
    result : Result
        Its result
    """

    job: Job
    how: ty.Literal["stored", "shared", "gated", "absent", "workflow-stored"]
    result: "Result"


@attrs.frozen
class Unrunnable:
    """An element marked unrunnable because it reads a failed or unrunnable upstream

    Attributes
    ----------
    node : str
        The node's workflow path and name, ``"/"``-joined (``"inner[0]/B"``)
    index : int | tuple | Block | None
        The element's state index (its ``state_key`` on a partial node, or the
        :class:`~pydra.engine.partial.Block` that failed before it was expanded), None
        for the whole node
    upstream : list[str]
        The upstream nodes, named as ``node``, whose failed or unrunnable elements it reads
    path : ElementPath
        The workflow jobs that hold the node, outermost first
    """

    node: str
    index: int | None
    upstream: list[str]
    path: ElementPath = ()


@attrs.frozen
class AbsentNode:
    """A node absent as a whole: a splitter input resolved to an ``Absent``, or its state
    inherits that of such a node (RFC 0002 section 2.3(a)). It has no elements, so no job
    of it is dispatched or settled; this is its record.

    Attributes
    ----------
    node : str
        The node's workflow path and name, ``"/"``-joined
    absent : Absent
        The ``Absent`` every read of it receives
    inherits : str | None
        The node, named as ``node``, whose absence its state inherits; None for the node
        whose own splitter input is the ``Absent``
    path : ElementPath
        The workflow jobs that hold the node, outermost first
    """

    node: str
    absent: Absent
    inherits: str | None
    path: ElementPath = ()


@attrs.frozen
class LoopClosed:
    """A loop that ended (RFC 0002 section 2.3(d)), reported once

    Attributes
    ----------
    loop : str
        The path of the loop's job, its element index or key included (``"refine[3]"``)
    rounds : int
        The rounds instantiated, less a last round that completed absent by propagation
    stopped : str
        ``"until"``, ``"max-rounds"``, ``"cycle"``, ``"absent"`` or ``"error"`` (a round
        failed, or ``until`` was not a ``bool`` or an ``Absent``)
    path : ElementPath
        The loop's job and the workflow jobs that hold it, outermost first; ``()`` for
        the runner's own task
    """

    loop: str
    rounds: int
    stopped: ty.Literal["until", "max-rounds", "cycle", "absent", "error"]
    path: ElementPath = ()


def _element_of(job: Job) -> "int | tuple | None":
    """A job's element: its ``state_key`` on a partial node, else its ``state_index``"""
    return job.state_key if job.state_key is not None else job.state_index


def node_label(node: "NodeExecution") -> str:
    """The name of a node with the path of the nested workflows that hold it"""
    return "/".join((*node.path, node.name))


@attrs.frozen
class Round:
    """What one call of :meth:`GraphRunner.ready` decided

    Attributes
    ----------
    dispatch : list[Job]
        The jobs to run, each handed out once, grouped by node in node order (workflow
        path, then name); ``job.rerun`` and ``job.attempt`` are already set
    settled : list[Settled]
        The jobs completed by the runner since the last call, never dispatched
    absent_nodes : list[AbsentNode]
        The nodes found absent as a whole since the last call, each reported once
    unrunnable : list[Unrunnable]
        The elements marked unrunnable since the last call, each reported once
    loops : list[LoopClosed]
        The loops that ended since the last call, each reported once
    retry_after : float | None
        Seconds until a waiting workflow lease is tried again, ``None`` if none waits
    """

    dispatch: list[Job] = attrs.field(factory=list)
    settled: list[Settled] = attrs.field(factory=list)
    unrunnable: list[Unrunnable] = attrs.field(factory=list)
    absent_nodes: list[AbsentNode] = attrs.field(factory=list)
    loops: list[LoopClosed] = attrs.field(factory=list)
    retry_after: float | None = None


class _Frame:
    """The expansion of one workflow job: its lease, its execution graph and the errors
    of its nodes. The root frame is the runner's own task, with a job only when the
    runner is given one."""

    def __setattr__(self, name, value):
        if name == "state" and self.__dict__.get(name, UNSET) != value:
            changed()  # progress for `GraphRunner.ready`
        super().__setattr__(name, value)

    def __init__(self, job, parent, path, owned):
        self.job: Job | None = job
        self.parent: "_Frame | None" = parent
        self.path: tuple[str, ...] = path
        # the workflow jobs of ``path`` as ``(name, element)``; ``()`` for the root
        self.elements: ElementPath = (
            () if parent is None else (*parent.elements, (job.name, _element_of(job)))
        )
        # whether the runner leases, checks and commits ``job``
        self.owned: bool = owned
        self.state: str = "leasing" if owned else "expanding"
        self.lease: ty.Any = None
        self.result: "Result | None" = None
        self.workflow: "Workflow | None" = None
        self.graph: "DiGraph[NodeExecution] | None" = None
        self.retry_at: float | None = None
        # whether the lookup under the lease is skipped: ``find(job)`` was asked before a
        # lease that excludes no other taker, taken without waiting
        self.checked: bool = False
        self.errors: list[str] = []
        self.entries: list[JobErrorEntry] = []
        # the state of the loop whose rounds the runner adds to the graph, if the job
        # is a loop (RFC 0002 section 2.3(d))
        self.loop: "LoopState | None" = None


class GraphRunner:
    """The execution state of one workflow job, and the rule by which its jobs are
    released.

    A driver calls :meth:`ready` for the jobs to run, runs them however it chooses,
    reports each with :meth:`complete`, and repeats until :attr:`done`. The runner reads
    the store, but never runs a leaf job.

    The runner expands nested workflows itself (:meth:`ready` returns the leaf jobs of
    every level), leasing, checking and committing each workflow job; a lease another
    process holds is tried again after :attr:`Round.retry_after`. A driver ends with
    :meth:`close`, which releases the leases of unfinished workflow jobs.

    Every job the runner completes itself (read from the store, shared with a job of the
    same checksum, or a stored workflow job) is reported in :attr:`Round.settled`; a driver
    never receives a twin to dispatch.
    Every element marked unrunnable is reported once in :attr:`Round.unrunnable`. An
    outcome is a ``Result``, a :class:`Failed` or a :class:`NotRun`; a run whose only
    remaining jobs are ``NotRun`` is :attr:`done`, lists them in :attr:`not_run` and is
    incomplete, not failed.

    The runner is not thread-safe: every call is made from the driver's thread.

    Parameters
    ----------
    task : Task
        The workflow task to expand
    store : ResultStore
        Where the results of the jobs are kept
    on_error : "raise_at_end" | "fail_fast"
        The mode of the driver, which reads :attr:`failed` to decide whether to stop
    rerun : bool
        Whether to force the recomputation of the results of the workflow's jobs; the
        outer job runs with it and the inner jobs with it if ``propagate_rerun``
    propagate_rerun : bool
        Whether ``rerun`` reaches the inner jobs
    lookup_before_dispatch : bool
        Whether to look each job without a success record up in the store (``lookup``)
        before handing it out, so that a driver that does not run jobs through
        :meth:`Job.run` is given only jobs with no acceptable result
    submitter : Submitter, optional
        The submitter the jobs are created for (a job reads its audit,
        cache root and store from it). Without it a ``debug`` submitter over ``store``
        is created
    job : Job, optional
        The workflow job that the runner expands, whose :meth:`result` it reads
    own_job : bool
        Whether the runner leases, checks and commits ``job`` (the default); False
        if the caller holds its lease and commits it, as :meth:`Job.run` does
    max_advances : int
        The most rounds each loop adds during one call of :meth:`ready`
        (default `pydra.engine.loop.MAX_ADVANCES`)
    """

    def __init__(
        self,
        task: "Task",
        store: "ResultStore",
        *,
        on_error: OnError,
        rerun: bool = False,
        propagate_rerun: bool = True,
        lookup_before_dispatch: bool = False,
        submitter: "Submitter | None" = None,
        job: "Job | None" = None,
        own_job: bool = True,
        max_advances: int = MAX_ADVANCES,
    ):
        if max_advances < 1:
            raise ValueError(f"max_advances must be at least 1 (got {max_advances})")
        self.max_advances = max_advances
        self.task = task
        self.store = store
        self.on_error = on_error
        self.rerun = rerun
        self.propagate_rerun = propagate_rerun
        self.lookup_before_dispatch = lookup_before_dispatch
        if submitter is None:
            from pydra.engine.submitter import Submitter

            submitter = Submitter(worker="debug", store=store, telemetry=False)
        self.submitter = submitter
        self.job = job
        # the jobs handed out or completed by the runner, never considered again
        self._handed: set[Job] = TrackedSet()
        # per graph, the version of its node order and how many nodes lead done
        self._done_prefix: dict[int, tuple[int, int]] = {}
        # the jobs dispatched whose outcome has not been reported
        self._in_flight: set[Job] = set()
        # the released jobs read from the store without a result to serve
        self._checked: set[Job] = TrackedSet()
        self._not_run: dict[Job, NotRun] = {}
        # the jobs completed by the runner and the elements marked unrunnable, not yet
        # reported by ``ready``
        self._settled: list[Settled] = []
        # keyed by node label, never by ``id(node)``: a loop releases nodes, whose ids
        # may then be reused
        self._reported_unrunnable: set[tuple[str, ty.Any]] = set()
        # the loops that ended, not yet reported by ``ready``
        self._closed_loops: list[LoopClosed] = []
        # the loop rounds to release once ``ready`` has collected their records
        self._to_release: list[tuple[_Frame, NodeExecution]] = []
        self._reported_absent_nodes: set[str] = set()
        # the same-slot table (`Job.slot`): the job handed out for each slot until its
        # outcome is reported, the twins held behind it, and the outcome once reported
        self._first: dict[tuple[str, str], Job] = {}
        self._twins: dict[tuple[str, str], list[Job]] = defaultdict(list)
        self._waiting_twins: set[Job] = set()
        self._finished: dict[tuple[str, str], Outcome] = {}
        # whether the last ``ready`` found nothing to do and nothing awaits an outcome
        self._quiescent = False
        # releases of workflow leases run off the driver's thread (`release_off_thread`)
        self._release_pool: concurrent.futures.ThreadPoolExecutor | None = None
        # store reads off the driver's thread (`read_off_thread`), by job
        self._read_pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._read_notify: "ty.Callable[[], None] | None" = None
        self._reading: "dict[Job, concurrent.futures.Future]" = TrackedDict()
        self._releases: list[concurrent.futures.Future] = []
        self._failed = False
        self._first_error: BaseException | None = None
        self._root_error: BaseException | None = None
        self._root = _Frame(job, None, (), owned=job is not None and own_job)
        self._frames: list[_Frame] = [self._root]
        self._all_entries: list[JobErrorEntry] = []
        # the frames not finished, pruned once per pass of ``ready``
        self._open: list[_Frame] = [self._root]
        # the frames waiting to retry their lease
        self._waiting: set[_Frame] = set()
        # the frame each job belongs to, and the frame of each workflow job
        self._frame_of: dict[Job, _Frame] = {}
        self._child: dict[Job, _Frame] = {}
        if self._root.owned:
            job.rerun = rerun
            try:
                self._prepare(self._root)
            except Exception as exc:
                self._root.state = "finished"
                self._root_error = exc
                self._fail_root(self._root, exc)
        else:
            self._expand(self._root, task)

    @property
    def workflow(self) -> "Workflow | None":
        return self._root.workflow

    @property
    def exec_graph(self) -> "DiGraph[NodeExecution] | None":
        return self._root.graph

    @property
    def _errors(self) -> list[str]:
        return self._root.errors

    @property
    def _entries(self) -> "list[JobErrorEntry]":
        return self._root.entries

    @property
    def _inner_rerun(self) -> bool:
        return self.rerun and self.propagate_rerun

    # Workflow jobs

    def _prepare(self, frame: _Frame) -> None:
        """Run the ``pre_run`` hook of a workflow job and make its lease"""
        job = frame.job
        job.hooks.pre_run(job)
        frame.lease = job._acquire()

    def _expand(self, frame: _Frame, task: "Task") -> None:
        frame.workflow = task.construct()
        linked = frame.job is not None and self.store.links_results
        frame.graph = frame.workflow.execution_graph(
            submitter=self.submitter,
            path=frame.path,
            elements=frame.elements,
            cache_dir=frame.job.cache_dir if linked else None,
        )
        frame.state = "expanding"
        spec = task._loop
        if spec is not None:  # a loop: its graph holds r0, and grows (`advance`)
            frame.loop = LoopState(spec, frame.graph.node("r0"))
        if frame.job is not None:
            frame.job.return_values = {
                "workflow": frame.workflow,
                "exec_graph": frame.graph,
            }
            if frame.loop is not None:
                frame.job.return_values["loop"] = frame.loop
        self._collect_resolution_errors(frame)

    def _enter(self, job: Job, parent: _Frame) -> None:
        """Start the handling of a released workflow job, once"""
        if job in self._child or job in self._handed:
            return
        job.rerun = self._inner_rerun
        checked = False
        if job.deferred:
            pass  # never served whole: expanded, each node looked up under its own key
        elif not job.rerun and self.store.finds:
            # RFC 0002 section 3.1: the store check by ``find(job)``, before the lease;
            # an unreadable store is checked again under the lease
            found, _ = find_before_dispatch(self.store, job, lookup=True)
            if found is not None:
                checked = True
                # a workflow job's skip is ``frame.checked``, set below
                result = job.accept_found(found)
                if result is not None:
                    self._settle_stored(job, result, "workflow-stored")
                    return
        elif not job.rerun and self._read_succeeded([job]) == []:
            # stored with a success record: complete without a lease
            self._settled.append(Settled(job, "workflow-stored", job._cached_result))
            return
        if job.state_key is not None:  # an element of a partial node, by its key
            label = f"{job.name}[{key_text(job.state_key)}]"
        elif job.state_index is not None:
            label = f"{job.name}[{job.state_index}]"
        else:
            label = job.name
        frame = _Frame(job, parent, parent.path + (label,), owned=True)
        self._child[job] = frame
        self._frames.append(frame)
        self._open.append(frame)
        try:
            self._prepare(frame)
        except Exception as exc:  # a hook or the store refused: an entry, not a raise
            self._fail(frame, exc, "run")
            return
        # a lease that excludes other takers (de-duplicating, resumable or a rerun) may
        # have been held by a process that published the job since the lookup: look again
        # under it (RFC 0003 section 5.3)
        frame.checked = checked and not frame.lease.exclusive

    def _try_lease(self, frame: _Frame) -> None:
        now = time.monotonic()
        if frame.retry_at is not None and now < frame.retry_at:
            return
        try:
            delay = frame.lease.try_take()
        except Exception as exc:  # LeaseTimeout, StorageUnsupported
            self._fail(frame, exc, "lease")
            return
        if delay is not None:
            frame.retry_at = now + delay
            self._waiting.add(frame)
            frame.checked = False  # another process may publish it meanwhile
            return
        job = frame.job
        rerun = self.rerun if frame.parent is None else job.rerun
        if not rerun and not frame.checked and not job.deferred:
            try:
                result = self._stored_workflow(job)
            except Exception as exc:
                self._fail(frame, exc, "run")
                return
            if result is not None and not result.errored:
                job._cached_result = result
                job._held = result
                self._release_lease(frame)
                self._succeeded(frame)
                self._settled.append(Settled(job, "workflow-stored", result))
                return
        if frame.parent is not None or job.attempt is None:
            # the outer job has its attempt from its creation (`Submitter.__call__`); a
            # job that can resume keeps its stable work directory under a fresh attempt
            job.attempt = uuid4().hex
            self.store.note_attempt(job)
        try:
            frame.result = job._start_workflow(frame.lease)
            self._expand(frame, job.task)
        except Exception as exc:
            self._finish(frame, exc)

    def _stored_workflow(self, job: Job) -> "Result | None":
        """The stored result of a workflow job under its lease: through ``find`` when the
        store has it (a `Verify` marks the job, which is then expanded; RFC 0003 section 13
        item 6), otherwise what ``job.result()`` reads"""
        if not self.store.finds:
            return job.result(by_link=False)
        return job.accept_found(self.store.find(job), errored=True)

    def _release_lease(self, frame: _Frame) -> None:
        lease, frame.lease = frame.lease, None
        if lease is not None:
            if self._release_pool is not None:
                self._releases.append(
                    self._release_pool.submit(lease.__exit__, None, None, None)
                )
            else:
                lease.__exit__(None, None, None)
        for other in self._waiting:  # a lease waited for here may be free now
            other.retry_at = None
        self._waiting.clear()

    def release_off_thread(self) -> None:
        """Release workflow leases on a helper thread from here on, so that a release the
        storage refuses for a while (``RELEASE_PATIENCE``) does not block the driver's
        event loop. The driver then awaits :meth:`released` once it has called
        :meth:`close`."""
        if self._release_pool is None:
            self._release_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="pydra-lease-release"
            )

    async def released(self) -> None:
        """Wait, without blocking the event loop, until every lease release begun on the
        helper thread has ended; later releases happen in the calling thread"""
        pool, self._release_pool = self._release_pool, None
        pending, self._releases = self._releases, []
        try:
            for future in pending:
                try:
                    await asyncio.wrap_future(future)
                except Exception as exc:
                    logger.warning("A workflow lease could not be released: %s", exc)
        finally:  # interrupted meanwhile: the rest are waited for here
            concurrent.futures.wait(pending)
            if pool is not None:
                pool.shutdown(wait=False)

    def _succeeded(self, frame: _Frame) -> None:
        frame.state = "finished"
        frame.job._awaiting_run = False

    def _fail(self, frame: _Frame, exc: BaseException, phase: str) -> None:
        """Record the error of a workflow job that stops it (never raised) and release
        its lease; its readers become unrunnable"""
        job = frame.job
        frame.state = "finished"
        job._errored = True
        job._awaiting_run = False
        self._release_lease(frame)
        owner = frame.parent or frame
        self._failed = True
        if self._first_error is None:
            self._first_error = exc
        owner.errors.append(job_error(job, exc))
        self._record(owner, job_entry(job, exc, phase=phase))

    def _finish(self, frame: _Frame, error: BaseException | None = None) -> None:
        """Commit the result of a workflow job whose nodes are done (or that failed
        while expanding)"""
        job = frame.job
        # an element released in this pass of ``ready`` may have failed to resolve
        self._collect_resolution_errors(frame)
        if error is None and not frame.errors and not self._nodes_done(frame):
            frame.state = "finished"  # interrupted: nothing is built or stored
            self._release_lease(frame)
            return
        self._link_sealed(frame)
        if error is None and frame.errors:
            from pydra.engine.submitter import workflow_error

            error = workflow_error(job, frame.errors, frame.entries)
        try:
            error = job._finish_workflow(frame.lease, frame.result, error)
        except LeaseLost as exc:
            self._fail(frame, exc, "commit")
            return
        except Exception as exc:
            self._fail(frame, exc, "run")
            return
        if error is None:
            job._held = frame.result
            self._release_lease(frame)
            job._complete_workflow(frame.result)
            # as published: under a store with work directories, read from its entry
            job._held = job._cached_result
            forget_outcome(self.store, job)
            self._succeeded(frame)
        elif frame.parent is None:
            frame.state = "finished"
            self._release_lease(frame)
            if not frame.errors:  # the workflow itself could not be built
                self._root_error = error
                self._fail_root(frame, error)
        else:
            self._fail(frame, error, "nodes" if frame.errors else "run")

    def _link_sealed(self, frame: _Frame) -> None:
        """Make the links of the elements of partial nodes, whose state index was not
        known when their jobs were released"""
        if frame.graph is None or known_lost(frame.lease):
            return
        for node in frame.graph.nodes:
            if not node.is_partial or node._tasks is None:
                continue
            for job in node._tasks.values():
                if job is None or job.cache_dir_ref is not None:
                    continue
                if job._checksum is None:  # it could not be computed (see `_keyed`)
                    continue
                job.cache_dir_ref = node._cache_dir_ref(job.state_index, job.state_key)
                if job._propagated_absent is None:
                    job.create_cache_dir_ref()
                    job.link_result(job._held or job._cached_result)

    def _fail_root(self, frame: _Frame, exc: BaseException) -> None:
        self._failed = True
        if self._first_error is None:
            self._first_error = exc
        frame.errors.append(job_error(frame.job, exc))
        self._record(frame, job_entry(frame.job, exc))

    def _settle_frames(self) -> None:
        self._open = [f for f in self._open if f.state != "finished"]
        for frame in reversed(list(self._open)):
            if frame.state == "expanding" and frame.loop is not None:
                advance(self, frame)
            if frame.state == "expanding" and frame.owned and self._nodes_done(frame):
                self._finish(frame)

    def _release_node(self, frame: _Frame, ex: NodeExecution) -> None:
        """Drop a done node of a loop's graph that no node still to run reads: from the
        graph and the workflow, with its jobs, their entries in the runner's tables and
        the frame of a workflow job, so the runner holds a loop's two newest rounds
        only. Its predecessors must have been released before it."""
        graph = frame.graph
        graph.remove_nodes(ex)
        graph.remove_nodes_connections(ex)
        frame.workflow._nodes.pop(ex.name, None)
        self._forget_reported(ex)
        for job in (ex._tasks or {}).values():
            if job is not None:
                self._release_job(job)
        # its lazy inputs hold the node before it, and so on back to the first round
        ex.node._task = None
        ex._tasks = None

    def _forget_reported(self, node: NodeExecution) -> None:
        """Drop the reported records of a released node, which is never read again"""
        label = node_label(node)
        self._reported_absent_nodes.discard(label)
        for index in node.unrunnable:
            self._reported_unrunnable.discard((label, index))

    def _release_job(self, job: Job) -> None:
        """Forget a job of a released node, and the frame it has if a workflow job"""
        self._handed.discard(job)
        self._in_flight.discard(job)
        self._checked.discard(job)
        self._waiting_twins.discard(job)
        self._not_run.pop(job, None)
        self._frame_of.pop(job, None)
        slot = job.slot
        if slot not in self._first and not self._twins.get(slot):
            self._finished.pop(slot, None)
        child = self._child.pop(job, None)
        if child is not None:
            if child.graph is not None:
                for node in child.graph.nodes:
                    self._forget_reported(node)
                    for inner in (node._tasks or {}).values():
                        if inner is not None:
                            self._release_job(inner)
            if child in self._frames:
                self._frames.remove(child)
            if child in self._open:
                self._open.remove(child)
            self._waiting.discard(child)
            if child.graph is not None:
                self._done_prefix.pop(id(child.graph), None)

    def _close_loop(self, frame: _Frame, stopped: str) -> None:
        """End a frame's loop, to be reported once in :attr:`Round.loops`"""
        frame.loop.stopped = stopped
        self._closed_loops.append(
            LoopClosed(loop_label(frame), frame.loop.ran, stopped, frame.elements)
        )

    def _fail_loop(self, frame: _Frame, exc: BaseException) -> None:
        """Fail a loop whose ``until`` could not be read: its job, or the run when the
        loop is the runner's own task and the runner does not own its job"""
        self._close_loop(frame, "error")
        if frame.owned:
            self._finish(frame, exc)
            return
        self._failed = True
        if self._first_error is None:
            self._first_error = exc
        label = loop_label(frame)
        frame.errors.append(f"Loop {label!r} errored: {exc}")
        self._record(frame, error_entry(label, None, exc, path=frame.elements))

    def _name_stopped(self, frame: _Frame) -> None:
        """Add an entry, naming the failure that stopped the workflow, for each element
        of its nodes that was handed out and has not completed. An element that
        completed has its own outcome, and one never handed out (blocked behind an
        unfinished element, or released but held back by the ``ready`` limit) is not
        an entry: the driver reports it as unrunnable."""
        cause = frame.entries[0] if frame.entries else None
        if cause is None:
            return
        who = element_label(cause.job_name, cause.state_index, cause.state_key)
        first = cause.message.strip().splitlines()[0] if cause.message.strip() else ""
        for node in frame.graph.nodes:
            node.update_status()
            unfinished = [
                *node.queued.items(),
                *((i, job) for i, (job, _) in node.running.items()),
            ]
            for index, job in unfinished:
                if job not in self._handed and job not in self._child:
                    continue
                if job in self._not_run or job in self._waiting_twins:
                    continue  # it has its outcome, or was never dispatched
                self._record(
                    frame,
                    JobErrorEntry(
                        job_name=node.name,
                        state_index=None if node.is_partial else index,
                        state_key=index if node.is_partial else None,
                        exception_type=None,
                        message=f"stopped by {who}: {first}",
                        traceback="",
                        phase="stopped",
                        path=node.elements,
                    ),
                )

    def close(self) -> None:
        """Release what the runner holds: a workflow job with errors of its own is
        committed as errored, any other that is not finished gives up its lease and
        stores nothing (its unfinished nodes did not run, so no result is built).
        Idempotent; a driver calls it however the run ends"""
        pool, self._read_pool = self._read_pool, None
        if pool is not None:  # reads not taken up are dropped with their jobs
            pool.shutdown(wait=False, cancel_futures=True)
        self._collect_resolution_errors()
        for frame in reversed(list(self._frames)):
            if frame.state == "finished" or not frame.owned:
                continue
            if frame.state == "expanding" and frame.errors:
                self._name_stopped(frame)
                self._finish(frame)
            else:
                frame.state = "finished"
                self._release_lease(frame)

    # Rounds

    def _collect_resolution_errors(self, frame: _Frame | None = None) -> None:
        for fr in [frame] if frame is not None else list(self._open):
            if fr.graph is None:
                continue
            for node in fr.graph.nodes:
                records: list[JobErrorEntry] = []
                fr.errors.extend(node.pop_resolution_errors(records))
                for record in records:
                    self._record(fr, attrs.evolve(record, path=node.elements))
                if records:
                    self._failed = True

    def _runnable(self) -> list[Job]:
        leaves: list[Job] = []
        i = 0
        while i < len(self._open):  # frames made meanwhile are visited too
            frame = self._open[i]
            i += 1
            if frame.state == "leasing":
                self._try_lease(frame)
            if frame.state != "expanding":
                continue
            window = self._window(frame.graph, self._done_upto(frame.graph))
            jobs = [j for node in window for j in node.get_runnable_tasks(frame.graph)]
            for node in window:  # a node's absent elements are made as it releases
                for job in node.pop_absent():
                    self._handed.add(job)
                    self._frame_of[job] = frame
                    how = "gated" if job._gated else "absent"
                    self._settled.append(Settled(job, how, job._held))
            for job in jobs:
                if job in self._handed or not self._keyed(job, frame):
                    continue
                if not known_lost(frame.lease):  # else its slot is another's
                    job.create_cache_dir_ref()
                if is_workflow(job.task):
                    self._enter(job, frame)
                else:
                    self._frame_of[job] = frame
                    leaves.append(job)
        return leaves

    def _keyed(self, job: Job, frame: _Frame) -> bool:
        """Compute the checksum of a released job inside the per-job error handling (RFC
        0004 section 4.3): one that cannot be computed (a version command, a reference
        under ``resolve_images="require"`` or an input value raised) is recorded as the
        job's error, phase ``"keying"``, its readers become unrunnable and the rest of
        the run continues under ``on_error``"""
        try:
            job.checksum
        except Exception as exc:
            job._errored = True
            job._awaiting_run = False
            self._handed.add(job)
            self._failed = True
            if self._first_error is None:
                self._first_error = exc
            frame.errors.append(job_error(job, exc))
            self._record(frame, job_entry(job, exc, phase="keying"))
            return False
        return True

    def _progress(self) -> int:
        """The count of changes to the state a pass of :meth:`ready` reads: the jobs
        handed out, read off the thread or checked, the frames' states, the loops' rounds,
        the nodes' tables and modes, and a partial node's blocks, groups and seal
        (`~pydra.engine.progress.changed`). ``ready`` repeats its pass until a pass hands
        out a job or leaves the count unchanged."""
        return changes()

    def _nodes_done(self, frame: _Frame) -> bool:
        """Whether every node of ``frame`` is done and, for a loop, no round is to be added"""
        graph = frame.graph
        return self._done_upto(graph) == len(graph.sorted_nodes) and (
            frame.loop is None or frame.loop.stopped is not None
        )

    def _done_upto(self, graph: "DiGraph[NodeExecution]") -> int:
        """The number of leading nodes of ``graph`` (in node order) that are done"""
        nodes = graph.sorted_nodes
        version, i = self._done_prefix.get(id(graph), (None, 0))
        if version != graph.sort_version:  # nodes were added or removed
            i = 0
        while i < len(nodes) and nodes[i].done:
            i += 1
        self._done_prefix[id(graph)] = (graph.sort_version, i)
        return i

    @staticmethod
    def _window(
        graph: "DiGraph[NodeExecution]", start: int = 0
    ) -> list["NodeExecution"]:
        """The nodes a pass of :meth:`ready` can change, in node order: from ``start``, the
        nodes not done up to the first whose predecessors include a node not started"""
        window: list[NodeExecution] = []
        not_started = set()
        for node in graph.sorted_nodes[start:]:
            if node.done:
                continue
            if not_started.intersection(graph.predecessors[node.name]):
                break
            if not node.started:
                not_started.add(node)
            window.append(node)
        return window

    @staticmethod
    def _runnable_jobs(graph: "DiGraph[NodeExecution]", start: int = 0) -> list[Job]:
        """The jobs of all the nodes that are released, in node order, from ``start``"""
        jobs: list[Job] = []
        for node in GraphRunner._window(graph, start):
            jobs.extend(node.get_runnable_tasks(graph))
        return jobs

    def _retry_after(self) -> float | None:
        now = time.monotonic()
        waits = [
            max(0.0, (f.retry_at if f.retry_at is not None else now) - now)
            for f in self._open
            if f.state == "leasing"
        ]
        return min(waits) if waits else None

    def ready(self, limit: int | None = None) -> Round:
        """Release the jobs whose upstream jobs have completed

        Each released element is taken through the store (a success record, then
        ``lookup`` when ``lookup_before_dispatch``) and the same-checksum table: a twin of
        a job whose outcome is known is settled at once, a twin of a job handed out and
        not yet reported is held and settled when that job's outcome is reported, and the
        rest are handed out, each once, with a fresh ``job.attempt``.

        Parameters
        ----------
        limit : int, optional
            The most jobs this call hands out, taken by whole node groups: groups are handed
            out in node order while they fit and only the group that crosses the limit is
            sliced. None for every ready job.

        Returns
        -------
        Round
            The jobs to dispatch, the jobs the runner completed itself, the elements newly
            marked unrunnable, the loops that ended, and the seconds until a waiting
            workflow lease is tried again. Each loop adds at most ``max_advances`` rounds
            per call, so a loop replayed from the store returns to its driver between
            them; the rounds a loop no longer needs are released at the end of the call
        """
        for frame in self._frames:
            if frame.loop is not None:
                frame.loop.advanced = 0
        while True:
            before = self._progress()
            self._settle_frames()
            candidates = [
                j
                for j in self._runnable()
                if j not in self._handed and j not in self._reading
            ]
            candidates = self._serve(candidates)
            if candidates or self._progress() == before:
                break
        # grouped by node, in node order; the sort is stable, so elements keep their order
        candidates.sort(key=lambda j: (j.workflow_path, j.name))
        dispatch: list[Job] = []
        held_back = 0
        for job in candidates:
            first = self._first.get(job.slot)
            if first is not None and first is not job:
                # a twin of a job handed out whose outcome is not reported: held
                self._handed.add(job)
                self._waiting_twins.add(job)
                self._twins[job.slot].append(job)
                continue
            if limit is not None and len(dispatch) >= limit:
                held_back += 1  # released, handed out by a later call
                continue
            self._first[job.slot] = job
            dispatch.append(job)
        if held_back and limit:
            logger.info(
                "Reducing number of tasks to run concurrently from %d to %d",
                len(dispatch) + held_back,
                limit,
            )
        for job in dispatch:
            self._handed.add(job)
            self._in_flight.add(job)
            job.rerun = self._inner_rerun
            job.attempt = uuid4().hex
            self.store.note_attempt(job)
        self._collect_resolution_errors()
        settled, self._settled = self._settled, []
        loops, self._closed_loops = self._closed_loops, []
        unrunnable = self._new_unrunnable()
        absent_nodes = self._new_absent_nodes()
        # released only now: a round's records, its child frames' included, are collected
        # above even when the round was superseded within this call
        releases, self._to_release = self._to_release, []
        for frame, node in releases:
            self._release_node(frame, node)
        retry_after = self._retry_after()
        self._quiescent = (
            not (dispatch or settled or unrunnable or absent_nodes or loops)
            and retry_after is None
            and not self._in_flight
            and not self._reading
        )
        return Round(
            dispatch=dispatch,
            settled=settled,
            unrunnable=unrunnable,
            absent_nodes=absent_nodes,
            loops=loops,
            retry_after=retry_after,
        )

    def _serve(self, jobs: list[Job]) -> list[Job]:
        """Settle the released jobs the store holds and the twins of jobs whose outcome is
        known; return the others, and the jobs whose read off the thread has ended without a
        result to serve"""
        read = self._harvest()
        if jobs and not self._inner_rerun:
            jobs = self._read_store(jobs)
        jobs = read + jobs
        rest = []
        for job in jobs:
            outcome = self._finished.get(job.slot)
            if outcome is None:
                rest.append(job)
            else:
                self._handed.add(job)
                self._share(job, outcome)
        return rest

    def _read_store(self, jobs: list[Job]) -> list[Job]:
        """Settle as ``stored`` the jobs whose slots carry a success record, and, under
        ``lookup_before_dispatch``, those the store's ``lookup`` returns an acceptable
        result for; return the others. A store that `finds` (`PortableStore`) is asked
        that instead (RFC 0002 section 3.1): a `Hit` is settled, a `Verify` is dispatched
        with ``job.verify`` set, a `Miss` is dispatched. Without
        ``lookup_before_dispatch`` a job whose own address holds no entry (`present`)
        costs one existence check and is dispatched. A job read once without a result is
        not read again while the ``ready`` limit holds it back."""
        rest = []
        for job in jobs:
            if (
                job in self._checked
            ):  # read, nothing to serve: handed out when there is room
                rest.append(job)
                continue
            if self.store.finds and self._read_pool is not None:
                # a hit reads and verifies every member: off the driver's thread
                if not self.lookup_before_dispatch and not self.store.present(job):
                    self._checked.add(job)
                    rest.append(job)
                    continue
                future = self._read_pool.submit(
                    find_before_dispatch, self.store, job, True
                )
                self._reading[job] = future
                if self._read_notify is not None:
                    future.add_done_callback(self._notify_read)
                continue
            if self.store.finds:
                found, complete = find_before_dispatch(
                    self.store, job, self.lookup_before_dispatch
                )
                result = job.accept_found(found, complete=complete)
            else:
                result = self.store.read_succeeded(job.checksum, job.context, job.task)
                if result is None and self.lookup_before_dispatch:
                    result = self._lookup(job)
            if result is None:
                self._checked.add(job)
                rest.append(job)
                continue
            self._settle_stored(job, result)
        return rest

    def _settle_stored(
        self,
        job: Job,
        result: "Result",
        how: ty.Literal["stored", "workflow-stored"] = "stored",
    ) -> None:
        """Settle ``job`` with ``result``, read from the store, as ``how``"""
        self._serve_stored(job, result)
        self._handed.add(job)
        self._settled.append(Settled(job, how, result))

    @staticmethod
    def _serve_stored(job: Job, result: "Result") -> None:
        """Complete ``job`` with ``result``, read from the store: it takes no lease and is
        not dispatched"""
        job.hooks.pre_run(job)
        job._cached_result = result
        job._awaiting_run = False
        job.link_result(result)

    def _harvest(self) -> list[Job]:
        """Settle the jobs whose read off the thread found a result to serve; return those
        whose read found none (a `Verify` marks the job), to be handed out"""
        rest = []
        for job, future in list(self._reading.items()):
            if not future.done():
                continue
            del self._reading[job]
            found, complete = future.result()
            result = job.accept_found(found, complete=complete)
            if result is None:
                self._checked.add(job)  # not read again if a cap holds it back
                rest.append(job)
            else:
                self._settle_stored(job, result)
        return rest

    def read_off_thread(
        self, notify: "ty.Callable[[], None] | None" = None, readers: int | None = None
    ) -> None:
        """Read the entries a store's ``find`` serves on helper threads from here on: a hit
        reads and verifies every member, which on shared storage takes long enough to hold
        an event loop. A job whose own address holds an entry is not handed out until its
        read ends; ``notify`` is called (from the helper thread) as each ends, and the
        next :meth:`ready` settles it or hands it out. :attr:`reading` counts the reads
        not yet taken up. ``readers`` is how many reads run at once (default
        `STORE_READERS`)."""
        readers = STORE_READERS if readers is None else readers
        if self._read_pool is None:
            self._read_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=readers, thread_name_prefix="pydra-store-read"
            )
        self._read_notify = notify

    def _notify_read(self, _future: concurrent.futures.Future) -> None:
        notify = self._read_notify
        if notify is None:
            return
        try:
            notify()
        except RuntimeError:  # the driver's loop has closed: nobody waits for it
            pass

    @property
    def reading(self) -> int:
        """The store reads begun off the thread whose jobs are not yet settled or handed
        out (see :meth:`read_off_thread`)"""
        return len(self._reading)

    def _lookup(self, job: Job) -> "Result | None":
        try:
            result = self.store.lookup(job.checksum, job.context, task=job.task)
        except Exception as exc:  # unreadable: dispatched, as a job without a record
            logger.debug("Looking up %s before dispatch: %s", job.checksum, exc)
            return None
        if result is None or result.errored:
            return None
        return result

    def _share(self, job: Job, outcome: Outcome) -> None:
        """Complete a twin with the outcome of the job of its checksum that was handed
        out. A failure is recorded once, for that job; the twin is errored with it."""
        job._awaiting_run = False
        if isinstance(outcome, Failed):
            job._errored = True
            result = job.result()
        else:
            result = outcome
            job._held = outcome
            job.link_result(outcome)
            if outcome is not None and outcome.errored:
                job._errored = True
        self._settled.append(Settled(job, "shared", result))

    def _new_unrunnable(self) -> list[Unrunnable]:
        """The elements marked unrunnable that have not been reported yet"""
        found = []
        for frame in self._frames:
            if frame.graph is None:
                continue
            for node in frame.graph.nodes:
                label = node_label(node)
                for index, upstream in list(node.unrunnable.items()):
                    key = (label, index)
                    if key in self._reported_unrunnable:
                        continue
                    self._reported_unrunnable.add(key)
                    found.append(
                        Unrunnable(
                            node=node_label(node),
                            index=index,
                            upstream=[node_label(p) for p in upstream],
                            path=node.elements,
                        )
                    )
        return found

    def _new_absent_nodes(self) -> list[AbsentNode]:
        """The nodes found absent as a whole that have not been reported yet"""
        found = []
        for frame in self._frames:
            if frame.graph is None:
                continue
            for node in frame.graph.sorted_nodes:
                label = node_label(node)
                if node.absent is None or label in self._reported_absent_nodes:
                    continue
                self._reported_absent_nodes.add(label)
                inherits = None
                if node.absent_inherits is not None:
                    inherits = node_label(frame.graph.node(node.absent_inherits))
                found.append(
                    AbsentNode(node_label(node), node.absent, inherits, node.elements)
                )
        return found

    def _read_succeeded(self, jobs: list[Job]) -> list[Job]:
        dispatch = self._read_succeeded_jobs(self.store, jobs)
        self._handed.update(j for j in jobs if j not in dispatch)
        return dispatch

    @staticmethod
    def _read_succeeded_jobs(store: "ResultStore", jobs: list[Job]) -> list[Job]:
        """Complete, without their leases, the jobs whose slots carry a success record (one existence
        check each, `PickleStore.read_succeeded`), and return the others, to be dispatched under
        their leases: a job without a record, or whose result the store's ``lookup`` does not
        return, returns errored or returns from another context. A store without records
        dispatches every job.
        """
        dispatch = []
        for job in jobs:
            result = store.read_succeeded(job.checksum, job.context, job.task)
            if result is None:
                dispatch.append(job)
                continue
            GraphRunner._serve_stored(job, result)
        return dispatch

    def complete(self, job: Job, outcome: Outcome) -> None:
        """Record the outcome of a job that was handed out

        Parameters
        ----------
        job : Job
            A job from :meth:`ready`
        outcome : Result | Committed | Failed | NotRun
            What came of running it. A :class:`Failed` is recorded as the job's error and
            the elements that read the job become unrunnable. A ``Result`` is held on the
            job as given (whatever attributes it carries stay on it), so readers use it
            without a store read; an errored one is a failure of the run. A ``Committed``
            becomes ``job.committed``, and the result it names is read through the store
            and held as a ``Result`` is. A
            :class:`NotRun` leaves the job pending, its readers blocked and no error
            recorded, until :meth:`retry`. The twins held behind the job take a
            ``Result``, ``Committed`` or ``Failed`` as theirs. None when the worker
            returned no result.
        """
        self._in_flight.discard(job)
        self._quiescent = False
        if isinstance(outcome, NotRun):
            self._not_run[job] = outcome
            return
        outcome = _held_outcome(job, outcome)
        job._awaiting_run = False
        frame = self._frame_of.get(job, self._root)
        if isinstance(outcome, Failed):
            exc = outcome.error
            job._errored = True
            self._failed = True
            if self._first_error is None:
                self._first_error = exc
            self._record_failure(frame, job, exc)
        else:
            job._held = outcome
            if outcome is not None and outcome.committed is not None:
                # a reader in this process or one the job is sent to reads by it
                job.committed = outcome.committed
            if outcome is not None and outcome.errored:
                exc = result_error(job, outcome)
                job._errored = True
                self._failed = True
                self._record_failure(frame, job, exc)
            else:
                forget_outcome(self.store, job)
                job.link_result(outcome)
        if self._first.get(job.slot) is job:
            del self._first[job.slot]
            self._finished[job.slot] = outcome
            for twin in self._twins.pop(job.slot, ()):
                self._waiting_twins.discard(twin)
                self._share(twin, outcome)
        self._collect_resolution_errors()

    def _record_failure(self, frame: "_Frame", job: Job, exc: BaseException) -> None:
        """Describe and record a job's failure; an exception doing so has ``exc`` as its
        cause"""
        try:
            frame.errors.append(job_error(job, exc))
            self._record(frame, job_entry(job, exc, reported=True))
        except Exception as record_exc:
            if record_exc.__cause__ is None:
                raise record_exc from exc
            raise

    def retry(self, job: Job) -> None:
        """Hand a job reported :class:`NotRun` out again at the next :meth:`ready`, with
        a new attempt

        Raises
        ------
        ValueError
            The job's last outcome was not ``NotRun``
        """
        if job not in self._not_run:
            raise ValueError(
                f"Job {job.name!r} was not reported NotRun, so it is not handed out again"
            )
        del self._not_run[job]
        self._handed.discard(job)
        job.looked_up = False  # its lookup before dispatch is stale: look again
        self._quiescent = False
        frame = self._frame_of.get(job)
        if (
            frame is not None and frame.graph is not None
        ):  # its node may be done no more
            self._done_prefix.pop(id(frame.graph), None)

    @property
    def not_run(self) -> list[tuple[Job, NotRun]]:
        """The jobs whose last outcome is :class:`NotRun`, with it"""
        return list(self._not_run.items())

    def upstream(self, job: Job) -> dict[str, list[tuple[Job, ty.Any]]]:
        """For each input of a job read from upstream nodes, the upstream jobs it was
        resolved from and their indices: the state index of an element of a static node,
        the ``state_key`` of an element of a partial node. The index is None for an
        upstream node without a state and for an input that reads the upstream whole
        (combined, or the sequence a splitter splits over).

        It is valid from the job's hand-out until its outcome is reported: a loop
        releases its older rounds (RFC 0002 section 2.3(d)).

        Parameters
        ----------
        job : Job
            A leaf job handed out by :meth:`ready`

        Raises
        ------
        LookupError
            The runner no longer holds the job
        """
        frame = self._frame_of.get(job)
        if frame is None:
            frame = self._child[job].parent if job in self._child else self._root
        try:
            node: NodeExecution = frame.graph.node(job.name)
        except KeyError:
            node = None
        if node is None or not any(j is job for j in (node._tasks or {}).values()):
            raise LookupError(
                f"Job {job.name!r} (path {'/'.join(job.workflow_path) or '-'}) is no "
                "longer held by the runner: upstream() is valid from a job's hand-out "
                "until its outcome is reported, and a loop releases its older rounds"
            )
        if node.is_partial:
            index = job.state_key
            split, inputs_ind = (
                node._partial.vals[index],
                node._partial.inputs_ind[index],
            )
            inner = node._partial.inner_reads(index)
        else:
            index = job.state_index
            split = node.state.states_val[index] if index is not None else {}
            inputs_ind = node.state.inputs_ind[index] if index is not None else {}
            inner = {}
        found: dict[str, list[tuple[Job, ty.Any]]] = {}
        for name, value in node.node.lazy_inputs:
            if not isinstance(value, LazyOutField):
                continue
            up: NodeExecution = frame.graph.node(value._node.name)
            state_key = f"{node.name}.{name}"
            if state_key in inner:  # split per upstream element (a partial node)
                indices = up._read_indices(inner[state_key])
            elif state_key in split:  # the sequence the node's splitter splits over
                indices = up._read_indices(None)
            else:
                indices = up._read_indices(inputs_ind.get(state_key))
            whole = isinstance(indices, range) or indices is ALL
            field = node.node.entries[name][0] if name in node.node.entries else name
            found.setdefault(field, []).extend(
                (up.job(i), None if whole else i) for i in up._read_elements(indices)
            )
        return found

    def plan(self, executors: "ty.Mapping[str, ty.Any] | None" = None) -> "Plan":
        """What the run would do now, without running, leasing or writing anything

        No job is released, handed out or settled, no lease is taken and no live node or
        its ``State`` is written, so a planned run ends as an unplanned one. A workflow job
        waiting for its lease is ``waiting``, one not yet tried is ``deferred``. Nodes that
        are done are not listed. A job is formed only from upstream elements the runner has
        accepted, never from one in flight. The store is asked once per node
        (``recorded`` or ``expected_hits``) and the router once per node, with a real job when
        one can be formed.

        Parameters
        ----------
        executors : Mapping[str, Executor], optional
            The executors by the names the router returns, by default the submitter's
            workers. Each is asked where the node's unfinished elements would run
            (``place(jobs)``, None for no answer), carried as :attr:`PlanNode.placement`

        Returns
        -------
        Plan
            One :class:`PlanNode` per node still to do, in release order, nested
            workflows that are expanded by their own nodes
        """
        from pydra.engine.plan import build_plan

        return build_plan(self, executors)

    def stuck(self) -> str | None:
        """A diagnosis of why nothing can progress, or None if the graph is done or a
        workflow job is waiting for its lease"""
        if self.done or any(f.state == "leasing" for f in self._frames):
            return None
        msg = ""
        for frame in self._frames:
            if frame.state == "expanding" and not self._nodes_done(frame):
                msg += self._diagnose(frame)
        return msg or "Nothing can progress, but the run is not done"

    @staticmethod
    def _diagnose(frame: _Frame) -> str:
        wf = frame.workflow
        exec_graph = frame.graph
        not_done = "\n".join(
            (
                f"{n.name}: started={bool(n.started)}, "
                f"blocked={list(n.blocked or ())}, queued={list(n.queued)}"
                + n._blocks_summary()
            )
            for n in exec_graph.nodes
            if not n.done
        )
        msg = (
            "Something has gone wrong when retrieving the predecessor "
            f"results. Not able to get any more tasks but he following "
            f"nodes of the {wf.name!r} workflow are not done:"
            f"\n{not_done}\n\n"
        )
        not_done = [n for n in exec_graph.nodes if not n.done]
        msg += "\n" + ", ".join(
            f"{t.name}: {t.done}" for t in not_done[0].queued.values()
        )
        # Get blocked tasks and the predecessors they are blocked on
        outstanding: dict[Job, list[Job]] = {
            t: [p for p in exec_graph.predecessors[t.name] if not p.done]
            for t in exec_graph.sorted_nodes
        }

        for job, blocked_on in outstanding.items():
            if not blocked_on:
                continue
            msg += f"- '{job.name}' node blocked due to\n"
            for pred in blocked_on:
                msg += f"    - '{pred.name}' node is not done\n"
            msg += "\n"
        return msg

    @property
    def done(self) -> bool:
        """Whether every node of the graph has completed (and, if the runner owns the
        workflow job, it is committed), or nothing else can progress and jobs remain
        :class:`NotRun` (an incomplete run: see :attr:`not_run`). It stays False while a
        settled job, an unrunnable element or an absent node has not yet been reported by
        :meth:`ready`, such as a twin shared by the last :meth:`complete`"""
        root = self._root
        if root.owned:
            finished = root.state == "finished"
        else:  # an open loop is not done between a round and the next ``ready``
            finished = self._nodes_done(root)
        if self._unreported():
            return False
        return finished or (bool(self._not_run) and self._quiescent)

    def _unreported(self) -> bool:
        """Whether :meth:`ready` has records it has not returned yet"""
        if self._settled or self._closed_loops:
            return True
        for frame in self._frames:
            if frame.graph is None:
                continue
            for node in frame.graph.nodes:
                label = node_label(node)
                if any(
                    (label, index) not in self._reported_unrunnable
                    for index in node.unrunnable
                ):
                    return True
                if node.absent is not None and (
                    label not in self._reported_absent_nodes
                ):
                    return True
        return False

    @property
    def entries(self) -> list[JobErrorEntry]:
        """The record of each errored job and of each element whose inputs could not be
        resolved, in the order of failure"""
        return self._root.entries

    @property
    def all_entries(self) -> list[JobErrorEntry]:
        """The entries of every frame, the root's and each nested workflow job's, in the
        order of failure"""
        return list(self._all_entries)

    def _record(self, frame: _Frame, entry: JobErrorEntry) -> None:
        """Add ``entry`` to ``frame``'s entries and to `all_entries`"""
        frame.entries.append(entry)
        self._all_entries.append(entry)

    @property
    def errors(self) -> list[str]:
        """A description of each entry"""
        return self._root.errors

    @property
    def failed(self) -> bool:
        """Whether any job has failed so far, at any level"""
        return self._failed

    @property
    def first_error(self) -> BaseException | None:
        """The first exception reported by a :class:`Failed`, as raised"""
        return self._first_error

    @property
    def root_error(self) -> BaseException | None:
        """The exception that stopped the runner's own workflow job (building the
        workflow), as raised; its nodes' errors are in :attr:`errors`"""
        return self._root_error

    def result(self) -> "Result":
        """The result of the workflow job, read from the store"""
        if self.job is None:
            raise RuntimeError("The runner was created without a workflow job")
        return self.job.result()
