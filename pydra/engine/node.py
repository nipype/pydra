import typing as ty
from copy import deepcopy
from enum import Enum
import attrs
from pydra.engine import lazy
from pydra.utils.general import attrs_values, asdict
from pydra.utils.typing import StateArray, is_lazy
from pydra.engine.state import State, add_name_splitter, add_name_combiner, entry_key

if ty.TYPE_CHECKING:
    from pydra.engine.workflow import Workflow
    from pydra.environments.base import Environment
    from pydra.compose import base
    from pydra.engine.hooks import TaskHooks
    from pydra.utils.resources import ComputeResources


OutputType = ty.TypeVar("OutputType", bound="base.Outputs")
Splitter = ty.Union[str, ty.Tuple[str, ...]]

_not_set = Enum("_not_set", "NOT_SET")

NOT_SET = _not_set.NOT_SET


@attrs.define
class Node(ty.Generic[OutputType]):
    """A node in a workflow

    Parameters
    ----------
    name : str
        The name of the node
    inputs : Task
        The task of the node
    """

    name: str
    _task: "base.Task[OutputType]"
    _environment: "Environment | None" = None
    _hooks: "TaskHooks | None" = None
    _resources: "ComputeResources | None" = None
    _workflow: "Workflow" = attrs.field(default=None, eq=False, hash=False, repr=False)
    _when: "lazy.LazyField[bool] | bool | None" = attrs.field(default=None, repr=False)
    _unless: "lazy.LazyField[bool] | bool | None" = attrs.field(
        default=None, repr=False
    )
    _lzout: OutputType | None = attrs.field(
        init=False, default=None, eq=False, hash=False, repr=False
    )
    _state: State | None = attrs.field(init=False, default=NOT_SET)
    _nested_reads: dict[str, list[tuple[int, "lazy.LazyField"]]] = attrs.field(
        init=False, factory=dict, eq=False, repr=False
    )
    _entries: dict[str, tuple[str, "lazy.LazyField"]] = attrs.field(
        init=False, factory=dict, eq=False, repr=False
    )

    def __attrs_post_init__(self):
        self._set_nested_reads()
        self._set_state()

    class Inputs:
        """A class to wrap the inputs of a node and control access to them so lazy fields
        that will change the downstream state (i.e. with new splits) aren't set after
        the node has been split, combined or its outputs accessed.
        """

        _node: "Node"

        def __init__(self, node: "Node") -> None:
            super().__setattr__("_node", node)

        def __getattr__(self, name: str) -> ty.Any:
            return getattr(self._node._task, name)

        def __getstate__(self) -> ty.Dict[str, ty.Any]:
            return {"_node": self._node}

        def __setstate__(self, state: ty.Dict[str, ty.Any]) -> None:
            super().__setattr__("_node", state["_node"])

        def __setattr__(self, name: str, value: ty.Any) -> None:
            setattr(self._node._task, name, value)
            self._node._set_nested_reads()
            if lazy.holds_lazy(value):
                upstream_states = self._node._get_upstream_states()
                if (
                    not self._node._state
                    or self._node._state.other_states != upstream_states
                ):
                    self._node._check_if_outputs_have_been_used(
                        f"cannot set {name!r} input to {value} because it changes the "
                        f"state"
                    )
                    self._node._set_state()

    @property
    def inputs(self) -> Inputs:
        return self.Inputs(self)

    @property
    def input_names(self) -> list[str]:
        return list(attrs_values(self._task).keys())

    @property
    def state(self):
        """Initialise the state of the node just after it has been created (i.e. before
        it has been split or combined) based on the upstream connections
        """
        return self._state

    @property
    def input_values(self) -> tuple[tuple[str, ty.Any]]:
        return tuple(attrs_values(self._task).items())

    @property
    def gates(self) -> dict[str, "lazy.LazyField[bool] | bool"]:
        """The node's gates (RFC 0002 section 2.3(b)), keyed by the names they have among
        its inputs in its state: ``"_when"`` and ``"_unless"``. A lazy gate is an input of
        the node, so the node takes its upstream's state as it would a data input's"""
        return {
            name: value
            for name, value in (("_when", self._when), ("_unless", self._unless))
            if value is not None
        }

    @property
    def nested_reads(self) -> dict[str, list[tuple[int, "lazy.LazyField"]]]:
        """The lazy fields inside the list, tuple and dict values of the node's inputs,
        by input name, each with its leaf position (see
        :func:`~pydra.engine.lazy.nested_lazy_fields`)"""
        return self._nested_reads

    @property
    def entries(self) -> dict[str, tuple[str, "lazy.LazyField"]]:
        """Each lazy field inside an input's value by its
        :func:`~pydra.engine.state.entry_key`, with the name of the input"""
        return self._entries

    @property
    def lazy_inputs(self) -> list[tuple[str, "lazy.LazyField"]]:
        """The node's lazy reads: each lazy input by name, then each lazy field inside an
        input's value by its :func:`~pydra.engine.state.entry_key`"""
        direct = [(n, v) for n, v in self.input_values if is_lazy(v)]
        return direct + [(k, lf) for k, (_, lf) in self._entries.items()]

    def _set_nested_reads(self) -> None:
        """Find the lazy fields inside the node's input values, refusing (with
        ``LazyContainerError``) one inside the values of a split field"""
        reads = {}
        for name, value in self.input_values:
            if isinstance(value, StateArray):  # the values of a split field
                if lazy.nested_lazy_fields(list(value)):
                    raise lazy.LazyContainerError(
                        f"{self.name}.{name} is split over a value holding lazy "
                        "fields; split over a lazy field itself instead"
                    )
            elif found := lazy.nested_lazy_fields(value):
                reads[name] = found
        self._nested_reads = reads
        self._entries = {
            entry_key(name, position): (name, lf)
            for name, found in reads.items()
            for position, lf in found
        }

    @property
    def state_values(self) -> dict[str, ty.Any]:
        """Get the values of the task, scoped by the name of the node to be
        used in the state

        Returns
        -------
        dict[str, Any]
            The values of the task
        """
        return {f"{self.name}.{n}": v for n, v in attrs_values(self._task).items()}

    @property
    def lzout(self) -> OutputType:
        from pydra.utils.general import get_fields

        """The output task of the node populated with lazy fields"""
        if self._lzout is not None:
            return self._lzout
        lazy_fields = {}
        for field in get_fields(self.inputs.Outputs):
            lazy_fields[field.name] = lazy.LazyOutField(
                node=self,
                field=field.name,
                type=field.type,
            )
        outputs = self.inputs.Outputs(**lazy_fields)

        outpt: lazy.LazyOutField
        for outpt in attrs_values(outputs).values():
            # Assign the current node to the lazy fields so they can access the state
            outpt._node = self
            # If the node has a non-empty state, wrap the type of the lazy field in
            # a combination of an optional list and a number of nested StateArrays
            # types based on the number of states the node is split over and whether
            # it has a combiner
            if self._state:
                outpt._type = self._state.nest_output_type(outpt._type)
            # Flag the output lazy fields as being not typed checked (i.e. assigned to
            # another node's inputs) yet. This is used to prevent the user from changing
            # the type of the output after it has been accessed by connecting it to an
            # output of an upstream node with additional state variables.
            outpt._type_checked = False
        self._lzout = outputs
        outputs._node = self
        return outputs

    @property
    def splitter(self):
        if not self._state:
            return ()
        return self._state.splitter

    @property
    def combiner(self):
        if not self._state:
            return ()
        return self._state.combiner

    def _check_if_outputs_have_been_used(self, msg):
        used = []
        if self._lzout:
            for outpt_name, outpt_val in asdict(self._lzout).items():
                if outpt_val._type_checked:
                    used.append(outpt_name)
        if used:
            raise RuntimeError(
                f"Outputs {used} of {self} have already been accessed and therefore "
                + msg
            )

    def _set_state(self) -> None:
        # Add node name to state's splitter, combiner and container_ndim loaded from the def
        splitter = deepcopy(self._task._splitter)  # these can be modified in state
        combiner = deepcopy(self._task._combiner)  # these can be modified in state
        container_ndim = {}
        if splitter:
            splitter = add_name_splitter(splitter, self.name)
        if combiner:
            combiner = add_name_combiner(combiner, self.name)
        if self._task._container_ndim:
            for key, val in self._task._container_ndim.items():
                container_ndim[f"{self.name}.{key}"] = val
        other_states = self._get_upstream_states()
        if (group := self.entry_group(other_states)) and not _reads_upstream(splitter):
            splitter = [group, splitter] if splitter else group
        if splitter or combiner or other_states:
            self._state = State(
                self.name,
                splitter=splitter,
                other_states=other_states,
                combiner=combiner,
                container_ndim=container_ndim,
            )
            if combiner:
                if not_split := [
                    c
                    for c in combiner
                    if not any(c in s for s in self.state.splitter_rpn) and "." not in c
                ]:
                    raise ValueError(
                        f"Combiner fields {not_split} for Node {self.name!r} are not in the "
                        f"splitter  {self.state.splitter_rpn}"
                    )
        else:
            self._state = None

    def entry_group(
        self, other_states: dict[str, tuple["State", list[str]]]
    ) -> "str | tuple[str, ...] | None":
        """The scalar group of the upstream states the node pairs by key when a lazy
        field inside an input's value reads a split node: every split node it reads,
        directly or inside a value, so that their elements pair rather than multiply;
        None if no lazy field inside a value reads one"""
        split = [n for n, (st, _) in other_states.items() if st.splitter_rpn_final]
        read = {
            lf._node.name
            for _, lf in self._entries.values()
            if isinstance(lf, lazy.LazyOutField)
        }
        if not read.intersection(split):
            return None
        return f"_{split[0]}" if len(split) == 1 else tuple(f"_{n}" for n in split)

    def _get_upstream_states(self) -> dict[str, tuple["State", list[str]]]:
        """Get the states of the upstream nodes that are connected to this node"""
        upstream_states = {}
        for inpt_name, val in self.lazy_inputs + list(self.gates.items()):
            if (
                isinstance(val, lazy.LazyOutField)
                and val._node.state
                and val._node.state.depth()
            ):
                node: Node = val._node
                # variables that are part of inner splitters should be treated as a containers
                if node.state and f"{node.name}.{val._field}" in node.state.splitter:
                    node.state._inner_container_ndim[f"{node.name}.{val._field}"] = 1
                # adding task_name: (task.state, [a field from the connection]
                if node.name not in upstream_states:
                    upstream_states[node.name] = (node.state, [val._field])
                else:
                    # if the task already exist in other_state,
                    # additional field name should be added to the list of fields
                    upstream_states[node.name][1].append(val._field)
        return upstream_states

        # else:
        #     # todo it never gets here
        #     breakpoint()
        #     inputs_dict = {inp: getattr(self.inputs, inp) for inp in self.input_names}
        #     return None, inputs_dict


def _reads_upstream(splitter: ty.Any) -> bool:
    """Whether a splitter names an upstream state (a ``_<node>`` term)"""
    if isinstance(splitter, str):
        return splitter.startswith("_")
    return any(_reads_upstream(s) for s in splitter or ())


def check_gate(node: str, gate: str, value: ty.Any) -> None:
    """Refuse a gate that is neither a ``bool`` nor a lazy field typed ``bool`` (RFC 0002
    section 2.3(b)).

    A ``bool`` is a workflow input whose value is known when the workflow is constructed.
    A lazy field typed ``Any`` passes, and its value is checked when it is read: an
    external driver's predicate port may be typed ``Any`` (RFC 0002 section 3.5).

    Parameters
    ----------
    node : str
        The name of the gated node
    gate : str
        ``"when"`` or ``"unless"``
    value : Any
        What was given as the gate
    """
    from pydra.utils.typing import TypeParser

    if isinstance(value, bool):
        return
    if not isinstance(value, lazy.LazyField):
        raise TypeError(
            f"The gate {gate!r} of node {node!r} must be a bool or a lazy field typed "
            f"bool, not {value!r}"
        )
    inner, _ = TypeParser.strip_splits(value._type)
    if inner is not bool and inner is not ty.Any:
        raise TypeError(
            f"The gate {gate!r} of node {node!r} must be typed bool, not {value._type}"
        )
