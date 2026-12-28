import logging
import inspect
import typing as ty
import weakref
from copy import copy
from collections import defaultdict
from pathlib import Path
from typing import Self
import attrs
from pydra.compose import workflow
from pydra.compose.base import Task, Outputs
from pydra.engine.graph import DiGraph, INPUTS_NODE_NAME, OUTPUTS_NODE_NAME
from pydra.engine import state
from pydra.engine.lazy import LazyField, LazyInField, LazyOutField
from pydra.utils.hash import hash_function, Cache
from pydra.engine.state import State
from pydra.engine.node import Node, check_gate
from pydra.engine.hooks import (
    TaskHooks,
)
from pydra.engine.submitter import Submitter
from pydra.engine.job import ElementPath
from pydra.engine.runner import NodeExecution
from pydra.utils.general import (
    attrs_values,
    asdict,
    get_fields,
)
from pydra.utils.typing import is_lazy
from pydra.environments.base import Environment
from pydra.utils.resources import ComputeResources

logger = logging.getLogger("pydra")

OutputsType = ty.TypeVar("OutputType", bound=Outputs)
WorkflowOutputsType = ty.TypeVar("OutputType", bound=workflow.Outputs)


def _declared(cache: Cache) -> str:
    """The code digests of the declared versions ``cache`` has hashed"""
    return repr(sorted((k, sorted(v)) for k, v in cache.declared.items()))


@attrs.define(auto_attribs=False)
class Workflow(ty.Generic[WorkflowOutputsType]):
    """A workflow, constructed from a workflow task

    Parameters
    ----------
    name : str
        The name of the workflow
    inputs : Task
        The input task of the workflow
    outputs : Task
        The output task of the workflow
    """

    name: str = attrs.field()
    inputs: workflow.Task[WorkflowOutputsType] = attrs.field()
    outputs: WorkflowOutputsType = attrs.field()
    _nodes: dict[str, Node] = attrs.field(factory=dict)

    def __repr__(self):
        return f"Workflow(name={self.name!r}, defn={self.inputs!r})"

    @classmethod
    def clear_cache(
        cls, task: workflow.Task[WorkflowOutputsType] | None = None
    ) -> None:
        """Clear the cache of constructed workflows"""
        if task is None:
            cls._constructed_cache = weakref.WeakKeyDictionary()
        else:
            cls._constructed_cache.pop(
                task if isinstance(task, type) else type(task), None
            )

    @classmethod
    def construct(
        cls,
        task: workflow.Task[WorkflowOutputsType],
        dont_cache: bool = False,
        lazy: ty.Sequence[str] = (),
    ) -> Self:
        """Construct a workflow from a task, caching the constructed worklow

        Parameters
        ----------
        task : workflow.Task
            The task of the workflow to construct
        dont_cache : bool, optional
            Whether to cache the constructed workflow, by default False
        lazy : Sequence[str], optional
            The names of the inputs to the workflow to be considered lazy even if they
            have values in the given task, by default ()
        """

        # Check the previously constructed workflows to see if a workflow has been
        # constructed for exactly the given set of non-lazy inputs. A graph built with
        # more inputs lazy is never reused, as the workflow constructor may branch on
        # the concrete value of an input

        non_lazy_vals = {
            n: v
            for n, v in attrs_values(task).items()
            if not is_lazy(v) and n not in lazy
        }
        non_lazy_keys = frozenset(non_lazy_vals)
        hash_cache = Cache()  # share the hash cache to avoid recalculations
        # versioned nodes hash by their versions, so the code they declare is added
        non_lazy_hash = hash_function(non_lazy_vals, cache=hash_cache) + _declared(
            hash_cache
        )
        # Check for same non-lazy inputs
        cached_tasks = cls._constructed_cache.get(type(task))
        if cached_tasks is not None:
            if (
                non_lazy_keys in cached_tasks
                and non_lazy_hash in cached_tasks[non_lazy_keys]
            ):
                return cached_tasks[non_lazy_keys][non_lazy_hash]

        # Initialise the outputs of the workflow
        outputs = task.Outputs(
            **{f.name: attrs.NOTHING for f in get_fields(task.Outputs)}
        )

        # Initialise the lzin fields
        lazy_spec = copy(task)
        workflow = Workflow(
            name=type(task).__name__,
            inputs=lazy_spec,
            outputs=outputs,
        )
        # Set lazy inputs to the workflow, need to do it after the workflow is initialised
        # so a back ref to the workflow can be set in the lazy field
        for field in get_fields(task):
            if field.name not in non_lazy_keys:
                setattr(
                    lazy_spec,
                    field.name,
                    LazyInField(
                        workflow=workflow,
                        field=field.name,
                        type=field.type,
                    ),
                )

        input_values = attrs_values(lazy_spec)
        constructor = input_values.pop("constructor")
        # Call the user defined constructor to set the outputs
        output_lazy_fields = constructor(**input_values)
        if all(v is attrs.NOTHING for v in asdict(outputs).values()):
            if output_lazy_fields is None:
                raise ValueError(
                    f"Constructor function for {task} returned None, must a lazy field "
                    "or a tuple of lazy fields"
                )
        else:  # Outputs are set explicitly in the outputs object
            if output_lazy_fields is not None:
                raise ValueError(
                    f"Constructor function for {task} must not return anything "
                    "if any of the outputs are already set explicitly"
                )
            if unset_outputs := [
                n for n, v in asdict(outputs).items() if v is attrs.NOTHING
            ]:
                raise ValueError(
                    f"Mandatory outputs {unset_outputs} are not set by the "
                    f"constructor of {workflow!r}"
                )
        # Check to see whether any mandatory inputs are not set
        for node in workflow.nodes:
            node._task._check_rules()
        # Check that the outputs are set correctly, either directly by the constructor
        # or via returned values that can be zipped with the output names
        if output_lazy_fields:
            if not isinstance(output_lazy_fields, (list, tuple)):
                output_lazy_fields = [output_lazy_fields]
            output_fields = get_fields(task.Outputs)
            if len(output_lazy_fields) != len(output_fields):
                raise ValueError(
                    f"Expected {len(output_fields)} outputs, got "
                    f"{len(output_lazy_fields)} ({output_lazy_fields})"
                )
            for outpt, outpt_lf in zip(output_fields, output_lazy_fields):
                # Automatically combine any uncombined state arrays into a single lists
                if isinstance(outpt_lf, LazyOutField):
                    outpt_lf._type = State.combine_state_arrays(outpt_lf._type)
                setattr(outputs, outpt.name, outpt_lf)
        else:
            if unset_outputs := [
                a for a, v in attrs_values(outputs).items() if v is attrs.NOTHING
            ]:
                raise ValueError(
                    f"Expected outputs {unset_outputs} to be set by the "
                    f"constructor of {workflow!r}"
                )
        if not dont_cache:
            cls._constructed_cache.setdefault(type(task), defaultdict(dict))[
                non_lazy_keys
            ][non_lazy_hash] = workflow

        return workflow

    @classmethod
    def under_construction(cls) -> "Workflow[ty.Any]":
        """Access the under_construction variable by iterating up through the call stack."""
        frame = inspect.currentframe()
        while frame:
            # Find the frame where the construct method was called
            if (
                frame.f_code.co_name == "construct"
                and frame.f_locals.get("cls") is cls
                and "workflow" in frame.f_locals
            ):
                return frame.f_locals["workflow"]  # local var "workflow" in construct
            frame = frame.f_back
        raise RuntimeError(
            "No workflow is currently under construction (i.e. did not find a "
            "`Workflow.construct` in the current call stack"
        )

    def add(
        self,
        task: Task[OutputsType],
        name: str | None = None,
        environment: Environment | None = None,
        hooks: TaskHooks | None = None,
        resources: ComputeResources | None = None,
        *,
        when: "LazyField[bool] | None" = None,
        unless: "LazyField[bool] | ty.Sequence[LazyField[bool]] | None" = None,
    ) -> OutputsType:
        """Add a node to the workflow

        Parameters
        ----------
        task_spec : Task
            The task of the job to add to the workflow as a node
        name : str, optional
            The name of the node, by default it will be the name of the task
            class
        environment : Environment, optional
            The environment to run the job in, such as the Docker or Singularity container,
            by default it will be the "native"
        hooks : TaskHooks, optional
            The hooks to run before or after the job, by default no hooks will be run
        resources : ComputeResources, optional
            The resources to request for the job, overriding those of the task definition
        when : LazyField[bool], optional
            A gate on the node, read at each element's state index like a data input:
            an element runs only where it is true, and otherwise completes with every
            output ``Absent("not-routed")``, never looked up, shared, dispatched or
            committed (RFC 0002 section 2.3(b)). A gate that is itself ``Absent``
            propagates
        unless : LazyField[bool] or list of LazyField[bool], optional
            Gates as ``when``, under each of which an element runs only where it is
            false. The ``unless`` gates are consulted in order, then ``when``; the first
            that does not pass decides: a true ``unless`` or a false ``when`` switches
            the element off, an ``Absent`` gate propagates

        Returns
        -------
        OutputType
            The outputs of the node
        """
        from pydra.environments import native

        if name is None:
            name = type(task).__name__
        if name in self._nodes:
            raise ValueError(f"Node with name {name!r} already exists in the workflow")
        if (
            environment
            and not isinstance(environment, native.Environment)
            and task._task_type() != "shell"
        ):
            raise ValueError(
                "Environments can only be used with 'shell' tasks not "
                f"{task._task_type()!r} tasks ({task!r})"
            )
        for gate, value in (("when", when), ("unless", unless)):
            if isinstance(value, (list, tuple)) and gate == "unless":
                for v in value:
                    check_gate(name, gate, v)
            elif value is not None:
                check_gate(name, gate, value)
        if isinstance(unless, (list, tuple)):
            unless = tuple(unless)
            if len(unless) < 2:  # one gate is the single ``unless``, none is no gate
                unless = unless[0] if unless else None
        node = Node[OutputsType](
            name=name,
            task=task,
            workflow=self,
            environment=environment,
            hooks=hooks,
            resources=resources,
            when=when,
            unless=unless,
        )
        self._nodes[name] = node
        return node.lzout

    def __getitem__(self, key: str) -> Node:
        return self._nodes[key]

    @property
    def nodes(self) -> ty.Iterable[Node]:
        return self._nodes.values()

    @property
    def node_names(self) -> list[str]:
        return list(self._nodes)

    # Used to cache the constructed workflows by their task class and hashed input
    # values
    _constructed_cache: weakref.WeakKeyDictionary[
        type, dict[frozenset[str], dict[str, "Workflow[ty.Any]"]]
    ] = weakref.WeakKeyDictionary()

    def execution_graph(
        self,
        submitter: "Submitter",
        path: tuple[str, ...] = (),
        elements: ElementPath = (),
        cache_dir: Path | None = None,
    ) -> DiGraph:
        exec_nodes = [
            NodeExecution(
                n,
                submitter,
                workflow=self,
                path=path,
                elements=elements,
                cache_dir=cache_dir,
            )
            for n in self.nodes
        ]
        graph = self._create_graph(exec_nodes)
        # Set the graph attribute of the nodes so lazy fields can be resolved as tasks
        # are created
        for node in exec_nodes:
            node.graph = graph
        return graph

    def graph(self, detailed: bool = False) -> DiGraph:
        return self._create_graph(self.nodes, detailed=detailed)

    def _create_graph(
        self, nodes: "list[Node | NodeExecution]", detailed: bool = False
    ) -> DiGraph:
        """
        Connects a particular job to existing nodes in the workflow.

        Parameters
        ----------
        detailed : bool
            If True, `add_edges_description` is run a detailed descriptions of the
            connections (input/output fields names)
        node_klass : type, optional
            The class to use for the nodes in the workflow. If provided the node is
            wrapped by an instance of the class, if None the node is added as is,
            by default None

        Returns
        -------
        DiGraph
            The graph of the workflow
        """
        graph: DiGraph = DiGraph(name=self.name)
        for node in nodes:
            graph.add_nodes(node)
        # TODO: create connection is run twice
        for node in nodes:
            other_states = {}
            spec = node if isinstance(node, Node) else node.node
            for name, lf in spec.lazy_inputs + list(spec.gates.items()):
                if isinstance(lf, LazyOutField):
                    # adding an edge to the graph if job id expecting output from a different job

                    # checking if the connection is already in the graph
                    if (graph.node(lf._node.name), node) not in graph.edges:
                        graph.add_edges((graph.node(lf._node.name), node))
                    if detailed:
                        graph.add_edges_description(
                            (node.name, name, lf._node.name, lf._field)
                        )
                    logger.debug("Connecting %s to %s", lf._node.name, node.name)
                    # adding a state from the previous job to other_states
                    if (
                        graph.node(lf._node.name).state
                        and graph.node(lf._node.name).state.splitter_rpn_final
                    ):
                        # variables that are part of inner splitters should be
                        # treated as a containers
                        if (
                            node.state
                            and f"{node.name}.{name}"
                            in node.state._current_splitter_rpn
                        ):
                            node.state._inner_container_ndim[f"{node.name}.{name}"] = 1
                        # adding task_name: (job.state, [a field from the connection]
                        if lf._node.name not in other_states:
                            other_states[lf._node.name] = (
                                graph.node(lf._node.name).state,
                                [name],
                            )
                        else:
                            # if the job already exist in other_state,
                            # additional field name should be added to the list of fields
                            other_states[lf._node.name][1].append(name)
                elif (
                    isinstance(lf, LazyInField) and detailed
                ):  # LazyField with the wf input
                    # connections with wf input should be added to the detailed graph description
                    graph.add_edges_description(
                        (node.name, name, INPUTS_NODE_NAME, lf._field)
                    )

            # if job has connections state has to be recalculated
            if other_states:
                if hasattr(node, "fut_combiner"):
                    combiner = node.fut_combiner
                else:
                    combiner = None

                if node.state:
                    node.state.update_connections(
                        new_other_states=other_states, new_combiner=combiner
                    )
                else:
                    node._state = state.State(
                        node.name,
                        splitter=spec.entry_group(other_states),
                        other_states=other_states,
                        combiner=combiner,
                    )
        if detailed:
            lf: LazyOutField
            for outpt_name, lf in attrs_values(self.outputs).items():
                graph.add_edges_description(
                    (OUTPUTS_NODE_NAME, outpt_name, lf._node.name, lf._field)
                )
        return graph
