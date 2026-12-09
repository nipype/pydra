import typing as ty
import abc
import collections
import attrs
from typing import Self
from pydra.utils.typing import StateArray
from pydra.utils.hash import hash_single
from pydra.engine import node

if ty.TYPE_CHECKING:
    from pydra.engine.submitter import DiGraph, NodeExecution
    from pydra.engine.job import Job
    from pydra.engine.workflow import Workflow
    from pydra.compose.base import Task


T = ty.TypeVar("T")
TaskType = ty.TypeVar("TaskType", bound="Task")

TypeOrAny = ty.Union[type, ty.Any]


class LazyContainerError(TypeError):
    """A lazy field inside a node input's value that pydra cannot resolve"""


CONTAINERS = (list, tuple, dict)
"""The container types a lazy field may sit inside, at any depth (subclasses excluded)"""

DROP = object()
"""What :func:`substitute_lazy`'s ``get`` returns for a leaf to leave out"""


def nested_lazy_fields(value: ty.Any) -> list[tuple[int, "LazyField"]]:
    """The lazy fields inside a list, tuple or dict value (dict values), at any depth,
    each with its leaf position in depth-first order; empty for a lazy field itself

    Raises
    ------
    LazyContainerError
        A lazy field is inside a list, tuple, deque or mapping of another type.
    """
    found = []
    position = 0

    def walk(obj: ty.Any, path: tuple[type, ...]) -> None:
        nonlocal position
        if isinstance(obj, LazyField):
            if path and (bad := [t for t in path if t not in CONTAINERS]):
                raise LazyContainerError(
                    f"{obj!r} is inside a {bad[0].__name__}; a lazy field may only sit "
                    "inside a list, tuple or dict"
                )
            found.append((position, obj))
        elif isinstance(obj, ty.Mapping):
            for item in obj.values():
                walk(item, path + (type(obj),))
            return
        elif isinstance(obj, (list, tuple, collections.deque)):
            for item in obj:
                walk(item, path + (type(obj),))
            return
        position += 1

    if not isinstance(value, LazyField):
        walk(value, ())
    return found


def holds_lazy(value: ty.Any) -> bool:
    """Whether ``value`` is a lazy field or holds one inside its lists, tuples or dicts"""
    return isinstance(value, LazyField) or bool(nested_lazy_fields(value))


def substitute_lazy(value: ty.Any, get: ty.Callable[["LazyField"], ty.Any]) -> ty.Any:
    """``value`` with each lazy field inside its lists, tuples and dicts replaced by
    ``get(field)``, keeping container types and order; a leaf ``get`` maps to
    :data:`DROP` is left out"""
    if isinstance(value, LazyField):
        return get(value)
    if type(value) is dict:
        items = ((k, substitute_lazy(v, get)) for k, v in value.items())
        return {k: v for k, v in items if v is not DROP}
    if type(value) in (list, tuple):
        items = (substitute_lazy(v, get) for v in value)
        return type(value)(v for v in items if v is not DROP)
    return value


@attrs.define(kw_only=True)
class LazyField(ty.Generic[T], metaclass=abc.ABCMeta):
    """Lazy fields implement promises."""

    _field: str
    _type: TypeOrAny
    _cast_from: ty.Optional[ty.Type[ty.Any]] = None
    _type_checked: bool = False

    def __bytes_repr__(self, cache):
        yield type(self).__name__.encode() + b"("
        yield b"source=" + bytes(hash_single(self._source, cache))
        yield b"field=" + self._field.encode()
        yield b"type=" + bytes(hash_single(self._type, cache))
        yield b"cast_from=" + bytes(hash_single(self._cast_from, cache))
        yield b")"

    def _apply_cast(self, value):
        """\"Casts\" the value from the retrieved type if a cast has been applied to
        the lazy-field"""
        from pydra.utils.typing import TypeParser

        from pydra.engine.absent import Absent

        if self._cast_from and not isinstance(value, Absent):
            assert TypeParser.matches(value, self._cast_from)
            value = self._type(value)
        return value

    def _get_value(
        self,
        workflow: "Workflow",
        graph: "DiGraph[NodeExecution]",
        state_index: int | None = None,
    ) -> ty.Any:
        """Return the value of a lazy field.

        Parameters
        ----------
        workflow: Workflow
            the workflow object
        graph: DiGraph[NodeExecution]
            the graph representing the execution state of the workflow
        state_index : int, optional
            the state index of the field to access

        Returns
        -------
        value : Any
            the resolved value of the lazy-field
        """
        raise NotImplementedError("LazyField is an abstract class")

    def split(self) -> Self:
        """ "Splits" the lazy field over an array of nodes by replacing the sequence type
        of the lazy field with StateArray to signify that it will be "split" across
        """
        from pydra.utils.typing import (
            TypeParser,
        )  # pylint: disable=import-outside-toplevel

        # Modify the type of the lazy field to include the split across a state-array
        inner_type, prev_split_depth = TypeParser.strip_splits(self._type)
        assert prev_split_depth <= 1
        if inner_type is ty.Any:
            type_ = StateArray[ty.Any]
        elif TypeParser.matches_type(inner_type, list):
            item_type = TypeParser.get_item_type(inner_type)
            type_ = StateArray[item_type]
        else:
            raise TypeError(
                f"Cannot split non-sequence field {self}  of type {inner_type}"
            )
        if prev_split_depth:
            type_ = StateArray[
                type_
            ]  # FIXME: This nesting of StateArray is probably unnecessary
        return attrs.evolve(self, type=type_)


@attrs.define(kw_only=True)
class LazyInField(LazyField[T]):

    _workflow: "Workflow" = attrs.field()

    _attr_type = "input"

    def __eq__(self, other):
        return (
            isinstance(other, LazyInField)
            and self._field == other._field
            and self._type == other._type
        )

    def __repr__(self):
        return f"{type(self).__name__}(field={self._field!r}, type={self._type})"

    @property
    def _source(self):
        return self._workflow

    def _get_value(
        self,
        workflow: "Workflow",
        graph: "DiGraph[NodeExecution]",
        state_index: int | None = None,
    ) -> ty.Any:
        """Return the value of a lazy field.

        Parameters
        ----------
        workflow: Workflow
            the workflow object
        graph: DiGraph[NodeExecution]
            the graph representing the execution state of the workflow
        state_index : int, optional
            the state index of the field to access

        Returns
        -------
        value : Any
            the resolved value of the lazy-field
        """
        value = workflow.inputs[self._field]
        value = self._apply_cast(value)
        return value


@attrs.define(kw_only=True)
class LazyOutField(LazyField[T]):

    _node: node.Node
    _attr_type = "output"

    def __repr__(self):
        return (
            f"{type(self).__name__}(node={self._node.name!r}, "
            f"field={self._field!r}, type={self._type})"
        )

    def _get_value(
        self,
        workflow: "Workflow",
        graph: "DiGraph[NodeExecution]",
        state_index: int | None = None,
    ) -> ty.Any:
        """Return the value of a lazy field.

        Parameters
        ----------
        workflow: Workflow
            the workflow object
        graph: DiGraph[NodeExecution]
            the graph representing the execution state of the workflow
        state_index : int, optional
            the state index of the field to access

        Returns
        -------
        value : Any
            the resolved value of the lazy-field
        """

        def retrieve_from_job(job: "Job[TaskType]") -> ty.Any:
            if job.errored:
                raise ValueError(
                    f"Cannot retrieve value for {self._field!r} from {self._node.name} as "
                    "the node errored"
                )
            res = job.result()
            if res is None:
                raise RuntimeError(
                    f"Could not find results of '{job.name}' node in a sub-directory "
                    f"named '{{{job.checksum}}}' in any of the cache locations.\n"
                    + "\n".join(
                        str(p)
                        for p in [
                            job.cache_root,
                            *getattr(job.store, "readonly_caches", []),
                        ]
                    )
                    + f"\n\nThis is likely due to hash changes in '{job.name}' node inputs. "
                    f"Current values and hashes: {job.inputs}, "
                    f"{job.task._hash}\n\n"
                    "Set loglevel to 'debug' in order to track hash changes "
                    "throughout the execution of the workflow.\n\n "
                    "These issues may have been caused by `bytes_repr()` methods "
                    "that don't return stable hash values for specific object "
                    "types across multiple processes (see bytes_repr() "
                    '"singledispatch "function in pydra/utils/hash.py).'
                    "You may need to write specific `bytes_repr()` "
                    "implementations (see `pydra.utils.hash.register_serializer`) or a "
                    "`__bytes_repr__()` dunder methods to handle one or more types in "
                    "your interface inputs."
                )
            val = res.get_output_field(self._field)
            val = self._apply_cast(val)
            return val

        # Get the execution node that the value is coming from
        upstream_node = graph.node(self._node.name)

        if upstream_node.absent is not None:  # absent as a whole: any read of it
            return upstream_node.absent
        # A partial node keys its elements by tuple and is read through the node
        if upstream_node.is_partial:
            return upstream_node.read_value(retrieve_from_job, state_index)
        if not upstream_node._tasks:  # No jobs, return empty state array
            return StateArray()
        if not upstream_node.state:  # Return the singular job
            value = retrieve_from_job(upstream_node.job(None))
            if state_index is not None:
                return value[state_index]
            return value
        if upstream_node.state.combiner:

            # No state remains after the combination, return all values in a list
            if not upstream_node.state.ind_l_final:
                return [retrieve_from_job(j) for j in upstream_node.tasks]

            # Group the values of the tasks into list before returning
            def group_values(index: int) -> list:
                # Get the values of the tasks that are combined into the given index of
                # the state array of the combined values
                return [
                    retrieve_from_job(upstream_node.job(i))
                    for i in upstream_node._read_indices(index)
                ]

            if state_index is None:  # return all groups if no index is given
                return StateArray(
                    group_values(i) for i in range(len(upstream_node.state.ind_l_final))
                )
            return group_values(state_index)  # select the group that matches the index
        if state_index is None:  # return all jobs in a state array
            return StateArray(retrieve_from_job(j) for j in upstream_node.tasks)
        # Select the job that matches the index
        return retrieve_from_job(upstream_node.job(state_index))

    @property
    def _source(self):
        return self._node
