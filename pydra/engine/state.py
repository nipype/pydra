"""Keeping track of mapping and reduce operations over tasks."""

from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property
import itertools
from math import prod
import logging
import numbers
import typing as ty
from pydra.utils.typing import StateArray, TypeParser
from pydra.utils.general import ensure_list, attrs_values

logger = logging.getLogger("pydra")


OutputsType = ty.TypeVar("OutputsType")


def _ancestors(state: "State") -> set[str]:
    """The names of every state upstream of ``state``"""
    names, stack = set(), [state]
    while stack:
        for name, (st, _) in stack.pop().other_states.items():
            if name not in names:
                names.add(name)
                stack.append(st)
    return names


def _item_axes(name: str, state: "State", source: str) -> set[str]:
    """The fields by which ``state`` (named ``name``) or a state upstream of it splits
    the items of ``source``'s output"""
    axes, stack, seen = set(), [(name, state)], set()
    while stack:
        n, st = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        own = set(st.splitter_rpn) if st.splitter else set()
        if source in st.other_states:
            axes |= {
                f"{n}.{f}" for f in st.other_states[source][1] if f"{n}.{f}" in own
            }
        stack.extend((u, ust) for u, (ust, _) in st.other_states.items())
    return axes


def _ties(state: "State") -> bool:
    """Whether ``state`` pairs split fields by position (a scalar splitter)"""
    return "." in state.splitter_rpn_final


def _axis_fields(state: "State") -> set[str]:
    """The split fields of ``state``'s elements, after its combiner"""
    return {t for t in state.splitter_rpn_final if t not in (".", "*")}


def _prev_names(splitter) -> list[str]:
    """The upstream states (``"_name"`` terms) a user's splitter names"""
    if not splitter:
        return []
    if isinstance(splitter, str):
        return [splitter[1:]] if splitter.startswith("_") else []
    return [name for part in splitter for name in _prev_names(part)]


def _state_names(splitter) -> list[str]:
    """The names of the upstream states a prev-state splitter (``"_name"`` terms in
    lists and tuples) refers to"""
    if isinstance(splitter, str):
        return [splitter[1:]]
    return [name for part in splitter for name in _state_names(part)]


class State:
    """
    A class that specifies a State of all tasks.

      * It's only used when a job have a splitter.
      * It contains all information about splitter, combiner, final splitter,
        and input values for specific job states
        (specified by the splitter and the input).
      * It also contains information about the final groups and the final splitter
        if combiner is available.

    Attributes
    ----------
    name : :obj:`str`
        name of the state that is the same as a name of the job
    splitter : :obj:`str`, :obj:`tuple`, :obj:`list`
        can be a str (name of a single input),
        tuple for scalar splitter, or list for outer splitter
    splitter_rpn_compact : :obj:`list`
        splitter in :abbr:`RPN (reverse Polish notation)`, using a compact
        notation for splitter from previous states, e.g. _NA
    splitter_rpn : :obj:`list`
        splitter represented in RPN,
        unwrapping splitters from previous states
    combiner : :obj:`list`
        list of fields that should be combined
        (order is not important)
    splitter_final :
        final splitter that includes the combining process
    other_states : :obj:`dict`
        used to create connections with previous states::

            {
              name of a previous state:
                (previous state, input from current state needed the connection)
            }

    inner_inputs : :obj:`dict`
        used to create connections with previous states
        ``{"{self.name}.input name for current inp": previous state}``
    states_ind : :obj:`list` of :obj:`dict`
        dictionary for every state that contains
        indices for all state inputs (i.e. inputs that are part of the splitter)
    states_val : :obj:`list` of :obj:`dict`
        dictionary for every state that contains
        values for all state inputs (i.e. inputs that are part of the splitter)
    inputs_ind : :obj:`list` of :obj:`dict`
        dictionary for every state that contains
        indices for all job inputs (i.e. inputs that are relevant
        for current job, can be outputs from previous nodes)
    group_for_inputs : :obj:`dict`
        specifying groups (axes) for each input field
        (depends on the splitter)
    group_for_inputs_final : :obj:`dict`
        specifying final groups (axes)
        for each input field (depends on the splitter and combiner)
    groups_stack_final : :obj:`list`
        specify stack of groups/axes (used to
        determine which field could be combined)
    final_combined_ind_mapping : :obj:`dict`
        mapping between final indices
        after combining and partial indices of the results

    """

    def __init__(
        self,
        name,
        splitter=None,
        combiner=None,
        container_ndim=None,
        other_states=None,
        group_by=None,
    ):
        """
        Initialize a state.

        Parameters
        ----------
        name : :obj:`str`
            name (should be the same as the job's name)
        splitter : :obj:`str`, or :obj:`tuple`, or :obj:`list`
            splitter of a job
        combiner : :obj:`str`, or :obj:`list`)
            field/fields used to combine results
        other_states :obj:`dict`:
            ``{name of a previous state: (prefious state,
            input from current state needed the connection)}``
        group_by : :obj:`dict`, optional
            positions of the elements of combined fields that are grouped rather than
            removed (see `Task.combine`)

        """
        self.name = name
        group_by = group_by or {}
        self.group_by = {
            f: Grouping(f, p)
            for f, p in zip(add_name_combiner(list(group_by), name), group_by.values())
        }
        self.grouped = {f: g.axis for f, g in self.group_by.items()}
        self.aligned = []
        # upstream states aligned by the node's inner split, recomputed on each connection
        self._inner_aligned: list[str] = []
        # upstream states read at the projection of another upstream's element
        self.projected: list[str] = []
        # the upstream states the user's splitter names
        self.named = set(_prev_names(splitter))
        self.other_states = other_states
        self.splitter = splitter
        # temporary combiner
        self.combiner = combiner
        self.container_ndim = container_ndim or {}
        self._inner_container_ndim = {}
        self._inputs_ind = None
        # if other_states, the connections have to be updated
        if self.other_states:
            self.update_connections()

    def __str__(self):
        """Generate a string representation of the object."""
        return (
            f"State for {self.name} with a splitter: {self.splitter} "
            f"and combiner: {self.combiner}"
        )

    @classmethod
    def of_task(cls, task, name: str, other_states=None, lead=None) -> "State | None":
        """The state of ``task`` run as node ``name``, with its splitter, combiner,
        grouping and container dimensions named in the node; None if it has none of
        them and no ``other_states``

        Parameters
        ----------
        lead : str or tuple, optional
            upstream-state terms put before a splitter that names none
        """
        splitter = add_name_splitter(deepcopy(task._splitter), name)
        combiner = add_name_combiner(ensure_list(deepcopy(task._combiner)), name)
        if lead and not _reads_upstream(splitter):
            splitter = [lead, splitter] if splitter else lead
        if not (splitter or combiner or other_states):
            return None
        return cls(
            name,
            splitter=splitter,
            other_states=other_states,
            combiner=combiner,
            container_ndim={
                f"{name}.{k}": v for k, v in (task._container_ndim or {}).items()
            },
            group_by=task._group_by,
        )

    @property
    def groupings(self) -> dict[str, "Grouping"]:
        """Each group axis the state or an upstream state holds, mapped to its
        grouping"""
        found = {}
        for st, _ in self.other_states.values():
            found.update(st.groupings)
        found.update({g.axis: g for g in self.group_by.values()})
        return found

    def depth(self, before_combine: bool = False) -> int:
        """Return the number of splits of the state, i.e. the number nested
        state arrays to wrap around the type of lazy out fields

        Parameters
        ----------
        before_combine : :obj:`bool`
            if True, the depth is after combining the fields, otherwise it is before
            any combinations

        Returns
        -------
        int
            number of splits in the state (i.e. linked splits only add 1)
        """

        # replace field names with 1 or 0 (1 if the field is included in the state)
        include_rpn = [
            (
                s
                if s in [".", "*"]
                else (
                    1
                    if before_combine
                    else int(s not in self.combiner or s in self.grouped)
                )
            )
            for s in self.splitter_rpn
        ]

        stack = []
        for opr in include_rpn:
            if opr == ".":
                assert len(stack) >= 2
                opr1 = stack.pop()
                opr2 = stack.pop()
                stack.append(opr1 and opr2)
            elif opr == "*":
                assert len(stack) >= 2
                stack.append(stack.pop() + stack.pop())
            else:
                stack.append(opr)
        assert len(stack) == 1
        return stack[0]

    def nest_output_type(self, type_: type) -> type:
        """Nests a type of an output field in a combination of lists and state-arrays
        based on the state's splitter and combiner

        Parameters
        ----------
        type_ : type
            the type of the output field

        Returns
        -------
        type
            the nested type of the output field
        """

        state_array_depth = self.depth()

        # If there is a combination, it will get flattened into a single list
        if self.combiner:
            type_ = list[type_]

        # Nest the uncombined state arrays around the type
        for _ in range(state_array_depth):
            type_ = StateArray[type_]
        return type_

    @classmethod
    def combine_state_arrays(cls, type_: type) -> type:
        """Collapses (potentially nested) state array(s) into a single list"""
        if TypeParser.get_origin(type_) is StateArray:
            # Implicitly combine any remaining uncombined states into a single
            # list
            type_ = list[TypeParser.strip_splits(type_)[0]]
        return type_

    @property
    def splitter(self):
        """Get the splitter of the state."""
        return self._splitter

    @splitter.setter
    def splitter(self, splitter):
        if splitter and not isinstance(splitter, (str, tuple, list)):
            raise PydraStateError("splitter has to be a string, a tuple or a list")
        if splitter:
            self._splitter = add_name_splitter(splitter, self.name)
        else:
            self._splitter = None
        # updating splitter_rpn
        self._splitter_rpn_updates()

    def _splitter_rpn_updates(self):
        """updating splitter_rpn and splitter_rpn_compact"""
        try:
            self._splitter_rpn = splitter2rpn(
                self.splitter, other_states=self.other_states
            )
        # other_state might not be ready yet
        except PydraStateError:
            self._splitter_rpn = None

        if self.other_states or self._splitter_rpn is None:
            self._splitter_rpn_compact = splitter2rpn(
                self.splitter, other_states=self.other_states, state_fields=False
            )
        else:
            self._splitter_rpn_compact = self._splitter_rpn

    @property
    def splitter_rpn(self):
        """splitter in :abbr:`RPN (Reverse Polish Notation)`"""
        # if splitter_rpn was not calculated within splitter.setter
        if self._splitter_rpn is None:
            self._splitter_rpn = splitter2rpn(
                self.splitter, other_states=self.other_states
            )
        return self._splitter_rpn

    @property
    def splitter_rpn_compact(self):
        r"""splitter in :abbr:`RPN (Reverse Polish Notation)`
        with a compact representation of the prev-state part (i.e. without unwrapping
        the part that comes from the previous states), e.g., [_NA, _NB, \*]
        """
        return self._splitter_rpn_compact

    @property
    def splitter_final(self):
        """the final splitter, after removing the combined fields"""
        return rpn2splitter(self.splitter_rpn_final)

    @property
    def splitter_rpn_final(self):
        if self.combiner:
            return self._combined_rpn(
                self.splitter_rpn,
                self.current_combiner_all + self.prev_state_combiner_all,
            )
        else:
            return self.splitter_rpn

    def _combined_rpn(self, rpn, combined):
        """``rpn`` after the combiner: each grouped field replaced by its group axis,
        every other combined field removed"""
        rpn = [self.grouped.get(t, t) if t in combined else t for t in rpn]
        return remove_inp_from_splitter_rpn(
            rpn, [c for c in combined if c not in self.grouped]
        )

    @property
    def current_splitter(self):
        """the current part of the splitter,
        i.e. the part that is related to the current job's state only
        (doesn't include fields propagated from the previous tasks)
        """
        if hasattr(self, "_current_splitter"):
            return self._current_splitter
        else:
            return self.splitter

    @property
    def inputs_ind(self):
        """dictionary for every state that contains indices for all job inputs
        (i.e. inputs that are relevant for current job, can be outputs from previous nodes)
        """
        if self._inputs_ind is None:
            raise RuntimeError(
                "inputs_ind is not set, please run prepare_states() on the state first"
            )
        return self._inputs_ind

    @current_splitter.setter
    def current_splitter(self, current_splitter):
        self._current_splitter = current_splitter
        # updating rpn
        self._current_splitter_rpn_updates()

    def _current_splitter_rpn_updates(self):
        """updating current_splitter_rpn"""
        if self._current_splitter:
            self._current_splitter_rpn = splitter2rpn(
                self.current_splitter, other_states=self.other_states
            )
        else:
            self._current_splitter_rpn = []

    @property
    def current_splitter_rpn(self):
        """the current part of the splitter using RPN"""
        if hasattr(self, "_current_splitter_rpn"):
            return self._current_splitter_rpn
        else:
            return self.splitter_rpn

    @property
    def prev_state_splitter(self):
        """the prev-state part of the splitter,
        i.e. the part that comes from the previous tasks' states
        """
        if hasattr(self, "_prev_state_splitter"):
            return self._prev_state_splitter
        else:
            return None

    @prev_state_splitter.setter
    def prev_state_splitter(self, prev_state_splitter):
        self._prev_state_splitter = prev_state_splitter
        # updating rpn splitters
        self._prev_state_splitter_rpn_updates()

    def _prev_state_splitter_rpn_updates(self):
        """updating prev_state_splitter_rpn/_rpn_compact"""
        if self._prev_state_splitter:
            self._prev_state_splitter_rpn = splitter2rpn(
                self.prev_state_splitter, other_states=self.other_states
            )
        else:
            self._prev_state_splitter_rpn = []

        if self.other_states:
            self._prev_state_splitter_rpn_compact = splitter2rpn(
                self.prev_state_splitter,
                other_states=self.other_states,
                state_fields=False,
            )
        else:
            self._prev_state_splitter_rpn_compact = self._prev_state_splitter_rpn

    @property
    def prev_state_splitter_rpn(self):
        """the prev-state art of the splitter using RPN"""
        return self._prev_state_splitter_rpn

    @property
    def prev_state_splitter_rpn_compact(self):
        r"""the prev-state part of the splitter using RPN in a compact form,
        (without unwrapping the states from previous nodes), e.g. [_NA, _NB, \*]
        """
        return self._prev_state_splitter_rpn_compact

    @property
    def container_ndim_all(self):
        # adding inner_container_ndim to the general container_dimension provided by the users
        container_ndim_all = deepcopy(self.container_ndim)
        for k, v in self._inner_container_ndim.items():
            container_ndim_all[k] = container_ndim_all.get(k, 1) + v
        return container_ndim_all

    @property
    def combiner(self):
        """the combiner associated to the state."""
        return self._combiner

    @combiner.setter
    def combiner(self, combiner):
        if combiner:
            if not isinstance(combiner, (str, list)):
                raise PydraStateError("combiner has to be a string or a list")
            self._combiner = add_name_combiner(ensure_list(combiner), self.name)
        else:
            self._combiner = []

    @property
    def current_combiner(self):
        """the current part of the combiner,
        i.e. the part that is related to the current job's state only
        (doesn't include fields propagated from the previous tasks)
        """
        return [comb for comb in self.combiner if self.name in comb]

    @property
    def current_combiner_all(self):
        """the current part of the combiner including all the fields
        that should be combined (i.e. not only the fields that are explicitly
        set, but also the fields that re in the same group/axis and had to be combined
        together, e.g., if splitter is (a, b) a and b has to be combined together)
        """
        if hasattr(self, "_current_combiner_all"):
            return self._current_combiner_all
        else:
            return self.current_combiner

    @property
    def prev_state_combiner(self):
        """the prev-state part of the combiner,
        i.e. the part that comes from the previous tasks' states
        """
        if hasattr(self, "_prev_state_combiner"):
            return self._prev_state_combiner
        else:
            return list(set(self.combiner) - set(self.current_combiner))

    @property
    def prev_state_combiner_all(self):
        """the prev-state part of the combiner including all the fields
        that should be combined (i.e. not only the fields that are explicitly
        set, but also the fields that re in the same group/axis and had to be combined
        together, e.g., if splitter is (a, b) a and b has to be combined together)
        """
        if hasattr(self, "_prev_state_combiner_all"):
            return list(set(self._prev_state_combiner_all))
        else:
            return self.prev_state_combiner

    @property
    def other_states(self):
        """specifies the connections with previous states, uses dictionary:
        {name of a previous state: (previous state, input field from current state)}
        """
        return self._other_states

    @other_states.setter
    def other_states(self, other_states):
        if other_states:
            if not isinstance(other_states, dict):
                raise PydraStateError("other states has to be a dictionary")
            else:
                for key, val in other_states.items():
                    if not val:
                        raise PydraStateError(f"connection from node {key} is empty")
            # ensuring that the connected fields are set as a list
            self._other_states = {
                nm: (st, ensure_list(flds)) for nm, (st, flds) in other_states.items()
            }
        else:
            self._other_states = {}

    @property
    def inner_inputs(self):
        """specifies connections between fields from the current state
        with the specific state from the previous states, uses dictionary
        ``{input name for current state: the previous state}``
        """
        if self.other_states:
            _inner_inputs = {}
            for name, (st, inp_l) in self.other_states.items():
                if f"_{st.name}" in self.splitter_rpn_compact:
                    for inp in inp_l:
                        _inner_inputs[f"{self.name}.{inp}"] = st
            return _inner_inputs
        else:
            return {}

    def update_connections(self, new_other_states=None, new_combiner=None):
        """updating connections, can use a new other_states and combiner

        Parameters
        ----------
        new_other_states : :obj:`dict`, optional
            dictionary with new other_states, will be set before updating connections
        new_combiner : :obj:`str`, or :obj:`list`, optional
            new combiner
        """
        if new_other_states:
            self.other_states = new_other_states
        self._connect_splitters()
        if new_combiner:
            self.combiner = new_combiner

    def _connect_splitters(self):
        """
        Connect splitters from the previous nodes.
        Evaluates the prev-state part of the splitter (i.e. the part from the previous states)
        and the current part of the splitter(i.e., the current state).
        If the prev-state splitter is not provided the splitter has to be completed.
        """
        self.aligned = [a for a in self.aligned if a not in self._inner_aligned]
        self._inner_aligned = []
        self._extract_aligned()
        self._align_to_inner_split()
        self.projected = []
        if self.splitter:
            # if splitter is string, have to check if this is prev-state
            # or current part (prev-state is required)
            if isinstance(self.splitter, str):
                # so this is the prev-state part
                if self.splitter.startswith("_"):
                    self.prev_state_splitter = self._complete_prev_state(
                        prev_state=self.splitter
                    )
                    self.current_splitter = None
                else:  # this is the current part
                    self.prev_state_splitter = self._complete_prev_state()
                    self.current_splitter = self.splitter
            elif isinstance(self.splitter, (tuple, list)):
                lr_flag = self._prevst_current_check(self.splitter)
                if lr_flag == "prev-state":
                    self.prev_state_splitter = self._complete_prev_state(
                        prev_state=self.splitter
                    )
                    self.current_splitter = None
                elif lr_flag == "current":
                    self.prev_state_splitter = self._complete_prev_state()
                    self.current_splitter = self.splitter
                elif lr_flag == "[prev-state, current]":
                    self.prev_state_splitter = self._complete_prev_state(
                        prev_state=self.splitter[0]
                    )
                    self.current_splitter = self.splitter[1]
        else:
            # if there is no splitter, I create the prev-state part
            self.prev_state_splitter = self._complete_prev_state()
            self.current_splitter = None

        if self.current_splitter:
            self.splitter = [
                deepcopy(self.prev_state_splitter),
                deepcopy(self.current_splitter),
            ]
        else:
            self.splitter = deepcopy(self.prev_state_splitter)

    def _extract_aligned(self):
        """Replace each scalar splitter that pairs upstream-state terms with one of the
        node's own fields by that field, and record the upstream nodes as aligned"""

        def walk(part):
            if isinstance(part, str):
                return part
            parts = [walk(p) for p in part]
            if isinstance(part, tuple):
                prev = [
                    p
                    for p in parts
                    if isinstance(p, str)
                    and p.startswith("_")
                    and p[1:] in self.other_states
                ]
                rest = [p for p in parts if p not in prev]
                if prev and rest:
                    if len(rest) != 1 or not isinstance(rest[0], str):
                        raise PydraStateError(
                            f"scalar splitter {part} pairs upstream states with more "
                            "than one field: pair them with one field"
                        )
                    self.aligned += [p[1:] for p in prev if p[1:] not in self.aligned]
                    return rest[0]
                return tuple(parts)
            return parts

        if self.splitter and self.other_states:
            new = walk(self.splitter)
            if new != self.splitter:
                self._splitter = new
                self._splitter_rpn_updates()

    def _complete_prev_state(self, prev_state=None):
        """Add all splitters from the previous nodes (completing the prev-state part).

        Parameters
        ----------
        prev_state :  :obj:`str`, or :obj:`list`, or :obj:`tuple`, optional
            the prev-state part of the splitter, that has to be completed
        """
        explicit = self.named
        if prev_state:
            rpn_prev_state = splitter2rpn(
                prev_state, other_states=self.other_states, state_fields=False
            )
            missing = [
                f"_{name}"
                for name, (st, _) in self.other_states.items()
                if f"_{name}" not in rpn_prev_state and st.splitter_final
            ]
            if missing:
                prev_state = missing + (
                    prev_state if isinstance(prev_state, list) else [prev_state]
                )
        else:
            prev_state = [f"_{name}" for name in self.other_states]
        # TODO: what if prev state is a tuple
        if isinstance(prev_state, list):
            prev_state = self._remove_repeated(prev_state)
            prev_state = self._add_state_history(ensure_list(prev_state), explicit)
        if len(prev_state) == 1:
            prev_state = prev_state[0]
        return prev_state

    def _remove_repeated(self, previous_splitters):
        """The terms of an outer prev-state splitter (a state name, or a scalar or outer
        group of them), each kept once, after checking that every state they name is
        connected"""
        for name in _state_names(previous_splitters):
            if name not in self.other_states:
                raise PydraStateError(
                    f"can't ask for splitter from {name}, other nodes that are connected: "
                    f"{self.other_states}"
                )
        kept = []
        for term in previous_splitters:
            if term not in kept:
                kept.append(term)
        return kept

    def _inner_sources(self) -> list[str]:
        """The upstream states whose outputs the node's own splitter splits"""
        own = set(self.splitter_rpn) if self.splitter else set()
        return [
            n
            for n, (_, fields) in self.other_states.items()
            if any(f"{self.name}.{f}" in own for f in fields)
        ]

    def _align_to_inner_split(self):
        """Key-align (:attr:`aligned`) every upstream the splitter does not name that
        traces back to the split an inner-split source holds: it is read at the
        source's element"""
        if not self.other_states:
            return
        inner = self._inner_sources()
        tops = {self._apex(f"_{u}")[0] for u in inner}
        for t, (st, _) in self.other_states.items():
            if t in self.named or t in self.aligned or t in inner:
                continue
            if tops & (_ancestors(st) | {t}):
                self.aligned.append(t)
                self._inner_aligned.append(t)
        for t in self.aligned if inner else ():
            st = self.other_states[t][0]
            if not any(
                _axis_fields(st)
                <= _axis_fields(self.other_states[u][0]) | _item_axes(t, st, u)
                for u in inner
            ):
                raise PydraStateError(
                    f"Node {self.name!r} pairs its elements with those of {t!r}, which is "
                    "split over an axis the node does not hold exactly once"
                )

    def _items_of_one_source(self, x: str, y: str, shared: set) -> bool:
        """Whether the axes ``x`` and ``y`` add beyond ``shared`` each split the items of
        one source, so a zip pairs them item by item"""
        sx, sy = self.other_states[x][0], self.other_states[y][0]
        extra_x, extra_y = _axis_fields(sx) - shared, _axis_fields(sy) - shared
        return bool(extra_x and extra_y) and any(
            extra_x <= _item_axes(x, sx, u) and extra_y <= _item_axes(y, sy, u)
            for u in _ancestors(sx) & _ancestors(sy)
        )

    def _pairs_alike(self, x: str, y: ty.Any, x_axes: set, y_axes: set) -> bool:
        """Whether every element of ``y`` (a state's name or a group term) has the element
        of ``x`` its keys name: always when ``x`` pairs no fields by position, else when
        ``y`` pairs them the same way"""
        rpn = self.other_states[x][0].splitter_rpn_final
        if "." not in rpn:
            return True
        if isinstance(y, str):
            return rpn == self.other_states[y][0].splitter_rpn_final
        return (
            isinstance(y, tuple)
            and "*" not in rpn
            and x_axes == y_axes
            and all(
                isinstance(m, str) and not _ties(self.other_states[m[1:]][0]) for m in y
            )
        )

    def _apex(self, term: str) -> tuple[str, list[str]]:
        """The state ``term`` inherits element for element, through states with no
        splitter or combiner of their own, and the names of the states on the way"""
        name, st, chain = term[1:], self.other_states[term[1:]][0], []
        while st.other_states and not (st.current_splitter or st.combiner):
            source = st.prev_state_splitter
            if not isinstance(source, str) or source[1:] not in st.other_states:
                break
            name = source[1:]
            chain.append(name)
            st = st.other_states[name][0]
        return name, chain

    def _remove_inherited(self, previous_splitters, explicit, fixed):
        """Drop each term whose state shares its apex (`_apex`) with another term's, adding
        its fields to that term's: both are read at the same element. A term the
        splitter names (``explicit``) or a ``fixed`` upstream is never dropped"""
        terms = list(previous_splitters)
        apex = {t: self._apex(t) for t in terms if isinstance(t, str)}
        order = list(apex)
        for t in sorted(order, key=lambda t: (-len(apex[t][1]), -order.index(t))):
            if t[1:] in fixed:
                continue
            top, chain = apex[t]
            same = [
                u
                for u in order
                if u != t and u in terms and apex[u][0] == top and t[1:] not in explicit
            ]
            if not same:
                continue
            keep = min(same, key=lambda u: len(apex[u][1]))
            nm, src_nm = t[1:], keep[1:]
            self._other_states[src_nm] = (
                self.other_states[src_nm][0],
                self.other_states[src_nm][1] + self.other_states[nm][1],
            )
            terms.remove(t)
        return terms

    def _add_state_history(self, previous_splitters, explicit=()):
        """The outer prev-state terms without those another term's state already holds:
        terms sharing an apex are read at one element (`_remove_inherited`), and an
        upstream whose apex is an ancestor of a listed state that keeps its axes is read
        at the projection of that state's element (:attr:`projected`); an upstream the
        splitter names is projected only through an upstream it does not name and its
        descendants. A sibling of an inner-split source is key-aligned with it
        (:attr:`aligned`); key-aligned upstreams and inner-split sources are kept"""
        fixed = set(self._inner_sources()) | set(self.aligned)
        terms = self._remove_inherited(previous_splitters, explicit, fixed)
        names = [t[1:] for t in terms if isinstance(t, str) and t[1:] not in fixed]
        axes = {n: _axis_fields(self.other_states[n][0]) for n in names}
        # a group term (a scalar or outer group of states) holds the axes of its states
        groups = {
            g: set().union(*(_axis_fields(self.other_states[n][0]) for n in members))
            for g in terms
            if not isinstance(g, str) and (members := _state_names(g))
        }
        for x in names:
            for y in [*names, *groups]:
                if isinstance(y, str):
                    if y == x or y in self.projected or {x, y} <= explicit:
                        continue
                    held = axes[y]
                else:
                    if x in explicit:
                        continue
                    held = groups[y]
                if axes[x] <= held and self._pairs_alike(x, y, axes[x], held):
                    self.projected.append(x)
                    terms.remove(f"_{x}")
                    break
        rest = [n for n in names if n not in self.projected]
        pairs = list(itertools.combinations(rest, 2))
        pairs += [(x, g) for x in rest for g in groups if x not in explicit]
        for x, y in pairs:
            other = axes[y] if isinstance(y, str) else groups[y]
            if not {x, y} <= explicit and (shared := axes[x] & other):
                y_term = "_" + y if isinstance(y, str) else y
                pair = (
                    f"zip them, {('_' + x, y_term)}, to pair their items, "
                    if isinstance(y, str) and self._items_of_one_source(x, y, shared)
                    else ""
                )
                raise PydraStateError(
                    f"Node {self.name!r} reads {x!r} and {y!r}, which share the split "
                    f"{sorted(shared)} without either holding the other's elements: "
                    f"{pair}name both in an outer splitter, {['_' + x, y_term]}, to "
                    "cross them, or read both through a node that holds both"
                )
        return terms

    def _prevst_current_check(self, splitter_part, check_nested=True):
        """
        Check if splitter_part is purely prev-state part, the current part,
        or mixed ([prev-state, current]) if the splitter_part is a list (outer splitter)

        Parameters
        ----------
        splitter_part : :obj:`str`, or :obj:`list`, or :obj:`tuple`
            Part of the splitter that is being check
        check_nested : :obj:`bool`, optional
            If True, the nested parts are checked.

        Returns
        -------
        str
           describes the type - "prev-state" or "current"

        If the splitter_part is mixed exception is raised.

        """
        rpn_part = splitter2rpn(
            splitter_part, other_states=self.other_states, state_fields=False
        )
        inputs_in_splitter = [i for i in rpn_part if i not in ["*", "."]]
        others_in_splitter = [
            True if el.startswith("_") else False for el in inputs_in_splitter
        ]
        if all(others_in_splitter):
            return "prev-state"
        elif (not all(others_in_splitter)) and (not any(others_in_splitter)):
            return "current"
        elif (
            isinstance(self.splitter, list)
            and check_nested
            and self._prevst_current_check(self.splitter[0], check_nested=False)
            == "prev-state"
            and self._prevst_current_check(self.splitter[1], check_nested=False)
            == "current"
        ):
            # the prev-state and the current parts separated in outer scalar
            return "[prev-state, current]"
        else:
            raise PydraStateError(
                "prev-state and current splitters are mixed - splitter invalid"
            )

    def set_input_groups(self, state_fields=True):
        """Evaluates groups, especially the final groups that address the combiner.

        Parameters
        ----------
        state_fields : :obj:`bool`
            if False the splitter from the previous states are unwrapped
        """
        current_splitter_rpn = splitter2rpn(
            self.current_splitter,
            other_states=self.other_states,
            state_fields=state_fields,
        )
        # merging groups from previous nodes if any input come from previous states
        if self.other_states:
            self._merge_previous_groups()
        keys_f, group_for_inputs_f, groups_stack_f, combiner_all = splits_groups(
            current_splitter_rpn,
            combiner=self.current_combiner,
            inner_inputs=self.inner_inputs,
            grouped=self.grouped,
        )
        self._current_combiner_all = combiner_all
        if (
            self.prev_state_splitter and state_fields
        ):  # if splitter has also the prev-state part
            self._current_keys_final = keys_f
            self._current_group_for_inputs_final = group_for_inputs_f
            self._current_groups_stack_final = groups_stack_f
            if (
                self.current_splitter
            ):  # if the current part, adding groups from current st
                self._add_current_groups()

        else:
            self.group_for_inputs_final = group_for_inputs_f
            self.groups_stack_final = groups_stack_f
            self.keys_final = keys_f

    def _merge_previous_groups(self):
        """Merge groups from  all previous nodes."""
        last_gr = 0
        self.groups_stack_final = []
        self.group_for_inputs_final = {}
        self.keys_final = []
        if self.prev_state_combiner:
            _, _, _, self._prev_state_combiner_all = splits_groups(
                self.prev_state_splitter_rpn,
                combiner=self.prev_state_combiner,
                grouped=self.grouped,
            )
        for i, prev_nm in enumerate(self.prev_state_splitter_rpn_compact):
            if prev_nm in ["*", "."]:
                continue
            if (
                i + 1 < len(self.prev_state_splitter_rpn_compact)
                and self.prev_state_splitter_rpn_compact[i + 1] == "."
            ):
                last_gr = last_gr - 1
            if prev_nm[1:] not in self.other_states:
                raise PydraStateError(
                    f"can't ask for splitter from {prev_nm[1:]}, "
                    f"other nodes that are connected: {self.other_states}"
                )
            st = self.other_states[prev_nm[1:]][0]
            # checking if prev-state combiner contains any element from the st splitter
            st_combiner = [
                comb
                for comb in self.prev_state_combiner_all
                if comb in st.splitter_rpn_final
            ]
            if not hasattr(st, "keys_final"):
                st.set_input_groups()
            if st_combiner:
                # keys and groups from previous states
                # after taking into account combiner from current state
                (
                    keys_f_st,
                    group_for_inputs_f_st,
                    groups_stack_f_st,
                    combiner_all_st,
                ) = splits_groups(
                    st.splitter_rpn_final,
                    combiner=st_combiner,
                    inner_inputs=st.inner_inputs,
                    grouped=self.grouped,
                )
                self.keys_final += keys_f_st  # st.keys_final
                if not hasattr(st, "group_for_inputs_final"):
                    raise PydraStateError("previous state has to run first")
                group_for_inputs = group_for_inputs_f_st
                groups_stack = groups_stack_f_st
                self._prev_state_combiner_all += combiner_all_st
            else:
                # if no element from st.splitter is in the current combiner,
                # using st attributes without changes
                if st.keys_final:
                    self.keys_final += st.keys_final
                group_for_inputs = st.group_for_inputs_final
                groups_stack = st.groups_stack_final

            group_for_inputs = {k: v + last_gr for k, v in group_for_inputs.items()}
            self.group_for_inputs_final.update(group_for_inputs)

            nmb_gr = 0
            for i, groups in enumerate(groups_stack):
                if i < len(self.groups_stack_final):
                    for gr in groups:
                        nmb_gr += 1
                        if gr + last_gr not in self.groups_stack_final[i]:
                            self.groups_stack_final[i].append(gr + last_gr)
                else:
                    self.groups_stack_final.append([gr + last_gr for gr in groups])
                    nmb_gr += len(groups)
            last_gr += nmb_gr

    def _add_current_groups(self):
        """Add additional groups from the current state."""
        self.keys_final += self._current_keys_final
        nr_gr_f = max(self.group_for_inputs_final.values()) + 1
        for inp, grs in self._current_group_for_inputs_final.items():
            if isinstance(grs, int):
                grs = grs + nr_gr_f
            else:  # a list
                grs = [gr + nr_gr_f for gr in grs]
            self.group_for_inputs_final[inp] = grs
        for i, stack in enumerate(self._current_groups_stack_final):
            if i == 0:
                stack = [gr + nr_gr_f for gr in stack]
                self.groups_stack_final[-1] += stack
            else:
                stack = [gr + nr_gr_f for gr in stack]
                self.groups_stack_final.append(stack)

    def splitter_validation(self):
        """validating if the splitter is correct (after all states are connected)"""
        for spl in self.splitter_rpn_compact:
            if not (
                spl in [".", "*"]
                or (spl.startswith("_") and spl[1:] in self.other_states)
                or spl.split(".")[0] == self.name
            ):
                raise PydraStateError(
                    "can't include {} in the splitter, consider using _{}".format(
                        spl, spl.split(".")[0]
                    )
                )
        self.group_by_validation()
        check_scalar_lineage(self)

    def group_by_validation(self):
        """Refuse a grouped field that is split over an upstream output, or whose tied
        fields are also combined"""
        if not self.group_by:
            return
        if inner := set(self.group_by) & self._inner_fields():
            raise inner_grouping_error(self.name, sorted(inner))
        _, groups, _, _ = splits_groups(self.splitter_rpn)
        combined = set(self.combiner)
        for field in self.group_by:
            tied = [
                f
                for f, g in groups.items()
                if f != field and f in combined and g == groups.get(field)
            ]
            if tied:
                raise PydraStateError(
                    f"{self.name!r} groups {field!r} and also combines {tied}, which "
                    "are tied to it: combine only the grouped field"
                )

    def _inner_fields(self) -> set[str]:
        """The fields of this state and every upstream state that split an upstream
        output"""
        found = set(self.inner_inputs)
        for st, _ in self.other_states.values():
            found |= st._inner_fields()
        return found

    def combiner_validation(self):
        """validating if the combiner is correct (after all states are connected)"""
        if local_names := set(
            c for c in self.combiner if c.startswith(self.name + ".")
        ):
            if not self.splitter:
                raise PydraStateError(
                    "splitter has to be set before setting combiner with field names "
                    f"in the current node {list(local_names)}"
                )
            if missing := local_names - set(self.splitter_rpn):
                raise PydraStateError(
                    "The following field names from the current node referenced in the "
                    f"combiner, {list(missing)} are not in the splitter"
                )

    def prepare_states(
        self,
        inputs: dict[str, ty.Any],
        container_ndim: dict[str, int] | None = None,
    ):
        """
        Prepare a full list of state indices and state values.

        State Indices
            number of elements depends on the splitter

        State Values
            specific elements from inputs that can be used running interfaces
        """
        # checking if splitter and combiner have valid forms
        self.splitter_validation()
        self.combiner_validation()
        self.set_input_groups()
        self.inputs = inputs
        if container_ndim is not None:
            self.container_ndim = container_ndim
        if self.other_states:
            st: State
            for nm, (st, _) in self.other_states.items():
                self.inputs.update(st.inputs)
                self.container_ndim.update(st.container_ndim_all)

        self.prepare_states_ind()
        self.prepare_states_val()

    def prepare_states_ind(self):
        """
        Calculate a list of dictionaries with state indices.

        Uses splits.

        """
        # removing elements that are connected to inner splitter
        # (they will be taken into account in splits anyway)
        # _comb part will be used in prepare_states_combined_ind
        # TODO: need tests in test_Workflow.py
        elements_to_remove = []
        elements_to_remove_comb = []
        for name, (st, inp_l) in self.other_states.items():
            for inp in inp_l:
                if (
                    f"{self.name}.{inp}" in self.splitter_rpn
                    and f"_{name}" in self.splitter_rpn_compact
                ):
                    elements_to_remove.append(f"_{name}")
                    if f"{self.name}.{inp}" not in self.combiner:
                        elements_to_remove_comb.append(f"_{name}")

        partial_rpn = remove_inp_from_splitter_rpn(
            deepcopy(self.splitter_rpn_compact), elements_to_remove
        )
        values_out_pr, keys_out_pr = self.splits(
            partial_rpn,
        )
        values_pr = list(values_out_pr)

        self.ind_l = values_pr
        self.keys = keys_out_pr
        self.states_ind = list(iter_splits(values_pr, self.keys))
        self.keys_final = self.keys
        if self.combiner:
            self.prepare_states_combined_ind(elements_to_remove_comb)
        else:
            self.ind_l_final = self.ind_l
            self.keys_final = self.keys
            self.final_combined_ind_mapping = {
                i: [i] for i in range(len(self.states_ind))
            }
            self.states_ind_final = self.states_ind
        return self.states_ind

    def prepare_states_combined_ind(self, elements_to_remove_comb):
        """Prepare the final list of dictionaries with indices after combiner.

        Parameters
        ----------
        elements_to_remove_comb : :obj:`list`
            elements of the splitter that should be removed due to the combining
        """
        partial_rpn_compact = remove_inp_from_splitter_rpn(
            deepcopy(self.splitter_rpn_compact), elements_to_remove_comb
        )
        # combiner can have parts from the prev-state splitter, so have to have rpn with states
        partial_rpn = splitter2rpn(
            rpn2splitter(partial_rpn_compact), other_states=self.other_states
        )
        combined_rpn = self._combined_rpn(
            partial_rpn, self.current_combiner_all + self.prev_state_combiner_all
        )
        for field, grouping in self.group_by.items():
            if (n := sum(self._split_shape(field)[1])) != len(grouping.positions):
                raise grouping_length_error(self.name, grouping, n)
        if combined_rpn:
            val_r, key_r = self.splits(
                combined_rpn,
            )
            values = list(val_r)
        else:
            values = []
            key_r = []

        keys_out = key_r
        if values:
            self.ind_l_final = values
            self.keys_final = keys_out
            # groups after combiner
            ind_map = {
                tuple(flatten(tup, max_depth=10)): ind
                for ind, tup in enumerate(self.ind_l_final)
            }
            self.final_combined_ind_mapping = {
                i: [] for i in range(len(self.ind_l_final))
            }
            source = {g.axis: g for g in self.group_by.values()}
            for ii, st in enumerate(self.states_ind):
                ind_f = tuple(
                    source[k].position(st[source[k].field]) if k in source else st[k]
                    for k in self.keys_final
                )
                self.final_combined_ind_mapping[ind_map[ind_f]].append(ii)
        else:
            self.ind_l_final = values
            self.keys_final = keys_out
            # should be 0 or None?
            self.final_combined_ind_mapping = {0: list(range(len(self.states_ind)))}
        self.states_ind_final = list(iter_splits(self.ind_l_final, self.keys_final))

    def prepare_states_val(self):
        """Evaluate states values having states indices."""
        axes = {a: list(range(g.count)) for a, g in self.groupings.items()}
        self.states_val = list(
            map_splits(
                self.states_ind,
                {**self.inputs, **axes},
                container_ndim=self.container_ndim_all,
            )
        )
        return self.states_val

    def prepare_inputs(self):
        """
        Preparing inputs indices, merges input from previous states.

        Includes indices for fields from inner splitters
        (removes elements connected to the inner splitters fields).

        """
        if not self.other_states:
            self._inputs_ind = self.states_ind
        else:
            # elements from the current node (the current part of the splitter)
            if self.current_splitter_rpn:
                values_inp, keys_inp = self.splits(
                    self.current_splitter_rpn,
                )
                inputs_ind = values_inp
            else:
                keys_inp = []
                inputs_ind = []

            # merging elements that come from previous nodes outputs
            # states that are connected to inner splitters are treated differently
            # (already included in inputs_ind)
            keys_inp_prev = []
            inputs_ind_prev = []
            connected_to_inner = []
            # fields of an inner-split source that it does not split, read at its element
            read_at_element = []
            # the prev-state terms evaluated as RPN: each operand is the indices of its
            # elements and the fields that read it, or None for an inner-split source
            stack = []
            for el in self.prev_state_splitter_rpn_compact:
                if el in ["*", "."]:
                    right, left = stack.pop(), stack.pop()
                    if left is None or right is None:
                        stack.append(left if right is None else right)
                    else:
                        values = list(op[el](left[0], right[0]))
                        stack.append((values, left[1] + right[1]))
                    continue
                st, inp_l = self.other_states[el[1:]]
                inp_l = [f"{self.name}.{inp}" for inp in inp_l]
                if set(inp_l).intersection(self.splitter_rpn):  # inner splitter
                    connected_to_inner += [
                        el for el in st.splitter_rpn_final if el not in [".", "*"]
                    ]
                    plain = [f for f in inp_l if f not in self.splitter_rpn]
                    if plain:
                        read_at_element.append((st, plain))
                    stack.append(None)
                else:
                    st_ind = range(len(st.states_ind_final))
                    # every field read from the state takes the same index
                    stack.append((list(op["."](*[st_ind] * len(inp_l))), inp_l))
            if stack and stack[-1] is not None:
                inputs_ind_prev, keys_inp_prev = stack[-1]
            keys_inp = keys_inp_prev + keys_inp

            if inputs_ind and inputs_ind_prev:
                inputs_ind = op["*"](inputs_ind_prev, inputs_ind)
            elif inputs_ind:
                inputs_ind = op["*"](inputs_ind)
            elif inputs_ind_prev:
                inputs_ind = op["*"](inputs_ind_prev)
            else:
                inputs_ind = []

            # iter_splits using inputs from current state/node
            self._inputs_ind = list(iter_splits(inputs_ind, keys_inp))
            projections = [
                (
                    self.other_states[n][0],
                    [f"{self.name}.{f}" for f in self.other_states[n][1]],
                )
                for n in self.projected
            ] + read_at_element
            for st, fields in projections:
                position = {
                    tuple(sorted(ind.items())): i
                    for i, ind in enumerate(st.states_ind_final)
                }
                for element, ind in zip(self._inputs_ind, self.states_ind):
                    i = position[tuple(sorted((k, ind[k]) for k in st.keys_final))]
                    element.update({f: i for f in fields})
            # removing elements that are connected to inner splitter
            # TODO - add tests to test_workflow.py (not sure if we want to remove it)
            for el in connected_to_inner:
                [dict.pop(el) for dict in self._inputs_ind]

    def splits(self, splitter_rpn):
        """
        Splits input variable as specified by splitter

        Parameters
        ----------
        splitter_rpn : list
            splitter in RPN notation
        Returns
        -------
        splitter : list
            each element contains indices for input variables
        keys: list
            names of input variables

        """
        # analysing states from connected tasks if inner_inputs
        previous_states_ind = {
            f"_{v.name}": (v.ind_l_final, v.keys_final)
            for v in self.inner_inputs.values()
        }

        # when splitter is a single element (no operators)
        if len(splitter_rpn) == 1:
            op_single = splitter_rpn[0]
            # splitter comes from the previous state
            if op_single.startswith("_"):
                return previous_states_ind[op_single]
            return self._single_op_splits(op_single)

        stack = []
        keys = []

        # iterating splitter_rpn
        for token in splitter_rpn:
            if token not in [".", "*"]:  # token is one of the input var
                # adding variable to the stack
                stack.append(token)
            else:
                # removing Right and Left var from the stack
                term_R = stack.pop()
                term_L = stack.pop()

                # analysing and processing Left and Right terms
                # both terms (Left and Right) are strings, so they were not processed yet by the function
                if isinstance(term_L, str) and isinstance(term_R, str):
                    shape_L, var_ind_L, new_keys_L = self._processing_terms(
                        term_L, previous_states_ind
                    )
                    shape_R, var_ind_R, new_keys_R = self._processing_terms(
                        term_R, previous_states_ind
                    )
                    keys = keys + new_keys_L + new_keys_R
                elif isinstance(term_L, str):
                    shape_L, var_ind_L, new_keys_L = self._processing_terms(
                        term_L, previous_states_ind
                    )
                    var_ind_R, shape_R = term_R
                    keys = new_keys_L + keys
                elif isinstance(term_R, str):
                    shape_R, var_ind_R, new_keys_R = self._processing_terms(
                        term_R, previous_states_ind
                    )
                    var_ind_L, shape_L = term_L
                    keys = keys + new_keys_R
                else:
                    var_ind_L, shape_L = term_L
                    var_ind_R, shape_R = term_R

                # checking shapes and creating newshape
                if token == ".":
                    if shape_L != shape_R:
                        raise ValueError(
                            f"Operands {term_R} and {term_L} do not have same shape"
                        )
                    newshape = shape_R
                elif token == "*":
                    newshape = tuple(list(shape_L) + list(shape_R))

                # creating a new iterator with all indices for the current operation
                # and pushing it to the stack
                pushval = (op[token](var_ind_L, var_ind_R), newshape)
                stack.append(pushval)

        # when everything is processed it should be one element in the stack
        # that contains iterator with variable indices after splitting for all keys
        var_ind = stack.pop()
        if isinstance(var_ind, tuple):
            var_ind = var_ind[0]

        return var_ind, keys

    def _processing_terms(self, term, previous_states_ind):
        """processing a specific term to get new keys from the term,
        an iterator with variable indices and matching keys
        """
        if term.startswith("_"):
            var_ind, new_keys = previous_states_ind[term]
            shape = (len(var_ind),)
        elif term in self.inner_inputs:
            shape, var_ind = self._inner_splits(term)
            new_keys = self.inner_inputs[term].keys_final + [term]
        else:
            shape, counts = self._split_shape(term)
            var_ind = range(sum(counts))
            new_keys = [term]

        return shape, var_ind, new_keys

    def _single_op_splits(self, op_single):
        """splits function if splitter is a singleton"""
        if op_single in self.inner_inputs:
            _, val = self._inner_splits(op_single)
            return val, self.inner_inputs[op_single].keys_final + [op_single]
        _, counts = self._split_shape(op_single)
        return op["*"](range(sum(counts))), [op_single]

    def _split_shape(self, term):
        """The shape of an input's items and the item count of each of its elements.
        The shape is the nested shape when the input is rectangular, else
        ``(item counts,)``, so that elements of different lengths are all split"""
        if grouping := self.groupings.get(term):
            return (grouping.count,), [1] * grouping.count
        ndim = self.container_ndim_all.get(term, 1)
        shape = input_shape(self.inputs[term], container_ndim=ndim)
        counts = [
            len(list(flatten([value], max_depth=ndim))) for value in self.inputs[term]
        ]
        if prod(shape) != sum(counts) or len(set(counts)) > 1:
            shape = (tuple(counts),)
        return shape, counts

    def _inner_splits(self, term):
        """The shape and the ``(upstream index, item index)`` pairs of an inner input"""
        shape, counts = self._split_shape(term)
        outer = itertools.chain.from_iterable(
            itertools.repeat(x, n)
            for x, n in zip(self.inner_inputs[term].ind_l, counts)
        )
        return shape, op["."](outer, range(sum(counts)))

    def _get_element(self, value: ty.Any, field_name: str, ind: int) -> ty.Any:
        """
        Extracting element of the inputs taking into account
        container dimension of the specific element that can be set in self.state.container_ndim.
        If input name is not in container_ndim, it is assumed that the input values has
        a container dimension of 1, so only the most outer dim will be used for splitting.

        Parameters
        ----------
        value : Any
            inputs of the job
        field_name : str
            name of the input field
        ind : int
            index of the element

        Returns
        -------
        Any
            specific element of the input field
        """
        if f"{self.name}.{field_name}" in self.container_ndim_all:
            return list(
                flatten(
                    ensure_list(value),
                    max_depth=self.container_ndim_all[f"{self.name}.{field_name}"],
                )
            )[ind]
        else:
            return value[ind]


def splitter2rpn(splitter, other_states=None, state_fields=True):
    """
    Translate user-provided splitter into *reverse polish notation*.

    The reverse polish notation is imposed by :class:`~pydra.engine.state.State`.

    Parameters
    ----------
    splitter :
        splitter (standard form)
    other_states :
        other states that are connected to the state
    state_fields : :obj:`bool`
        if False the splitter from the previous states are unwrapped

    """
    if not splitter:
        return []
    output_splitter = []
    _ordering(
        deepcopy(splitter),
        i=0,
        output_splitter=output_splitter,
        other_states=deepcopy(other_states),
        state_fields=state_fields,
    )
    return output_splitter


def _ordering(
    el, i, output_splitter, current_sign=None, other_states=None, state_fields=True
):
    """Get a proper order of fields and signs (used by splitter2rpn)."""
    if type(el) is tuple:
        # checking if the splitter dont contain splitter from previous nodes
        # i.e. has str "_NA", etc.
        if len(el) == 1:
            # treats .split(("x",)) like .split("x")
            el = el[0]
            _ordering(el, i, output_splitter, current_sign, other_states, state_fields)
        else:
            if type(el[0]) is str and el[0].startswith("_"):
                node_nm = el[0][1:]
                if node_nm not in other_states and state_fields:
                    raise PydraStateError(
                        "can't ask for splitter from {}, other nodes that are connected: {}".format(
                            node_nm, other_states.keys()
                        )
                    )
                elif state_fields:
                    splitter_mod = add_name_splitter(
                        splitter=other_states[node_nm][0].splitter_final, name=node_nm
                    )
                    el = (splitter_mod, el[1])
                    if other_states[node_nm][0].other_states:
                        other_states.update(other_states[node_nm][0].other_states)
            if type(el[1]) is str and el[1].startswith("_"):
                node_nm = el[1][1:]
                if node_nm not in other_states and state_fields:
                    raise PydraStateError(
                        "can't ask for splitter from {}, other nodes that are connected: {}".format(
                            node_nm, other_states.keys()
                        )
                    )
                elif state_fields:
                    splitter_mod = add_name_splitter(
                        splitter=other_states[node_nm][0].splitter_final, name=node_nm
                    )
                    el = (el[0], splitter_mod)
                    if other_states[node_nm][0].other_states:
                        other_states.update(other_states[node_nm][0].other_states)
            _iterate_list(
                el,
                ".",
                other_states,
                output_splitter=output_splitter,
                state_fields=state_fields,
            )
    elif type(el) is list:
        if len(el) == 1:
            # treats .split(["x"]) like .split("x")
            el = el[0]
            _ordering(el, i, output_splitter, current_sign, other_states, state_fields)
        else:
            if type(el[0]) is str and el[0].startswith("_"):
                node_nm = el[0][1:]
                if node_nm not in other_states and state_fields:
                    raise PydraStateError(
                        "can't ask for splitter from {}, other nodes that are connected: {}".format(
                            node_nm, other_states.keys()
                        )
                    )
                elif state_fields:
                    splitter_mod = add_name_splitter(
                        splitter=other_states[node_nm][0].splitter_final, name=node_nm
                    )
                    el[0] = splitter_mod
                    if other_states[node_nm][0].other_states:
                        other_states.update(other_states[node_nm][0].other_states)
            if type(el[1]) is str and el[1].startswith("_"):
                node_nm = el[1][1:]
                if node_nm not in other_states and state_fields:
                    raise PydraStateError(
                        "can't ask for splitter from {}, other nodes that are connected: {}".format(
                            node_nm, other_states.keys()
                        )
                    )
                elif state_fields:
                    splitter_mod = add_name_splitter(
                        splitter=other_states[node_nm][0].splitter_final, name=node_nm
                    )
                    el[1] = splitter_mod
                    if other_states[node_nm][0].other_states:
                        other_states.update(other_states[node_nm][0].other_states)
            _iterate_list(
                el,
                "*",
                other_states,
                output_splitter=output_splitter,
                state_fields=state_fields,
            )
    elif type(el) is str:
        if el.startswith("_"):
            node_nm = el[1:]
            if node_nm not in other_states and state_fields:
                raise PydraStateError(
                    "can't ask for splitter from {}, other nodes that are connected: {}".format(
                        node_nm, other_states.keys()
                    )
                )
            elif state_fields:
                splitter_mod = add_name_splitter(
                    splitter=other_states[node_nm][0].splitter_final, name=node_nm
                )
                el = splitter_mod
                if other_states[node_nm][0].other_states:
                    other_states.update(other_states[node_nm][0].other_states)
        if type(el) is str:
            output_splitter.append(el)
        elif type(el) is tuple:
            _iterate_list(
                el,
                ".",
                other_states,
                output_splitter=output_splitter,
                state_fields=state_fields,
            )
        elif type(el) is list:
            _iterate_list(
                el,
                "*",
                other_states,
                output_splitter=output_splitter,
                state_fields=state_fields,
            )
    else:
        raise PydraStateError("splitter has to be a string, a tuple or a list")
    if i > 0:
        output_splitter.append(current_sign)


def _iterate_list(element, sign, other_states, output_splitter, state_fields=True):
    """Iterate over list (used in the splitter2rpn to get recursion)."""
    for i, el in enumerate(element):
        _ordering(
            deepcopy(el),
            i,
            current_sign=sign,
            other_states=other_states,
            output_splitter=output_splitter,
            state_fields=state_fields,
        )


def converter_groups_to_input(group_for_inputs):
    """
    Return fields for each axis and number of all groups.

    Requires having axes for all the input fields.

    Parameters
    ----------
    group_for_inputs :
        specified axes (groups) for each input

    """
    input_for_axis = {}
    ngr = 0
    for inp, grs in group_for_inputs.items():
        for gr in ensure_list(grs):
            if gr in input_for_axis.keys():
                input_for_axis[gr].append(inp)
            else:
                ngr += 1
                input_for_axis[gr] = [inp]
    return input_for_axis, ngr


def remove_inp_from_splitter_rpn(splitter_rpn, inputs_to_remove):
    """
    Remove inputs due to combining.

    Mutates a splitter.

    Parameters
    ----------
    splitter_rpn :
        The splitter in reverse polish notation
    inputs_to_remove :
        input names that should be removed from the splitter

    """
    splitter_rpn_copy = splitter_rpn.copy()
    # reverting order
    splitter_rpn_copy.reverse()
    stack_inp = []
    stack_sgn = []
    from_last_sign = []
    for ii, el in enumerate(splitter_rpn_copy):
        # element is a sign
        if el == "." or el == "*":
            stack_sgn.append((ii, el))
            from_last_sign.append(0)
        # it's an input but not to remove
        elif el not in inputs_to_remove:
            if from_last_sign:
                from_last_sign[-1] += 1
            stack_inp.append((ii, el))
        # it'a an input that should be removed
        else:
            if not from_last_sign:
                pass
            elif from_last_sign[-1] <= 1:
                stack_sgn.pop()
                from_last_sign.pop()
            else:
                stack_sgn.pop(-1 * from_last_sign.pop())

    # creating the final splitter_rpn after combining
    remaining_elements = stack_sgn + stack_inp
    remaining_elements.sort(reverse=True)
    splitter_rpn_combined = [el for (i, el) in remaining_elements]
    return splitter_rpn_combined


def rpn2splitter(splitter_rpn):
    """
    Convert from splitter_rpn to splitter.

    Recurrent algorithm to perform the conversion.
    Every time combines pairs of input in one input,
    ends when the length is one.

    Parameters
    ----------
    splitter_rpn :
        splitter in reverse polish notation

    Returns
    -------
    splitter :
        splitter in the standard/original form

    """
    if splitter_rpn == []:
        return None
    if len(splitter_rpn) == 1:
        return splitter_rpn[0]

    splitter_rpn_copy = splitter_rpn.copy()
    signs = [".", "*"]
    splitter_modified = []

    while splitter_rpn_copy:
        el = splitter_rpn_copy.pop()
        # element is a sign
        if el in signs:
            if (
                splitter_rpn_copy[-1] not in signs
                and splitter_rpn_copy[-2] not in signs
            ):
                right, left = splitter_rpn_copy.pop(), splitter_rpn_copy.pop()
                if el == ".":
                    splitter_modified.append((left, right))
                elif el == "*":
                    splitter_modified.append([left, right])
            else:
                splitter_modified.append(el)
        else:
            splitter_modified.append(el)

    # reversing the list and combining more
    splitter_modified.reverse()
    return rpn2splitter(splitter_modified)


@dataclass(frozen=True)
class Grouping:
    """The groups of the elements of a split field: ``positions[i]`` is the group of
    element ``i``; every group ``0..count-1`` has an element"""

    field: str
    positions: tuple[int, ...]

    def __post_init__(self):
        positions = tuple(self.positions)
        if not all(
            isinstance(p, numbers.Integral) and not isinstance(p, bool)
            for p in positions
        ) or set(positions) != set(range(len(set(positions)))):
            raise PydraStateError(
                f"positions grouping {self.field!r} must be integers in which every "
                f"value 0..n-1 occurs, not {list(positions)}"
            )
        object.__setattr__(self, "positions", tuple(int(p) for p in positions))

    @cached_property
    def axis(self) -> str:
        return group_axis(self.field, self.positions)

    @property
    def count(self) -> int:
        return len(set(self.positions))

    def position(self, element: int) -> int:
        """The group of ``element``"""
        return self.positions[element]

    def members(self, group: int) -> list[int]:
        """The elements of ``group``, in element order"""
        return [i for i, p in enumerate(self.positions) if p == group]


def group_axis(field: str, positions: ty.Sequence[int]) -> str:
    """The name of the axis a combiner grouping ``field`` by ``positions`` puts in its
    place"""
    from pydra.utils.hash import hash_function

    return f"{field}@{hash_function(tuple(positions))}"


def inner_grouping_error(name: str, fields: list[str]) -> "PydraStateError":
    return PydraStateError(
        f"{name!r} groups {fields}, which split an upstream output: its item counts "
        "differ per element, so positions have no meaning"
    )


def grouping_length_error(name: str, grouping: Grouping, n: int) -> "PydraStateError":
    return PydraStateError(
        f"{name!r} groups {grouping.field!r} by {len(grouping.positions)} positions, "
        f"but it has {n} elements"
    )


def _reads_upstream(splitter: ty.Any) -> bool:
    """Whether a splitter names an upstream state (a ``_<node>`` term)"""
    if isinstance(splitter, str):
        return splitter.startswith("_")
    return any(_reads_upstream(s) for s in splitter or ())


def check_scalar_lineage(state: "State") -> None:
    """Refuse a scalar splitter whose operands hold different axes of one lineage (a
    group axis and the field it groups, or two groupings of one field): they have no
    positional pairing"""
    groupings = state.groupings
    if not groupings:
        return

    def root(axis: str) -> str:
        while axis in groupings:
            axis = groupings[axis].field
        return axis

    def axes(term: str) -> set[str]:
        if term.startswith("_") and term[1:] in state.other_states:
            return set(rpn_terms(state.other_states[term[1:]][0].splitter_rpn_final))
        return {term}

    for left, right in scalar_operands(state.splitter_rpn_compact, lambda t: t):
        held_l = set().union(*(axes(t) for t in left))
        held_r = set().union(*(axes(t) for t in right))
        for a in held_l:
            for b in held_r:
                if a != b and root(a) == root(b):
                    raise PydraStateError(
                        f"{state.name!r} zips {a!r} with {b!r}, different axes of one "
                        "lineage (a grouping and its source): they have no positional "
                        "pairing"
                    )


def add_name_combiner(combiner, name):
    """adding a node's name to each field from the combiner"""
    combiner_changed = []
    for comb in combiner:
        if "." not in comb:
            combiner_changed.append(f"{name}.{comb}")
        else:
            combiner_changed.append(comb)
    return combiner_changed


def entry_key(field: str, position: int) -> str:
    """The name a node's state gives the lazy field at leaf ``position`` inside the value
    of input ``field``"""
    return f"{field}[{position}]"


def add_name_splitter(
    splitter: ty.Union[str, ty.List[str], ty.Tuple[str, ...], None], name: str
) -> ty.Optional[ty.List[str]]:
    """adding a node's name to each field from the splitter"""
    if isinstance(splitter, str):
        return _add_name([splitter], name)[0]
    elif isinstance(splitter, list):
        return _add_name(list(splitter), name)
    elif isinstance(splitter, tuple):
        return tuple(_add_name(list(splitter), name))
    else:
        return None


def _add_name(mlist, name):
    """adding anem to each element from the list"""
    for i, elem in enumerate(mlist):
        if isinstance(elem, str):
            if "." in elem or elem.startswith("_"):
                pass
            else:
                mlist[i] = f"{name}.{mlist[i]}"
        elif isinstance(elem, list):
            mlist[i] = _add_name(elem, name)
        elif isinstance(elem, tuple):
            mlist[i] = list(elem)
            mlist[i] = _add_name(mlist[i], name)
            mlist[i] = tuple(mlist[i])
    return mlist


def flatten(vals, cur_depth=0, max_depth=None):
    """Flatten a list of values."""
    if max_depth is None:
        max_depth = len(list(input_shape(vals)))
    values = []
    if cur_depth >= max_depth:
        values.append([vals])
    else:
        for val in vals:
            if isinstance(val, (list, tuple)):
                values.append(flatten(val, cur_depth + 1, max_depth))
            else:
                values.append([val])
    return itertools.chain.from_iterable(values)


def iter_splits(iterable, keys):
    """Generate splits."""
    for iter in list(iterable):
        yield dict(zip(keys, list(flatten(iter, max_depth=1000))))


def input_shape(inp, container_ndim=1):
    """Get input shape, depends on the container dimension, if not specify it is assumed to be 1"""
    # TODO: have to be changed for inner splitter (sometimes different length)
    container_ndim -= 1
    shape = [len(inp)]
    last_shape = None
    for value in inp:
        if isinstance(value, list) and container_ndim > 0:
            cur_shape = input_shape(value, container_ndim)
            if last_shape is None:
                last_shape = cur_shape
            elif last_shape != cur_shape:
                last_shape = None
                break
        else:
            last_shape = None
            break
    if last_shape is not None:
        shape.extend(last_shape)
    return tuple(shape)


def splits_groups(splitter_rpn, combiner=None, inner_inputs=None, grouped=None):
    """splits inputs to groups (axes) and creates stacks for these groups
    This is used to specify which input can be combined.
    """
    if not splitter_rpn:
        return [], {}, [], []
    stack = []
    keys = []
    groups = {}
    group_count = None
    if not combiner:
        combiner = []
    if inner_inputs:
        previous_states_ind = {
            f"_{v.name}": v.keys_final for v in inner_inputs.values()
        }
        inner_inputs = {k: v for k, v in inner_inputs.items() if k in splitter_rpn}
    else:
        previous_states_ind = {}
        inner_inputs = {}

    # when splitter is a single element (no operators)
    if len(splitter_rpn) == 1:
        op_single = splitter_rpn[0]
        return _single_op_splits_groups(
            op_single, combiner, inner_inputs, groups, grouped
        )

    # len(splitter_rpn) > 1
    # iterating splitter_rpn
    for token in splitter_rpn:
        if token in [".", "*"]:
            terms = {}
            terms["R"] = stack.pop()
            terms["L"] = stack.pop()

            # checking if opL/R are strings
            trm_str = {"L": False, "R": False}
            oldgroups = {}

            for lr in ["L", "R"]:
                if isinstance(terms[lr], str):
                    trm_str[lr] = True
                else:
                    oldgroups[lr] = terms[lr]

            if token == ".":
                if all(trm_str.values()):
                    if group_count is None:
                        group_count = 0
                    else:
                        group_count += 1
                    oldgroup = groups[terms["L"]] = groups[terms["R"]] = group_count
                elif trm_str["R"]:
                    groups[terms["R"]] = oldgroups["L"]
                    oldgroup = oldgroups["L"]
                elif trm_str["L"]:
                    groups[terms["L"]] = oldgroups["R"]
                    oldgroup = oldgroups["R"]
                else:
                    if len(ensure_list(oldgroups["L"])) != len(
                        ensure_list(oldgroups["R"])
                    ):
                        raise ValueError(
                            "Operands do not have same shape "
                            "(left one is {}d and right one is {}d.".format(
                                len(ensure_list(oldgroups["L"])),
                                len(ensure_list(oldgroups["R"])),
                            )
                        )
                    oldgroup = oldgroups["L"]
                    # dj: changing axes for Right part of the scalar op.
                    for k, v in groups.items():
                        if v in ensure_list(oldgroups["R"]):
                            groups[k] = ensure_list(oldgroups["L"])[
                                ensure_list(oldgroups["R"]).index(v)
                            ]
            else:  # if token == "*":
                if all(trm_str.values()):
                    if group_count is None:
                        group_count = 0
                    else:
                        group_count += 1
                    groups[terms["L"]] = group_count
                    group_count += 1
                    groups[terms["R"]] = group_count
                    oldgroup = [groups[terms["L"]], groups[terms["R"]]]
                elif trm_str["R"]:
                    group_count += 1
                    groups[terms["R"]] = group_count
                    oldgroup = ensure_list(oldgroups["L"]) + [groups[terms["R"]]]
                elif trm_str["L"]:
                    group_count += 1
                    groups[terms["L"]] = group_count
                    oldgroup = [groups[terms["L"]]] + ensure_list(oldgroups["R"])
                else:
                    oldgroup = ensure_list(oldgroups["L"]) + ensure_list(oldgroups["R"])

            # creating list of keys
            if trm_str["L"]:
                if terms["L"].startswith("_"):
                    keys = previous_states_ind[terms["L"]] + keys
                else:
                    keys.insert(0, terms["L"])
            if trm_str["R"]:
                if terms["R"].startswith("_"):
                    keys += previous_states_ind[terms["R"]]
                else:
                    keys.append(terms["R"])

            pushgroup = oldgroup
            stack.append(pushgroup)

        else:  # name of one of the inputs
            stack.append(token)

    groups_stack = stack.pop()
    if isinstance(groups_stack, int):
        groups_stack = [groups_stack]
    if inner_inputs:
        groups_stack = [[], groups_stack]
    else:
        groups_stack = [groups_stack]

    if combiner:
        (
            keys_final,
            groups_final,
            groups_stack_final,
            combiner_all,
        ) = combine_final_groups(combiner, groups, groups_stack, keys, grouped)
        return keys_final, groups_final, groups_stack_final, combiner_all
    else:
        return keys, groups, groups_stack, []


def _single_op_splits_groups(op_single, combiner, inner_inputs, groups, grouped=None):
    """splits_groups function if splitter is a singleton"""
    if op_single in inner_inputs:
        # TODO: have to be changed if differ length
        # TODO: i think I don't want to add here from left part
        # keys = inner_inputs[op_single].keys_final + [op_single]
        keys = [op_single]
        groups[op_single], groups_stack = 0, [[], [0]]
    else:
        keys = [op_single]
        groups[op_single], groups_stack = 0, [[0]]
    if combiner:
        if combiner == [op_single]:
            if axis := (grouped or {}).get(op_single):
                return [axis], {axis: 0}, [[0]], combiner
            return [], {}, [], combiner
        else:
            # TODO: probably not needed, should be already check by st.combiner_validation
            raise PydraStateError(
                f"all fields from the combiner have to be in splitter_rpn: {[op_single]}, "
                f"but combiner: {combiner} is set"
            )
    else:
        return keys, groups, groups_stack, []


def combine_final_groups(combiner, groups, groups_stack, keys, grouped=None):
    """Combine the final groups; each field in ``grouped`` keeps its group, under its
    group axis"""
    grouped = {f: a for f, a in (grouped or {}).items() if f in combiner}
    input_for_groups, _ = converter_groups_to_input(groups)
    combiner_all = []
    for comb in combiner:
        for gr in ensure_list(groups[comb]):
            combiner_all += input_for_groups[gr]
    combiner_all = list(set(combiner_all))
    combiner_all.sort()

    # groups that were removed (so not trying to remove twice)
    grs_removed = []
    groups_stack_final = deepcopy(groups_stack)
    for comb in combiner:
        if comb in grouped:
            continue
        grs = groups[comb]
        for gr in ensure_list(grs):
            if gr in groups_stack_final[-1]:
                grs_removed.append(gr)
                groups_stack_final[-1].remove(gr)
            elif gr in grs_removed:
                pass
            else:
                raise PydraStateError(
                    "input {} not ready to combine, you have to combine {} "
                    "first".format(comb, groups_stack[-1])
                )
    groups_final = {inp: gr for (inp, gr) in groups.items() if inp not in combiner_all}
    groups_final.update({axis: groups[f] for f, axis in grouped.items()})
    gr_final = set()
    for el in groups_final.values():
        gr_final.update(ensure_list(el))
    gr_final = list(gr_final)
    map_gr_nr = {nr: i for (i, nr) in enumerate(sorted(gr_final))}
    groups_final_map = {}
    for inp, gr in groups_final.items():
        if isinstance(gr, int):
            groups_final_map[inp] = map_gr_nr[gr]
        elif isinstance(gr, list):
            groups_final_map[inp] = [map_gr_nr[el] for el in gr]
        else:
            raise Exception("gr should be an int or a list, something wrong")
    for i, groups_l in enumerate(groups_stack_final):
        groups_stack_final[i] = [map_gr_nr[gr] for gr in groups_l]

    keys_final = [
        grouped.get(key, key)
        for key in keys
        if key not in combiner_all or key in grouped
    ]
    # TODO: not sure if I have to calculate and return keys, groups, groups_stack
    return keys_final, groups_final_map, groups_stack_final, combiner_all


def map_splits(split_iter, inputs, container_ndim=None):
    """generate a dictionary of inputs prescribed by the splitter."""
    if container_ndim is None:
        container_ndim = {}
    for split in split_iter:
        yield {
            k: list(
                flatten(ensure_list(inputs[k]), max_depth=container_ndim.get(k, None))
            )[v]
            for k, v in split.items()
        }


def inputs_types_to_dict(name, inputs):
    """Convert type.Inputs to dictionary."""
    # dj: any better option?
    input_names = [field for field in attrs_values(inputs) if field != "_func"]
    inputs_dict = {}
    for field in input_names:
        inputs_dict[f"{name}.{field}"] = getattr(inputs, field)
    return inputs_dict


def unwrap_splitter(
    splitter: ty.Union[str, ty.List[str], ty.Tuple[str, ...]],
) -> ty.Iterable[str]:
    """Unwraps a splitter into a flat list of fields that are split over, i.e.
    [("a", "b"), "c"] -> ["a", "b", "c"]

    Parameters
    ----------
    splitter: str or list[str] or tuple[str, ...]
        the splitter task to unwrap

    Returns
    -------
    unwrapped : ty.Iterable[str]
        the field names listed in the splitter
    """
    if isinstance(splitter, str):
        return [splitter]
    else:
        return itertools.chain(*(unwrap_splitter(s) for s in splitter))


class PydraStateError(Exception):
    """Custom error for Pydra State"""

    def __init__(self, value):
        self.value = value

    def __str__(self):
        return str(self.value)


op = {".": zip, "*": itertools.product}


# Partial expansion (proposal 0001 §3.1 step 2): the index algebra a node that splits
# over an upstream output uses to expand one block at a time. A coordinate is held per
# *path*, a tuple naming a splitter field through the prev-state terms that lead to it
# (``("_A", "A.x")`` is field ``A.x`` reached through the prev-state term ``_A``), so
# that the same upstream field reached through two terms keeps two coordinates.


class Entry:
    """One candidate element while a splitter is evaluated

    Attributes
    ----------
    fields : dict
        The coordinate of each path, in the order the splitter is evaluated
    values : dict
        The value of each of the node's own split inputs, keyed ``"<node>.<input>"``
    terms : dict
        The final key of each upstream node read through a prev-state term
    """

    __slots__ = ("fields", "values", "terms")

    def __init__(self, fields: dict, values: dict, terms: dict):
        self.fields = fields
        self.values = values
        self.terms = terms

    def merge(self, other: "Entry") -> "Entry":
        return Entry(
            {**self.fields, **other.fields},
            {**self.values, **other.values},
            {**self.terms, **other.terms},
        )


def rpn_terms(rpn: ty.Sequence[str]) -> list[str]:
    """The operands of a splitter in RPN, in order"""
    return [t for t in rpn if t not in (".", "*")]


def expand_rpn(rpn: ty.Sequence[str], entries: dict[str, list[Entry]]) -> list[Entry]:
    """Evaluate a splitter in RPN over the entries of each of its terms.

    ``*`` is an outer product with the left operand outer, ``.`` pairs the entries of
    its operands, which must be equally many. The result is in the order today's
    ``State.splits`` enumerates the same splitter.
    """
    if not rpn:
        return [Entry({}, {}, {})]
    stack: list[list[Entry]] = []
    for token in rpn:
        if token == "*":
            right, left = stack.pop(), stack.pop()
            stack.append([a.merge(b) for a in left for b in right])
        elif token == ".":
            right, left = stack.pop(), stack.pop()
            if len(left) != len(right):
                raise PydraStateError(
                    f"Operands of a scalar splitter do not have the same length "
                    f"({len(left)} and {len(right)})"
                )
            stack.append([a.merge(b) for a, b in zip(left, right)])
        else:
            stack.append(entries[token])
    (result,) = stack
    return result


def scalar_operands(
    rpn: ty.Sequence[str], tag: ty.Callable[[str], str]
) -> ty.Iterator[tuple[set[str], set[str]]]:
    """The tags of the two operands of every ``.`` of a splitter in RPN"""
    stack: list[set[str]] = []
    for token in rpn:
        if token in (".", "*"):
            right, left = stack.pop(), stack.pop()
            if token == ".":
                yield left, right
            stack.append(left | right)
        else:
            stack.append({tag(token)})


def compatible(fields: dict, assignment: dict) -> bool:
    """Whether two partial coordinate assignments agree on every path they share"""
    return all(assignment[p] == c for p, c in fields.items() if p in assignment)


def is_sequence(value: ty.Any) -> bool:
    """Whether an upstream value is split into its items; any other value is one
    element"""
    return isinstance(value, (list, tuple))
