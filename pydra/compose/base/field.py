import typing as ty
import enum
from typing import Self
import attrs.validators
from attrs.converters import default_if_none
from fileformats.core import to_mime
from fileformats.generic import File, FileSet
from pydra.utils.typing import (
    TypeParser,
    is_truthy_falsy,
    is_type,
    is_union,
    strip_annotated,
)
from pydra.utils.general import get_fields, wrap_text
from pydra.utils.hash import hash_if_set_field
import attrs

if ty.TYPE_CHECKING:
    from .task import Task


class _Empty(enum.Enum):

    NO_DEFAULT = enum.auto()

    def __repr__(self):
        return "NO_DEFAULT"

    def __bool__(self):
        return False


NO_DEFAULT = _Empty.NO_DEFAULT  # To provide a blank placeholder for the default field


def convert_default_value(value: ty.Any, self_: "Field") -> ty.Any:
    """Ensure the default value has been coerced into the correct type"""
    if value is NO_DEFAULT or isinstance(value, attrs.Factory):
        return value
    if self_.type is ty.Callable and isinstance(value, ty.Callable):
        return value
    if isinstance(self_, Out) and TypeParser.contains_type(FileSet, self_.type):
        return value
    return TypeParser[self_.type](self_.type, label=self_.name)(value)


def allowed_values_converter(value: ty.Iterable[str] | None) -> list[str] | None:
    """Ensure the allowed_values field is a list of strings or None"""
    if value is None:
        return None
    return list(value)


@attrs.define
class Requirement:
    """Define a requirement for a task input field

    Parameters
    ----------
    name : str
        The name of the input field that is required
    allowed_values : list[str], optional
        The allowed values for the input field that is required, if not provided any
        value is allowed
    """

    name: str
    allowed_values: list[str] | None = attrs.field(
        default=None, converter=allowed_values_converter
    )

    def satisfied(self, inputs: "Task") -> bool:
        """Check if the requirement is satisfied by the inputs"""
        value = getattr(inputs, self.name)
        field = {f.name: f for f in get_fields(inputs)}[self.name]
        if value is None or field.type is bool and value is False:
            return False
        if self.allowed_values is None:
            return True
        return value in self.allowed_values

    @classmethod
    def parse(cls, value: ty.Any) -> Self:
        if isinstance(value, Requirement):
            return value
        elif isinstance(value, str):
            return Requirement(value)
        elif isinstance(value, tuple):
            name, allowed_values = value
            if isinstance(allowed_values, str) or not isinstance(
                allowed_values, ty.Collection
            ):
                raise ValueError(
                    f"allowed_values must be a collection of strings, not {allowed_values}"
                )
            return Requirement(name, allowed_values)
        else:
            raise ValueError(
                f"Requirements must be a input field name, a tuple of an input field "
                f"name and allowed values or a Requirement object, not {value!r}"
            )

    def __str__(self):
        if not self.allowed_values:
            return self.name
        return f"{self.name}(" + ",".join(repr(v) for v in self.allowed_values) + ")"


def requirements_converter(value: ty.Any) -> list[Requirement]:
    """Ensure the requires field is a list of Requirement objects"""
    if isinstance(value, Requirement):
        return [value]
    elif isinstance(value, (str, tuple)):
        try:
            return [Requirement.parse(value)]
        except ValueError as e:
            e.add_note(
                f"Parsing requirements specification {value!r} as a single requirement"
            )
            raise e
    try:
        return [Requirement.parse(v) for v in value]
    except ValueError as e:
        e.add_note(
            f"Parsing requirements specification {value!r} as a set of concurrent "
            "requirements (i.e. logical AND)"
        )
        raise e


@attrs.define
class RequirementSet:
    """Define a set of requirements for a task input field, all of which must be satisfied"""

    requirements: list[Requirement] = attrs.field(
        factory=list,
        converter=requirements_converter,
    )

    def satisfied(self, inputs: "Task") -> bool:
        """Check if all the requirements are satisfied by the inputs"""
        return all(req.satisfied(inputs) for req in self.requirements)

    def __str__(self):
        if len(self.requirements) == 1:
            return str(self.requirements[0])
        return "+".join(str(r) for r in self.requirements)

    def __iter__(self):
        return iter(self.requirements)

    def __iadd__(self, other: "RequirementSet | list[Requirement]") -> "RequirementSet":
        self.requirements.extend(requirements_converter(other))
        return self


def requires_converter(
    value: (
        str
        | ty.Collection[
            Requirement | str | ty.Collection[str | tuple[str, ty.Collection[ty.Any]]]
        ]
    ),
) -> list[RequirementSet]:
    """Ensure the requires field is a tuple of tuples"""
    if isinstance(value, (str, tuple, Requirement)):
        try:
            return [RequirementSet(value)]
        except ValueError as e:
            e.add_note(
                f"Parsing requirements set specification {value!r} as a single requirement set"
            )
            raise e
    try:
        return [RequirementSet(v) for v in value]
    except ValueError as e:
        e.add_note(
            f"Parsing requirements set specification {value!r} as a set of alternative "
            "requirements (i.e. logical OR)"
        )
        raise e


class Unfilled(enum.Enum):
    """The ``fill`` of a field that does not fill absent values."""

    NO_FILL = "no fill"


def _strip_type(type_: ty.Any, self: "Field") -> ty.Any:
    """Strip the metadata of an annotated type, recording a ``ProvidedBy`` marker as the
    field's ``provided`` and ``provider_keyed``"""
    type_ = default_if_none(ty.Any)(type_)
    if ty.get_origin(type_) is ty.Annotated:
        from pydra.engine.resident import ProvidedBy

        for meta in type_.__metadata__:
            if isinstance(meta, ProvidedBy):
                if self.provided not in (None, meta.name):
                    raise ValueError(
                        f"Field is provided by {self.provided!r} but its type names "
                        f"{meta.name!r}"
                    )
                self.provided = meta.name
                self.provider_keyed = self.provider_keyed and meta.keyed
    return strip_annotated(type_)


class UnkeyedInputError(ValueError):
    """An input declared ``keyed=False`` on a kind of task whose inputs can change the
    result through a path the checksum would not see."""


def is_keyed(task: "Task | type[Task]", field: "Field") -> bool:
    """Whether ``field``'s value enters the checksum of ``task``: always, unless the kind
    of task accepts unkeyed inputs (a Python task) and ``field`` is declared unkeyed"""
    return task._unkeyed_refusal is not None or getattr(field, "keyed", True)


@attrs.define(kw_only=True)
class Field:
    """Base class for input and output fields to tasks

    Parameters
    ----------
    name: str, optional
        The name of the field, used when specifying a list of fields instead of a mapping
    type: type, optional
        The type of the field, by default it is Any
        from name to field, by default it is None
    default : Any, optional
        the default value for the field, by default it is NO_DEFAULT
    help: str, optional
        A short description of the input field.
    requires: str | list[str | list[str] | Requirement], optional
        The input fields that are required to be provided, along with the optional allowed
        values, that are required together with the field. Can be provided
        as a single name, a collection of names, a collection of collections of names,
        or a collection of collection of name/allowed values pairs.
    converter: callable, optional
        The converter for the field passed through to the attrs.field, by default it is None
    validator: callable | iterable[callable], optional
        The validator(s) for the field passed through to the attrs.field, by default it is None
    hash_eq: bool, optional
        Whether to use the hash of the value for equality comparison, by default it is False
    provided: str, optional
        The name of the provider of the field's value (RFC 0005 section 3.1): the field's
        value is the spec, hashed like any input, and the task function receives the
        state the provider loads from it. ``Provided[T, name]`` is the same marker
    provider_keyed: bool, optional
        Whether the provider's name enters the identity record, by default True;
        ``Annotated[T, ProvidedBy(name, keyed=False)]`` is the same marker
    """

    name: str | None = None
    # Hashed with the field only when not its default (see `pydra.utils.hash`), so the hash
    # of a field that is not provided is as it was
    provided: str | None = hash_if_set_field(None)
    provider_keyed: bool = hash_if_set_field(True)
    type: ty.Type[ty.Any] = attrs.field(
        validator=is_type,
        default=ty.Any,
        # The metadata of annotated types isn't used, beyond a ``ProvidedBy`` marker,
        # which names the field's provider, see `strip_annotated`
        converter=attrs.Converter(_strip_type, takes_self=True),
    )
    default: ty.Any = attrs.field(
        default=NO_DEFAULT,
        converter=attrs.Converter(convert_default_value, takes_self=True),
    )
    # documentation: attrs equality sees it, the identity of a task does not (see
    # `pydra.utils.hash.hashed_attribute`)
    help: str = attrs.field(default="", metadata={"pydra.documentation": True})
    requires: list[RequirementSet] = attrs.field(
        factory=list, converter=requires_converter
    )
    converter: ty.Callable[..., ty.Any] | None = None
    validator: ty.Callable[..., bool] | None = None
    hash_eq: bool = False

    @provided.validator
    def _provider_named(self, _attribute, value) -> None:
        if value is not None:
            from pydra.engine.resident import check_provider_name

            check_provider_name(value)

    def requirements_satisfied(self, inputs: "Task") -> bool:
        """Check if all the requirements are satisfied by the inputs"""
        return any(req.satisfied(inputs) for req in self.requires)

    @property
    def mandatory(self):
        return self.default is NO_DEFAULT

    @requires.validator
    def _requires_validator(self, _, value):
        if value and not is_truthy_falsy(self.type):
            raise ValueError(
                f"Fields with requirements must be of optional (i.e. in union "
                f"with None) or truthy/falsy type, not type {self.type} ({self!r})"
            )

    def markdown_listing(
        self, line_width: int = 79, help_indent: int = 4, **kwargs
    ) -> str:
        """Get the listing for the field in markdown-like format

        Parameters
        ----------
        line_width: int
            The maximum line width for the output, by default it is 79
        help_indent: int
            The indentation for the help text, by default it is 4

        Returns
        -------
        str
            The listing for the field in markdown-like format
        """

        def type_to_str(type_: ty.Type[ty.Any]) -> str:
            if type_ is type(None):
                return "None"
            if is_union(type_):
                return " | ".join(
                    type_to_str(t) for t in ty.get_args(type_) if t is not None
                )
            try:
                type_str = to_mime(type_, official=False)
            except Exception:
                if origin := ty.get_origin(type_):
                    type_str = f"{origin.__name__}[{', '.join(map(type_to_str, ty.get_args(type_)))}]"
                else:
                    try:
                        type_str = type_.__name__
                    except AttributeError:
                        type_str = str(type_)
            return type_str

        s = f"- {self.name}: {type_to_str(self.type)}"
        if isinstance(self.default, attrs.Factory):
            s += f"; default-factory = {self.default.factory.__name__}()"
        elif callable(self.default):
            s += f"; default = {self.default.__name__}()"
        elif not self.mandatory:
            s += f"; default = {self.default!r}"
        if self._additional_descriptors(**kwargs):
            s += f" ({', '.join(self._additional_descriptors(**kwargs))})"
        if self.help:
            s += f"\n{wrap_text(self.help, width=line_width, indent_size=help_indent)}"
        return s

    def _additional_descriptors(self, **kwargs) -> list[str]:
        """Get additional descriptors for the field"""
        return []

    def __lt__(self, other: "Field") -> bool:
        """Compare two fields based on their position"""
        return self.name < other.name


@attrs.define(kw_only=True)
class Arg(Field):
    """Base class for input fields of tasks

    Parameters
    ----------
    name: str, optional
        The name of the field, used when specifying a list of fields instead of a mapping
        from name to field, by default it is None
    type: type, optional
        The type of the field, by default it is Any
    default : Any, optional
        the default value for the field, by default it is NO_DEFAULT
    help: str
        A short description of the input field.
    requires: list, optional
        Names of the inputs that are required together with the field.
    allowed_values: Sequence, optional
        List of allowed values for the field.
    copy_mode: File.CopyMode, optional
        The mode of copying the file, by default it is File.CopyMode.any
    copy_collation: File.CopyCollation, optional
        The collation of the file, by default it is File.CopyCollation.any
    copy_ext_decomp: File.ExtensionDecomposition, optional
        The extension decomposition of the file, by default it is
        File.ExtensionDecomposition.single
    readonly: bool, optional
        If True the input field can’t be provided by the user but it aggregates other
        input fields (for example the fields with argstr: -o {fldA} {fldB}), by default
        it is False
    absent: "propagate" | "accept" | "drop" | "fill" | None, optional
        What the field does with a :class:`~pydra.engine.absent.Absent` value:
        ``"propagate"`` (the default, None) completes the element absent without running
        it, ``"accept"`` passes the value as resolved, ``"drop"`` passes a combined value
        without its absent elements, ``"fill"`` replaces each with ``fill``
    fill: object, optional
        The value an ``Absent`` is replaced with under ``absent="fill"``
    keyed: bool, optional
        Whether the value enters the job's checksum, by default True. An unkeyed input is
        carried with the job to the function and left out of the identity record, so jobs
        that differ only in it share one checksum and one result. Only a Python task
        accepts an unkeyed input; any other kind of task raises `UnkeyedInputError` when
        it is defined
    """

    allowed_values: frozenset = attrs.field(factory=frozenset, converter=frozenset)
    copy_mode: File.CopyMode = File.CopyMode.any
    copy_collation: File.CopyCollation = File.CopyCollation.any
    copy_ext_decomp: File.ExtensionDecomposition = File.ExtensionDecomposition.single
    readonly: bool = False
    absent: ty.Literal["propagate", "accept", "drop", "fill"] | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(
            attrs.validators.in_(("propagate", "accept", "drop", "fill"))
        ),
    )
    fill: ty.Any = attrs.field(default=Unfilled.NO_FILL)
    keyed: bool = hash_if_set_field(True)

    @fill.validator
    def _fill_needs_its_mode(self, _attribute, value) -> None:
        if (self.absent == "fill") != (value is not Unfilled.NO_FILL):
            raise ValueError(
                f"absent='fill' and fill= go together (got absent={self.absent!r})"
            )

    def _additional_descriptors(self, **kwargs) -> list[str]:
        """Get additional descriptors for the field"""
        descriptors = super()._additional_descriptors(**kwargs)
        if self.allowed_values:
            descriptors.append(f"allowed_values={self.allowed_values}")
        return descriptors


@attrs.define(kw_only=True, slots=False)
class Out(Field):
    """Base class for output fields of tasks

    Parameters
    ----------
    name: str, optional
        The name of the field, used when specifying a list of fields instead of a mapping
        from name to field, by default it is None
    type: type, optional
        The type of the field, by default it is Any
    default : Any, optional
        the default value for the field, by default it is NO_DEFAULT
    help: str, optional
        A short description of the input field.
    requires: list, optional
        Names of the inputs that are required together with the field.
    converter: callable, optional
        The converter for the field passed through to the attrs.field, by default it is None
    validator: callable | iterable[callable], optional
        The validator(s) for the field passed through to the attrs.field, by default it is None
    """

    pass
