"""Generic object hashing dispatch"""

import builtins
import contextlib
import copyreg
import io
import dataclasses
import json
import sys
import os
import ast
import dis
import functools
import site
import sysconfig
import struct
import threading
import inspect
import linecache
from datetime import datetime
import typing as ty
import types
import weakref
from pathlib import Path
from collections import OrderedDict
from collections.abc import Mapping
from functools import singledispatch
from hashlib import blake2b, sha256
from time import time_ns
import logging
from typing import (
    Dict,
    Iterator,
    NewType,
    Sequence,
    Set,
)
import attrs.exceptions
from fileformats.core.fileset import FileSet, MockMixin
from fileformats.generic import FsObject
import fileformats.core.exceptions
from pydra.utils import fastio
from pydra.utils.digest import holds_references
from pydra.utils.general import (
    STDLIB_MODULES,
    add_exc_note,
    atomic_write,
    get_fields,
    in_stdlib,
    user_cache_root,
)

logger = logging.getLogger("pydra")

FUNCTION_SRC_CHUNK_LEN_DEFAULT = 8192

TIMESTAMP_RESOLUTION_NS = 2_000_000_000
"""Files changed within this many nanoseconds of hashing are not keyed in the persistent cache."""


class _LRUCache:
    """A thread-safe mapping holding the `size` most recently used items"""

    def __init__(self, size: int):
        self.size = size
        self._items: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: ty.Hashable) -> ty.Any:
        """The value of `key`, or None if it is not held. One lookup finds it: a key
        holding a weak reference may stop comparing equal, when its referent is
        collected, between two lookups"""
        with self._lock:
            value = self._items.get(key)
            if value is not None:
                with contextlib.suppress(KeyError):
                    self._items.move_to_end(key)
            return value

    def put(self, key: ty.Hashable, value: ty.Any) -> None:
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self.size:
                self._items.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


FUNCTION_BYTES_CACHE_SIZE = 4096
SOURCE_NODES_CACHE_SIZE = 128
# Encoded code of functions, keyed by (source file, source-file mtime, weak reference
# to the code object)
_function_bytes_cache = _LRUCache(FUNCTION_BYTES_CACHE_SIZE)
# Function and lambda nodes of parsed sources by first line, keyed by (file, source
# digest)
_source_nodes_cache = _LRUCache(SOURCE_NODES_CACHE_SIZE)
# Code stamps (see `_code_stamp`), keyed by (weak reference to the code object, its
# qualified name), as code objects that compare equal may differ in qualified name
_code_stamps_cache = _LRUCache(FUNCTION_BYTES_CACHE_SIZE)
# Code stamps of the code compiled from a source by (qualified name, first line), keyed
# by (file, source digest)
_compiled_stamps_cache = _LRUCache(SOURCE_NODES_CACHE_SIZE)

AST_ENCODING = "ast@1"
# The function attribute that carries a function's `ast@1` encoding, as (code stamp,
# encoding), and the class attribute that carries a class's, as (class stamp,
# encoding, literal attribute names), so that a copy pickled by value, which has no
# readable source, keeps it
CARRIED_ENCODING_ATTR = "__pydra_hash_bytes__"

# The co_filename cloudpickle (>= 3.1.3) gives code it pickles by value
_BY_VALUE_FILENAME = "<dynamic-code>"

CODE_HASH_TIERS = ("function", "module", "user")
CODE_HASH_ENV_VAR = "PYDRA_CODE_HASH"
CODE_HASH_DEFAULT = "user"
USER_PACKAGES_ENV_VAR = "PYDRA_USER_PACKAGES"
# Packages that are library code wherever they are installed, unless named in
# ``PYDRA_USER_PACKAGES``
LIBRARY_PACKAGES = ("pydra",)

try:
    from typing import Protocol
except ImportError:
    from typing import Protocol  # type: ignore

try:
    from typing import runtime_checkable
except ImportError:
    from typing import runtime_checkable  # type: ignore


try:
    import numpy
except ImportError:
    HAVE_NUMPY = False
else:
    HAVE_NUMPY = True

__all__ = (
    "hash_function",
    "hash_object",
    "hash_single",
    "code_digest",
    "register_serializer",
    "Hash",
    "Cache",
    "bytes_repr_mapping_contents",
    "bytes_repr_sequence_contents",
)

Hash = NewType("Hash", bytes)
CacheKey = NewType("CacheKey", ty.Tuple[ty.Hashable, ...])


def location_converter(path: ty.Union[Path, str, None]) -> Path:
    if path is None:
        path = PersistentCache.location_default()
    path = Path(path)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except FileExistsError:
        raise ValueError(
            f"provided path to persistent cache {path} is a file not a directory"
        ) from None
    return path


@attrs.define
class PersistentCache:
    """Persistent cache in which to store computationally expensive hashes between nodes
    and workflow/task runs. It does this in via the `get_or_calculate_hash` method, which
    takes a locally unique key (e.g. file-system path + mtime) and a function to
    calculate the hash if it isn't present in the persistent store.

    The locally unique key is hashed (cheaply) using hashlib cryptography and this
    "local hash" is use to name the entry of the (potentially expensive) hash of the
    object itself (e.g. the contents of a file). This entry is saved as a text file
    within a user-specific cache directory (see `platformdirs.user_cache_dir`), with
    the name of the file being the "local hash" of the key and the contents of the
    file being the "globally unique hash" of the object itself.

    Parameters
    ----------
    location: Path
        the directory in which to store the hashes cache
    """

    location: Path = attrs.field(converter=location_converter)  # type: ignore[misc]
    cleanup_period: int = attrs.field()
    _hashes: ty.Dict[CacheKey, Hash] = attrs.field(factory=dict)

    # Class-level guard so clean_up() runs at most once per Python session per
    # cache location. Iterating and stat()-ing every entry in the cache
    # directory is expensive when the cache is large; doing it after every task
    # invocation causes significant overhead for batch workloads.
    _session_cleanups_done: ty.ClassVar[Set[Path]] = set()

    # Set the location of the persistent hash cache
    LOCATION_ENV_VAR = "PYDRA_HASH_CACHE"
    CLEANUP_ENV_VAR = "PYDRA_HASH_CACHE_CLEANUP_PERIOD"

    @classmethod
    def location_default(cls):
        try:
            location = os.environ[cls.LOCATION_ENV_VAR]
        except KeyError:
            location = user_cache_root() / "hashes"
        return location

    # the default needs to be an instance method
    @location.default
    def _location_default(self):
        return self.location_default()

    @cleanup_period.default
    def cleanup_period_default(self):
        return int(os.environ.get(self.CLEANUP_ENV_VAR, 30))

    def get_or_calculate_hash(self, key: CacheKey, calculate_hash: ty.Callable) -> Hash:
        """Check whether key is present in the persistent cache store and return it if so.
        Otherwise use `calculate_hash` to generate the hash and save it in the persistent
        store.

        Parameters
        ----------
        key : CacheKey
            locally unique key (e.g. to the host) used to lookup the corresponding hash
            in the persistent store
        calculate_hash : ty.Callable
            function to calculate the hash if it isn't present in the persistent store

        Returns
        -------
        Hash
            the hash corresponding to the key, which is either retrieved from the persistent
            store or calculated using `calculate_hash` if not present
        """
        try:
            return self._hashes[key]
        except KeyError:
            pass
        key_path = self.location / blake2b(str(key).encode()).hexdigest()
        if key_path.exists():
            self._hashes[key] = Hash(key_path.read_bytes())
            return self._hashes[key]
        # Two processes may both calculate the same hash; each replaces the entry
        # atomically with the same bytes, so no lock is needed
        hsh = calculate_hash()
        with atomic_write(key_path) as f:
            f.write(hsh)
        self._hashes[key] = Hash(hsh)
        return Hash(hsh)

    def clean_up(self):
        """Cleans up old hash caches that haven't been accessed in the last 30 days.

        Cleanup for a given cache location runs at most once per Python session
        to avoid the O(n) directory scan becoming a per-task overhead for large
        persistent caches.
        """
        if self.location in PersistentCache._session_cleanups_done:
            return
        PersistentCache._session_cleanups_done.add(self.location)
        now = datetime.now()
        for path in self.location.iterdir():
            days = (now - datetime.fromtimestamp(path.lstat().st_atime)).days
            if days > self.cleanup_period:
                path.unlink(missing_ok=True)

    @classmethod
    def from_path(
        cls, path: ty.Union[Path, str, "PersistentCache", None]
    ) -> "PersistentCache":
        if isinstance(path, PersistentCache):
            return path
        return PersistentCache(path)


@attrs.define
class Cache:
    """Cache for hashing objects, used to avoid infinite recursion caused by circular
    references between objects, and to store hashes of objects that have already been
    hashed to avoid recomputation.

    This concept is extended to persistent caching of hashes for certain object types,
    for which calculating the hash is a potentially expensive operation (e.g.
    File/Directory types). For these classes the `bytes_repr` override function yields a
    "locally unique cache key" (e.g. file-system path + mtime) as the first item of its
    iterator.
    """

    persistent: ty.Optional[PersistentCache] = attrs.field(
        default=None,
        converter=PersistentCache.from_path,  # type: ignore[misc]
    )
    _hashes: ty.Dict[int, Hash] = attrs.field(factory=dict)
    # the `code_hash` tier of the functions hashed with this cache, `code_hash_default`
    # when None
    code_hash: ty.Optional[str] = attrs.field(default=None)
    # the library modules reached by the functions hashed with this cache
    modules: ty.Set[str] = attrs.field(factory=set)
    # the references to library code, with their identities, in those functions
    refs: ty.Set[str] = attrs.field(factory=set)
    # the `code_digest` of each function hashed with this cache, by its id
    digests: ty.Dict[int, str] = attrs.field(factory=dict)
    # the `code_digest`s of the functions hashed with a declared version, by their
    # ``module.qualname==version``
    declared: ty.Dict[str, ty.Set[str]] = attrs.field(factory=dict)
    # the versioned functions behind `declared`, by their ``module.qualname==version``
    versioned: dict[str, "TaskFunction"] = attrs.field(factory=dict, repr=False)
    # the `class_digest` of each user class hashed with this cache, and the classes
    # being walked now (a class whose method reads an instance of the class)
    classes: ty.Dict[type, str] = attrs.field(factory=dict)
    _classes_open: ty.Set[type] = attrs.field(factory=set)
    # the objects memoised by ``id`` (here, in ``digests``, and those made while hashing),
    # kept so that no id is reused for another object while the cache lives
    keepalive: ty.List[ty.Any] = attrs.field(factory=list, repr=False)
    # whether an attribute-less object is hashed by its pickle reduction; a value
    # nested deeper than `REDUCE_NESTING_LIMIT` is hashed whole without it
    reduce: bool = attrs.field(default=True)
    # the tallest nesting under each object being hashed, innermost last, and the
    # nesting height of each object hashed
    _reach: list[int] = attrs.field(factory=list, init=False, repr=False)
    _heights: dict[int, int] = attrs.field(factory=dict, init=False, repr=False)

    def _reached(self, height: int) -> None:
        if self._reach:
            self._reach[-1] = max(self._reach[-1], height)
        if self.reduce and len(self._reach) + height > REDUCE_NESTING_LIMIT:
            raise _NestingLimit

    def __getitem__(self, object_id: int) -> Hash:
        return self._hashes[object_id]

    def __setitem__(self, object_id: int, hsh: Hash):
        self._hashes[object_id] = hsh

    def __delitem__(self, object_id: int):
        del self._hashes[object_id]

    def __contains__(self, object_id):
        return object_id in self._hashes


def hash_function(obj, **kwargs):
    """Generate hash of object."""
    return hash_object(obj, **kwargs).hex()


_BOOLS = (bool, numpy.bool_) if HAVE_NUMPY else (bool,)


def _display_equal(a: ty.Any, b: ty.Any) -> bool:
    """Whether a value equals a default, for repr and default-filtering only, never for keys
    or identity: ``==`` where it returns a bool, otherwise (an array, a DataFrame, an
    ``__eq__`` that raises) whether their hashes match; False when either cannot be hashed.
    """
    if a is b:
        return True
    try:
        equal = a == b
    except Exception:
        equal = None
    if isinstance(equal, _BOOLS):
        return bool(equal)
    try:
        return hash_function(a) == hash_function(b)
    except Exception:
        return False


def hash_object(
    obj: object,
    cache: ty.Optional[Cache] = None,
    persistent_cache: ty.Union[PersistentCache, Path, None] = None,
) -> Hash:
    """Hash an object

    Constructs a byte string that uniquely identifies the object,
    and returns the hash of that string.

    Base Python types are implemented, including recursive lists and
    dicts. Custom types can be registered with :func:`register_serializer`.
    """
    if cache is None:
        cache = Cache(persistent=persistent_cache)
    try:
        return hash_single(obj, cache)
    except Exception as e:
        tp = type(obj)
        add_exc_note(
            e,
            (
                f"and therefore cannot hash `{obj!r}` of type "
                f"`{tp.__module__}.{tp.__name__}`. Consider implementing a "
                "specific `bytes_repr()`(see pydra.utils.hash.register_serializer) "
                "or a `__bytes_repr__()` dunder methods for this type"
            ),
        )
        raise e


def hash_single(obj: object, cache: Cache) -> Hash:
    """Single object-scoped hash

    Uses a local cache to prevent infinite recursion. This cache is unsafe
    to reuse across multiple objects, so this function should not be used directly.

    A value nested deeper than `REDUCE_NESTING_LIMIT` is hashed whole by attributes,
    without pickle reductions, in a cache of its own.
    """
    objid = id(obj)
    if objid in cache:
        cache._reached(cache._heights.get(objid, 0))
        return cache[objid]
    if cache._reach or not cache.reduce:
        return _hash_new(obj, cache)
    try:
        return _hash_new(obj, cache)
    except _NestingLimit:
        plain = Cache(
            persistent=cache.persistent, code_hash=cache.code_hash, reduce=False
        )
        hsh = _hash_new(obj, plain)
        cache.modules |= plain.modules
        cache.refs |= plain.refs
        for identity, function in plain.versioned.items():
            try:  # the digest a declared version stands for is the reduce-mode one
                _hash_new(function, cache)
            except _NestingLimit:
                cache.declared.setdefault(identity, set()).update(
                    plain.declared[identity]
                )
        return hsh


class _NestingLimit(BaseException):
    """A value nested deeper than `REDUCE_NESTING_LIMIT` while reductions are on"""


# below the nesting of about 200 that attribute hashing reaches at the default
# recursion limit, as a reduction nests about three levels per value level
REDUCE_NESTING_LIMIT = 100


def _hash_new(obj: object, cache: Cache) -> Hash:
    """`hash_single` of an object not yet in `cache`"""
    objid = id(obj)
    cache._reached(1)
    # Handle recursion by putting a dummy value in the cache
    cache.keepalive.append(obj)
    cache[objid] = Hash(b"\x00")
    cache._reach.append(0)
    bytes_it = bytes_repr(obj, cache)
    # Pop first element from the bytes_repr iterator and check whether it is a
    # "local cache key" (e.g. file-system path + mtime tuple) or the first bytes
    # chunk

    def calc_hash(first: ty.Optional[bytes] = None) -> Hash:
        """
        Calculate the hash of the object

        Parameters
        ----------
        first : ty.Optional[bytes]
            the first bytes chunk from the bytes_repr iterator, passed if the first
            chunk wasn't a local cache key
        """
        h = blake2b(digest_size=16, person=b"pydra-hash")
        # We want to use the first chunk that was popped to check for a cache-key
        # if present
        if first is not None:
            h.update(first)
        for chunk in bytes_it:  # Note that `bytes_it` is in outer scope
            h.update(chunk)
        return Hash(h.digest())

    # Read the first item of the bytes_repr iterator and check to see whether it yields
    # a "cache-key" tuple instead of a bytes chunk for the type of the object to be cached
    # (e.g. file-system path + mtime for fileformats.core.FileSet objects). If it
    # does, use that key to check the persistent cache for a precomputed hash and
    # return it if it is, otherwise calculate the hash and store it in the persistent
    # cache with that hash of that key (not to be confused with the hash of the
    # object that is saved/retrieved).
    try:
        first = next(bytes_it)
        if isinstance(first, tuple):
            tp = type(obj)
            key = (
                tp.__module__,
                tp.__name__,
            ) + first
            hsh = cache.persistent.get_or_calculate_hash(key, calc_hash)
        else:
            # If the first item is a bytes chunk (i.e. the object type doesn't have
            # an associated 'cache-key'), then simply calculate the hash of the
            # object, passing the first chunk to the `calc_hash` function so it can
            # be included in the hash calculation
            hsh = calc_hash(first=first)
    except BaseException:
        del cache[objid]  # a failed value is not served its recursion placeholder
        cache._reach.pop()
        raise
    height = cache._reach.pop() + 1
    cache._heights[objid] = height
    cache._reached(height)
    logger.debug("Hash of %s object is %s", obj, hsh)
    cache[objid] = hsh
    return hsh


@runtime_checkable
class HasBytesRepr(Protocol):
    def __bytes_repr__(self, cache: Cache) -> Iterator[bytes]:
        pass  # pragma: no cover


@singledispatch
def bytes_repr(obj: object, cache: Cache) -> Iterator[bytes]:
    """Default implementation of hashing for generic objects. Single dispatch is used
    to provide hooks for class-specific implementations

    Parameters
    ----------
    obj: object
        the object to hash
    cache : Cache
        a dictionary object used to store a cache of previously cached objects to
        handle circular object references

    Yields
    -------
    bytes
        unique representation of the object in a series of bytes
    """
    if _register_imported_serializers():
        yield from bytes_repr(obj, cache)
        return
    cls = obj.__class__
    yield f"{cls.__module__}.{cls.__name__}:{{".encode()
    if is_user_class(cls):
        yield _class_digest(cls, cache).encode()
        yield b","
    dct: Dict[str, ty.Any]
    if attrs.has(type(obj)):
        # Drop any attributes that aren't used in comparisons by default
        dct = attrs.asdict(obj, recurse=False, filter=hashed_attribute)
    elif hasattr(obj, "__slots__") and obj.__slots__ is not None:
        dct = {attr: getattr(obj, attr) for attr in obj.__slots__}
    elif (
        cache.reduce
        and not getattr(obj, "__dict__", None)
        and ((reduced := _bytes_repr_reduced(obj, cache)) is not None)
    ):
        yield from reduced
        yield b"}"
        return
    else:

        def is_special_or_method(n: str):
            return (n.startswith("__") and n.endswith("__")) or inspect.ismethod(
                getattr(obj, n)
            )

        try:
            dct = {n: v for n, v in obj.__dict__.items() if not is_special_or_method(n)}
        except AttributeError:
            dct = {n: getattr(obj, n) for n in dir(obj) if not is_special_or_method(n)}
    yield from bytes_repr_mapping_contents(dct, cache)
    yield b"}"


def _bytes_repr_reduced(obj: object, cache: Cache) -> list[bytes] | None:
    """An object with no ``__slots__`` and an absent or empty ``__dict__``, as pickle
    reduces it (`copyreg.dispatch_table`, else ``__reduce_ex__(4)``): the
    reconstructor by qualified name, then its arguments, state and items. None when it
    cannot be reduced or its parts cannot be hashed: it is then hashed by its
    attributes, which may not hold its value."""
    reducer = copyreg.dispatch_table.get(type(obj))
    try:
        reduced = reducer(obj) if reducer is not None else obj.__reduce_ex__(4)
        if isinstance(reduced, str):
            return [f"global:{getattr(obj, '__module__', None)}.{reduced}".encode()]
        func, args, *rest = reduced
        state, items, dict_items = (rest + [None, None, None])[:3]
        return list(
            bytes_repr_sequence_contents(
                [
                    _qualified_name(func),
                    args,
                    state,
                    None if items is None else list(items),
                    None if dict_items is None else list(dict_items),
                ],
                cache,
            )
        )
    except RecursionError:  # the caller's stack, which no fallback can mend
        raise
    except Exception:  # noqa: BLE001 (any failure to reduce falls back)
        return None


register_serializer = bytes_repr.register
register_serializer.__doc__ = """Register a custom serializer for a type

The generator function should yield byte strings that will be hashed
to produce the final hash. A recommended convention is to yield a
qualified type prefix (e.g. ``f"{module}.{class}"``),
followed by a colon, followed by the serialized value.

If serializing an iterable, an open and close bracket may be yielded
to identify the start and end of the iterable.

Consider using :func:`bytes_repr_mapping_contents` and
:func:`bytes_repr_sequence_contents` to serialize the contents of a mapping
or sequence. These do not include the prefix or brackets, so they can be
reused as part of a custom serializer.

As an example, the following example is the default serializer for user-defined
classes:

.. code-block:: python

    @register_serializer
    def bytes_repr(obj: object, cache: Cache) -> Iterator[bytes]:
        cls = obj.__class__
        yield f"{cls.__module__}.{cls.__name__}:{{".encode()
        yield from bytes_repr_mapping_contents(obj.__dict__, cache)
        yield b"}"

Serializers must accept a ``cache`` argument, which is a dictionary that
permits caching of hashes for recursive objects. If the hash of sub-objects
is used to create an object serialization, the :func:`hash_single` function
should be called with the same cache object.
"""


@register_serializer
def bytes_repr_dunder(obj: HasBytesRepr, cache: Cache) -> Iterator[bytes]:
    yield from obj.__bytes_repr__(cache)


@register_serializer(type(None))
@register_serializer(type(Ellipsis))
@register_serializer(bool)
@register_serializer(range)
def bytes_repr_builtin_repr(
    obj: object,
    cache: Cache,
) -> Iterator[bytes]:
    yield repr(obj).encode()


@register_serializer
def bytes_repr_slice(obj: slice, cache: Cache) -> Iterator[bytes]:
    yield b"slice("
    yield from bytes_repr_sequence_contents((obj.start, obj.stop, obj.step), cache)
    yield b")"


@register_serializer
def bytes_repr_pathlike(obj: os.PathLike, cache: Cache) -> Iterator[bytes]:
    # a path is its string, whatever class holds it: neither its content nor its module
    text = os.fsdecode(obj)
    # a lone surrogate has no digest form: ``encode`` raises
    yield b'{"$path":' + json.dumps(text, ensure_ascii=False).encode() + b"}"


@register_serializer(bytes)
@register_serializer(bytearray)
def bytes_repr_bytes(obj: bytes | bytearray, cache: Cache) -> Iterator[bytes]:
    yield f"{type(obj).__name__}:{len(obj)}:".encode()
    yield bytes(obj)


@register_serializer
def bytes_repr_memoryview(obj: memoryview, cache: Cache) -> Iterator[bytes]:
    yield f"memoryview:{obj.format}:{obj.shape}:".encode()
    yield from bytes_repr_bytes(obj.tobytes(), cache)


@register_serializer
def bytes_repr_str(obj: str, cache: Cache) -> Iterator[bytes]:
    val = obj.encode()
    yield f"str:{len(val)}:".encode()
    yield val


@register_serializer
def bytes_repr_int(obj: int, cache: Cache) -> Iterator[bytes]:
    try:
        # Up to 64-bit ints
        val = struct.pack("<q", obj)
        yield b"int:"
    except struct.error:
        # Big ints (old python "long")
        val = str(obj).encode()
        yield f"long:{len(val)}:".encode()
    yield val


@register_serializer
def bytes_repr_float(obj: float, cache: Cache) -> Iterator[bytes]:
    yield b"float:"
    yield struct.pack("<d", obj)


@register_serializer
def bytes_repr_complex(obj: complex, cache: Cache) -> Iterator[bytes]:
    yield b"complex:"
    yield struct.pack("<dd", obj.real, obj.imag)


@register_serializer
def bytes_repr_dict(obj: dict, cache: Cache) -> Iterator[bytes]:
    yield b"dict:{"
    yield from bytes_repr_mapping_contents(obj, cache)
    yield b"}"


@register_serializer
def bytes_repr_mappingproxy(
    obj: types.MappingProxyType, cache: Cache
) -> Iterator[bytes]:
    yield b"mappingproxy:{"
    yield from bytes_repr_mapping_contents(obj, cache)
    yield b"}"


_LOCK_TYPES: list[type] = [type(threading.Lock()), type(threading.RLock())]
try:
    from _multiprocessing import SemLock
except ImportError:  # platforms without sem_open
    pass
else:
    _LOCK_TYPES.append(SemLock)


def bytes_repr_lock(obj: object, cache: Cache) -> Iterator[bytes]:
    """A lock is runtime machinery with no value: its type alone"""
    yield f"{type(obj).__module__}.{type(obj).__qualname__}".encode()


for _lock_type in _LOCK_TYPES:
    register_serializer(_lock_type, bytes_repr_lock)


@register_serializer
def bytes_repr_handle(obj: io.IOBase, cache: Cache) -> Iterator[bytes]:
    """A standard stream by its name; any other handle as a generic object"""
    for name in ("stdin", "stdout", "stderr"):
        if obj is getattr(sys, name) or obj is getattr(sys, f"__{name}__"):
            yield f"stream:<{name}>".encode()
            return
    yield from bytes_repr.registry[object](obj, cache)


@register_serializer(io.BytesIO)
@register_serializer(io.StringIO)
def bytes_repr_memory_stream(
    obj: io.BytesIO | io.StringIO, cache: Cache
) -> Iterator[bytes]:
    """An in-memory stream by its contents and position; a closed one by its type"""
    if obj.closed:
        yield f"{type(obj).__qualname__}:closed".encode()
        return
    yield f"{type(obj).__qualname__}:{obj.tell()}:".encode()
    yield bytes(hash_single(obj.getvalue(), cache))


@register_serializer(type({}.keys()))
@register_serializer(type({}.values()))
@register_serializer(type({}.items()))
def bytes_repr_dict_view(obj: ty.Any, cache: Cache) -> Iterator[bytes]:
    yield f"{type(obj).__name__}:(".encode()
    yield from bytes_repr_sequence_contents(list(obj), cache)
    yield b")"


@register_serializer
def bytes_repr_logger(obj: logging.Logger, cache: Cache) -> Iterator[bytes]:
    """A logger by its name, as the code walk keys one: its handlers are runtime state"""
    yield f"logger:{obj.name}".encode()


@register_serializer
def bytes_repr_log_handler(obj: logging.Handler, cache: Cache) -> Iterator[bytes]:
    """A log handler by its type and level: its stream is a runtime sink"""
    yield f"{_qualified_name(type(obj))}:{obj.level}".encode()


@register_serializer
def bytes_repr_property(obj: property, cache: Cache) -> Iterator[bytes]:
    yield b"property:("
    yield from bytes_repr_sequence_contents((obj.fget, obj.fset, obj.fdel), cache)
    yield b")"


@register_serializer
def bytes_repr_weakref(obj: weakref.ref, cache: Cache) -> Iterator[bytes]:
    """A live reference by its referent; a dead one by its type alone"""
    referent = obj()
    yield f"{type(obj).__module__}.{type(obj).__qualname__}:".encode()
    yield b"dead" if referent is None else bytes(hash_single(referent, cache))


@register_serializer
def bytes_repr_module(obj: types.ModuleType, cache: Cache) -> Iterator[bytes]:
    yield b"module:("
    yield hash_single(FsObject(obj.__file__), cache=cache)
    yield b")"


def _type_location(tp: ty.Any, qualname: str | None = None) -> bytes:
    """The module and qualified name (`qualname` if given) of a type, leaving out the
    private parts of the module path (``pathlib._local`` is ``pathlib``), as an ASCII
    byte string"""
    name = (
        qualname
        or getattr(tp, "__qualname__", None)
        or getattr(tp, "__name__", None)
        or getattr(tp, "_name", None)
    )
    if not isinstance(name, str):
        raise TypeError(f"{type(tp).__name__} object has no stable type@1 form")
    module = getattr(tp, "__module__", None) or ""
    mod_path = ".".join(p for p in module.split(".") if not p.startswith("_"))
    return f"{mod_path}.{name}".encode()


def _type_token(tp: ty.Any, cache: Cache) -> bytes:
    """The digest of a type within another, as hex"""
    return sha256(b"".join(bytes_repr_type(tp, cache))).hexdigest().encode()


def _union_members(args: tuple) -> Iterator[ty.Any]:
    for arg in args:
        if ty.get_origin(arg) in _UNION_ORIGINS:
            yield from _union_members(ty.get_args(arg))
        else:
            yield arg


def _literal_token(value: ty.Any) -> bytes:
    """The digest form (RFC 0004 section 6.2) of a ``Literal`` value, as JCS bytes"""
    from pydra.utils.digest import digest, digest_form, jcs

    try:
        return jcs(digest_form(value))
    except Exception:
        return jcs(digest(value))


_UNION_ORIGINS = (ty.Union, types.UnionType)


@register_serializer(ty._GenericAlias)
@register_serializer(ty._SpecialGenericAlias)
@register_serializer(types.GenericAlias)
@register_serializer(ty._SpecialForm)
@register_serializer(ty.TypeVar)
@register_serializer(ty.ParamSpec)
@register_serializer(ty.TypeVarTuple)
@register_serializer(ty.ForwardRef)
@register_serializer(type)
def bytes_repr_type(klass: ty.Any, cache: Cache) -> Iterator[bytes]:
    """The bytes of a type (``type@1``, RFC 0004 section 5.1), which are the same on
    every Python minor: unions and ``Literal`` are order-free and ``Optional[X]`` is
    ``X | None``; ``Annotated[T, *meta]`` is ``T``; a user class is its name and
    `class_digest`"""
    while ty.get_origin(klass) is ty.Annotated:
        klass = ty.get_args(klass)[0]
    yield b"type:("
    if klass is None:
        klass = type(None)
    origin = ty.get_origin(klass)
    args = ty.get_args(klass)
    if origin in _UNION_ORIGINS:
        yield b"union:("
        yield b",".join(sorted({_type_token(m, cache) for m in _union_members(args)}))
        yield b")"
    elif origin is ty.Literal:
        yield b"literal:("
        yield b",".join(sorted(_literal_token(a) for a in args))
        yield b")"
    elif origin is not None and args:
        yield b"origin:("
        yield from bytes_repr_type(origin, cache)
        yield b"),args:("
        for arg in args:
            if isinstance(
                arg, list
            ):  # sometimes (e.g. Callable) the args of a type is a list
                yield b"list:("
                yield from (b for t in arg for b in bytes_repr_type(t, cache))
                yield b")"
            else:
                yield from bytes_repr_type(arg, cache)
        yield b")"
    elif isinstance(klass, (ty.TypeVar, ty.ParamSpec, ty.TypeVarTuple)):
        yield b"typevar:(" + klass.__name__.encode()
        bound = getattr(klass, "__bound__", None)
        if bound is type(None):  # a ParamSpec's, on some minors
            bound = None
        yield b",bound:(" + (b"" if bound is None else _type_token(bound, cache)) + b")"
        yield b",constraints:(" + b",".join(
            _type_token(c, cache) for c in getattr(klass, "__constraints__", ())
        ) + b")"
        yield b",variance:(%d,%d)" % (
            bool(getattr(klass, "__covariant__", False)),
            bool(getattr(klass, "__contravariant__", False)),
        )
    elif klass is dataclasses.KW_ONLY:
        yield b"sentinel:(dataclasses.KW_ONLY)"
    elif isinstance(klass, dataclasses.InitVar):
        yield b"initvar:(" + _type_token(klass.type, cache) + b")"
    elif isinstance(klass, str):
        yield b"annotation:(" + klass.encode() + b")"
    elif isinstance(klass, ty.ForwardRef):
        yield b"annotation:(" + klass.__forward_arg__.encode() + b")"
    elif klass is Ellipsis:
        yield b"..."
    elif inspect.isclass(klass) and issubclass(klass, FileSet):
        try:
            yield b"mime-like:(" + klass.mime_like.encode() + b")"
        except fileformats.core.exceptions.FormatDefinitionError:
            yield _type_location(klass)
    elif inspect.isclass(klass) and get_fields(klass):
        # not its name: tasks defined in different ways have one checksum
        yield b"fields:("
        yield from bytes_repr_sequence_contents(_versioned_fields(klass), cache)
        yield b")"
        if hasattr(klass, "Outputs"):
            yield b",outputs:("
            yield from bytes_repr_type(klass.Outputs, cache)
            yield b")"
    elif not inspect.isclass(klass) or in_stdlib(klass):
        yield _type_location(klass)
    elif is_library(klass):
        module = klass.__module__
        owner = library_owner(module)
        cache.modules.add(module)
        ref = f"lib:{owner}".encode() + _type_location(klass)
        if owner:
            cache.refs.add(ref.decode())
        yield ref
    else:
        yield _type_location(klass, _class_qualname(klass))
        yield b",class:(" + _class_digest(klass, cache).encode() + b")"
    yield b")"


if sys.version_info >= (3, 10):
    register_serializer(types.UnionType)(bytes_repr_type)


def _file_stat(path: str) -> tuple | None:
    """``(mtime, size, inode, ctime)`` of the file at ``path``, from ``fstat`` on a
    descriptor opened on it; None if it cannot be opened."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    except OSError:
        return None
    try:
        st = os.fstat(fd)
    finally:
        os.close(fd)
    return (st.st_mtime_ns, st.st_size, st.st_ino, st.st_ctime_ns)


def _file_entry(name: str, stat: tuple | None) -> tuple | None:
    return None if stat is None else (name, *stat)


def _fileset_stat_key(
    fspaths: ty.Sequence[Path],
) -> ty.Tuple[ty.Optional[CacheKey], bool]:
    """The ``(path, mtime, size, inode, ctime)`` key of the files and directories at
    ``fspaths`` (see `fileset_cache_key`) and whether every file's mtime and ctime is
    older than ``TIMESTAMP_RESOLUTION_NS``. The key is None if a file cannot be opened
    or a directory cannot be listed.
    """
    try:
        key, settled, _ = _listed_stat_key(fspaths)
    except fastio.WalkError:
        return None, False
    return key, settled


def _listed_stat_key(
    fspaths: ty.Sequence[Path],
) -> ty.Tuple[ty.Optional[CacheKey], bool, int]:
    """`_fileset_stat_key` and the number of distinct files it keys, raising
    `fastio.WalkError` if a directory cannot be listed."""
    entries: list[tuple | None] = []
    paths: set[Path] = set()
    for fspath in fspaths:
        if not fspath.is_dir():
            entries.append(_file_entry(repr(fspath), _file_stat(str(fspath))))
            paths.add(fspath)
            continue
        entries.append((repr(fspath),))
        for root, dirs, files in fastio.walk(fspath, _file_stat):
            rel_root = os.path.relpath(root, fspath)
            entries.extend((os.path.join(rel_root, d),) for d in dirs)
            entries.extend(
                _file_entry(os.path.join(rel_root, f), stat) for f, stat in files
            )
            paths.update(Path(root, f) for f, _ in files)
    if any(entry is None for entry in entries):
        return None, False, len(paths)
    settled = time_ns() - TIMESTAMP_RESOLUTION_NS
    return (
        CacheKey(tuple(entries)),
        not any(
            max(entry[1], entry[4]) >= settled for entry in entries if len(entry) > 1
        ),
        len(paths),
    )


class FileSetChangedError(OSError):
    """The files of a file set read for its members are not those its stat key holds."""


def fileset_cache_key(fspaths: ty.Sequence[Path]) -> ty.Optional[CacheKey]:
    """The persistent hash cache key of the files and directories at ``fspaths``.

    The key holds ``(path, mtime, size, inode, ctime)`` of each file, and of every file
    beneath each directory by its relative path, along with the relative path of every
    subdirectory. Each file's times are read with ``fstat`` on a descriptor opened on it.
    On Windows ``ctime`` is the creation time and the inode can be 0 on network shares;
    the key then rests on mtime and size.

    Returns None, so that the hash is not stored, if a file cannot be opened, a
    directory cannot be listed or any file's mtime or ctime is within
    ``TIMESTAMP_RESOLUTION_NS`` of now.
    """
    key, settled = _fileset_stat_key(fspaths)
    return key if settled else None


FILESET_MEMORY_CACHE_SIZE = 1024
# The ``(key, sha256)`` members of file sets by their stat key, held in memory for the
# process: those computed from settled files and those a store verified when it decoded
# them (`prime_fileset_members`)
_fileset_memory = _LRUCache(FILESET_MEMORY_CACHE_SIZE)

FileMembers = ty.List[ty.Tuple[str, str]]


def fileset_members(
    fileset: FileSet,
    calculate: ty.Callable[[FileSet], FileMembers],
    cache: ty.Optional[Cache] = None,
) -> FileMembers:
    """The ``(key, content sha256)`` members of ``fileset`` as ``calculate`` gives them,
    from the in-memory cache, else the persistent cache (RFC 0004 section 6.2: the
    stat-to-digest cache is used for ``file@1``), else computed. Files changed within
    ``TIMESTAMP_RESOLUTION_NS`` are computed and not stored. Raises `fastio.WalkError`
    if a directory cannot be listed, and `FileSetChangedError` if ``calculate`` gives
    a different number of members than the stat key holds files."""
    key, settled, n_files = _listed_stat_key(sorted(fileset.fspaths))
    if key is None:
        return calculate(fileset)
    hit = _fileset_memory.get(key)
    if hit is not None:
        return list(hit)

    def read() -> FileMembers:
        members = calculate(fileset)
        if len(members) != n_files:
            raise FileSetChangedError(
                f"{len(members)} files of {fileset} were read but {n_files} were "
                "keyed: a directory changed or became unlistable; hash it again"
            )
        return members

    if not settled:
        return read()
    if cache is None:
        cache = Cache()
    raw = cache.persistent.get_or_calculate_hash(
        CacheKey(("file@1-members",) + key),
        lambda: json.dumps(read()).encode(),
    )
    members = [(k, h) for k, h in json.loads(raw)]
    _fileset_memory.put(key, members)
    return list(members)


def prime_fileset_members(fileset: FileSet, members: FileMembers) -> None:
    """Keep ``members`` as those of ``fileset`` in memory, with no settle window. For a
    store that has checked the files against their recorded digests and holds them
    sealed read-only (RFC 0004 section 6.2); the persistent cache is not written."""
    key, _ = _fileset_stat_key(sorted(fileset.fspaths))
    if key is not None:
        _fileset_memory.put(key, list(members))


@register_serializer(FileSet)
def bytes_repr_fileset(
    fileset: FileSet, cache: Cache
) -> Iterator[ty.Union[CacheKey, bytes]]:
    fspaths = sorted(fileset.fspaths)
    key = fileset_cache_key(fspaths)
    if key is not None:
        yield key
    cls = type(fileset)
    yield f"{cls.__module__}.{cls.__name__}:".encode()
    # Hidden files and directories are set explicitly to be included, so that they are
    # always part of the hash regardless of the defaults of the fileformats version
    for key, chunk_iter in fileset.byte_chunks(
        ignore_hidden_files=False, ignore_hidden_dirs=False
    ):
        yield (",'" + key + "'=").encode()
        yield from chunk_iter


# Need to disable the mtime cache key for mocked filesets. Used in doctests
@register_serializer(MockMixin)
def bytes_repr_mock_fileset(
    mock_fileset: MockMixin, cache: Cache
) -> Iterator[ty.Union[CacheKey, bytes]]:
    cls = type(mock_fileset)
    yield f"{cls.__module__}.{cls.__name__}:".encode()
    for key, _ in mock_fileset.byte_chunks(
        ignore_hidden_files=False, ignore_hidden_dirs=False
    ):
        yield (",'" + key + "'").encode()


@register_serializer(list)
@register_serializer(tuple)
def bytes_repr_seq(obj: Sequence, cache: Cache) -> Iterator[bytes]:
    yield f"{obj.__class__.__name__}:(".encode()
    yield from bytes_repr_sequence_contents(obj, cache)
    yield b")"


@register_serializer(set)
@register_serializer(frozenset)
def bytes_repr_set(obj: Set, cache: Cache) -> Iterator[bytes]:
    yield f"{obj.__class__.__name__}:{{".encode()
    yield from bytes_repr_sequence_contents(sorted(obj), cache)
    yield b"}"


@register_serializer
def bytes_repr_code(obj: types.CodeType, cache: Cache) -> Iterator[bytes]:
    yield b"code:("
    yield from bytes_repr_sequence_contents(
        (
            obj.co_argcount,
            obj.co_posonlyargcount,
            obj.co_kwonlyargcount,
            obj.co_nlocals,
            obj.co_flags,
            obj.co_code,
            obj.co_consts,
            obj.co_names,
            obj.co_varnames,
            obj.co_freevars,
            obj.co_name,
            obj.co_cellvars,
        ),
        cache,
    )
    yield b")"


_AST_EXCLUDED_FIELDS = frozenset({"ctx", "type_comment", "kind"})
_FUNCTION_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef)
_DOCUMENTED_DEFS = (*_FUNCTION_DEFS, ast.ClassDef)


def _is_docstring(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _joined_str_values(values: list[ast.expr]) -> list[ast.expr]:
    """The parts of an f-string with empty strings dropped and adjacent strings merged,
    as Python versions and patch releases split them differently"""
    merged: list[ast.expr] = []
    for part in values:
        if isinstance(part, ast.Constant) and isinstance(part.value, str):
            if not part.value:
                continue
            if merged and isinstance(merged[-1], ast.Constant):
                part = ast.Constant(value=merged.pop().value + part.value)
        merged.append(part)
    return merged


def encode_ast(root: ast.AST) -> str:
    """Encode a function or lambda node in the version-neutral `ast@1` form

    A node is its type name followed by its fields, sorted by name, as ``name=value;``
    in parentheses. A list is its items followed by ``,`` in brackets. Any other value
    (a constant's value, an identifier, a flag) is its type name and repr, as
    ``int:1``. Excluded from the encoding are:

    * line and column positions, ``ctx``, ``type_comment`` and a string's ``kind``;
    * fields whose value is None, empty, 0 or False, so that fields added in a later
      Python version with such a default leave the encoding unchanged (a constant's
      value is always encoded);
    * the name, decorators, signature annotations (of arguments and the return value)
      and docstring (the leading string expression of the body) of a function `root`
      itself, and the name and docstring of a class `root`; those of the functions
      and classes it defines are encoded.

    The parts of an f-string are encoded with empty strings dropped and adjacent
    strings merged. A decorator of `root` that does not wrap it but sets state its
    body reads (such as an attribute of the function) is therefore not part of the
    encoding, and is ambient state outside the contract of the checksum.
    """
    parts: list[str] = []
    root_args = set()
    if isinstance(root, _FUNCTION_DEFS):
        arguments = root.args
        root_args = {
            id(a)
            for a in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
                arguments.vararg,
                arguments.kwarg,
            )
            if a is not None
        }

    def encode(value: ty.Any) -> None:
        if isinstance(value, list):
            parts.append("[")
            for item in value:
                encode(item)
                parts.append(",")
            parts.append("]")
            return
        if not isinstance(value, ast.AST):
            parts.append(f"{type(value).__name__}:{value!r}")
            return
        parts.append(type(value).__name__ + "(")
        for name in sorted(value._fields):
            field = getattr(value, name, None)
            if name == "value" and isinstance(
                value, (ast.Constant, ast.MatchSingleton)
            ):
                pass
            elif (
                name in _AST_EXCLUDED_FIELDS
                or (name == "annotation" and id(value) in root_args)
                or (name == "name" and value is root)
                or (
                    name in ("decorator_list", "returns")
                    and value is root
                    and isinstance(root, _FUNCTION_DEFS)
                )
                or (not field and not isinstance(field, ast.AST))
            ):
                continue
            elif (
                name == "body"
                and value is root
                and isinstance(root, _DOCUMENTED_DEFS)
                and _is_docstring(field[0])
            ):
                field = field[1:]
            elif name == "values" and isinstance(value, ast.JoinedStr):
                field = _joined_str_values(field)
                if not field:
                    continue
            parts.append(name + "=")
            encode(field)
            parts.append(";")
        parts.append(")")

    encode(root)
    return "".join(parts)


def _name_definitions(node: ast.AST, prefix: str) -> None:
    """Set ``qualname`` on each function and class node under ``node``: the
    ``__qualname__`` its definition gives"""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, _DOCUMENTED_DEFS):
            child.qualname = prefix + child.name
            inner = ".<locals>." if not isinstance(child, ast.ClassDef) else "."
            _name_definitions(child, child.qualname + inner)
        else:
            _name_definitions(child, prefix)


def _definition_nodes(source_file: str, lines: list[str]) -> dict[int, list[ast.AST]]:
    """The function, lambda and class nodes of a source, by the first line of their
    definition"""
    text = "".join(lines)
    key = (source_file, blake2b(text.encode(), digest_size=16).digest())
    cached = _source_nodes_cache.get(key)
    if cached is not None:
        return cached
    nodes: dict[int, list[ast.AST]] = {}
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        pass
    else:
        _name_definitions(tree, "")
        for node in ast.walk(tree):
            if isinstance(node, _DOCUMENTED_DEFS):
                first = node.decorator_list[0] if node.decorator_list else node
                nodes.setdefault(first.lineno, []).append(node)
            elif isinstance(node, ast.Lambda):
                nodes.setdefault(node.lineno, []).append(node)
    _source_nodes_cache.put(key, nodes)
    return nodes


def _encode_function_code(
    obj: types.FunctionType, source: tuple[str, list[str]] | None = None
) -> str | None:
    """Encode the AST node that `obj` was compiled from, or None if it cannot be
    singled out in the function's source, or in `source` (a file name and its lines)
    if given. The node is matched by the code's name and first line, and by the source
    positions of its instructions, so that lambdas sharing a line are told apart."""
    code = obj.__code__
    if source is None:
        try:
            lines, _ = inspect.findsource(obj)
        except (OSError, TypeError):
            return None
        source_file = code.co_filename
    else:
        source_file, lines = source
    positions = [
        (line, col, end_line, end_col)
        for line, end_line, col, end_col in code.co_positions()
        if None not in (line, end_line, col, end_col)
        and (line, col) != (end_line, end_col)
    ]

    def matches(node: ast.AST) -> bool:
        if isinstance(node, ast.ClassDef):
            return False
        name = node.name if isinstance(node, _FUNCTION_DEFS) else "<lambda>"
        start = (node.lineno, node.col_offset)
        end = (node.end_lineno, node.end_col_offset)
        return name == code.co_name and all(
            start <= p[:2] and p[2:] <= end for p in positions
        )

    nodes = _definition_nodes(source_file, lines).get(code.co_firstlineno, [])
    encodings = {encode_ast(n) for n in nodes if matches(n)}
    return encodings.pop() if len(encodings) == 1 else None


def _module_source(obj: types.FunctionType) -> tuple[str, list[str]] | None:
    """The file and lines of the loaded module named by the globals of `obj`, for code
    whose ``co_filename`` cloudpickle (>= 3.1.3) replaced with ``"<dynamic-code>"`` on
    pickling it by value, or that names a path ``os.stat`` cannot read (a file that
    is not there, or one inside a zip archive, whose source the module's loader
    gives). None for other code, such as code generated into another pseudo-file
    (``<string>``, ``<attrs generated ...>``), or if the module is not loaded."""
    filename = obj.__code__.co_filename
    if filename != _BY_VALUE_FILENAME and (
        filename.startswith("<") or os.path.exists(filename)
    ):
        return None
    name = obj.__globals__.get("__name__")
    module = sys.modules.get(name) if isinstance(name, str) else None
    if module is None:
        return None
    try:
        source_file = inspect.getsourcefile(module)
        if not source_file:
            return None
        lines, _ = inspect.findsource(module)
    except (OSError, TypeError):
        return None
    return source_file, lines


def _compiled_stamps(
    source_file: str, lines: list[str]
) -> dict[tuple[str, int], set[bytes]]:
    """The code stamps of the code objects compiled from a source, by qualified name
    and first line"""
    text = "".join(lines)
    key = (source_file, blake2b(text.encode(), digest_size=16).digest())
    cached = _compiled_stamps_cache.get(key)
    if cached is not None:
        return cached
    stamps: dict[tuple[str, int], set[bytes]] = {}
    try:
        stack = [compile(text, source_file, "exec", dont_inherit=True)]
    except (SyntaxError, ValueError):
        stack = []
    while stack:
        code = stack.pop()
        stamps.setdefault((code.co_qualname, code.co_firstlineno), set()).add(
            _code_stamp(code)
        )
        stack.extend(c for c in code.co_consts if isinstance(c, types.CodeType))
    _compiled_stamps_cache.put(key, stamps)
    return stamps


def _recovered_encoding(obj: types.FunctionType) -> str | None:
    """The encoding of `obj` matched in the file of its loaded module (see
    `_module_source`), if the code compiled from that file at the same qualified name
    and first line has the code stamp of `obj`'s code."""
    source = _module_source(obj)
    if source is None:
        return None
    code = obj.__code__
    compiled = _compiled_stamps(*source).get((code.co_qualname, code.co_firstlineno))
    if not compiled or _code_stamp(code) not in compiled:
        return None
    return _encode_function_code(obj, source)


def _const_stamp(value: ty.Any) -> str:
    """A text of a code constant that is the same in every process"""
    if isinstance(value, types.CodeType):
        return "code:" + _code_stamp(value).hex()
    if isinstance(value, tuple):
        return "(" + ",".join(_const_stamp(v) for v in value) + ")"
    if isinstance(value, frozenset):
        return "{" + ",".join(sorted(_const_stamp(v) for v in value)) + "}"
    return f"{type(value).__name__}:{value!r}"


def _code_stamp(code: types.CodeType) -> bytes:
    """A digest of what a code object runs, but not of the file it names, to check an
    encoding carried on a function, or a definition matched in a module file, against
    the code a function holds."""
    cached = _code_stamps_cache.get((weakref.ref(code), code.co_qualname))
    if cached is not None:
        return cached
    parts = (
        code.co_code.hex(),
        code.co_name,
        code.co_qualname,
        str(code.co_firstlineno),
        str(code.co_argcount),
        str(code.co_posonlyargcount),
        str(code.co_kwonlyargcount),
        str(code.co_flags),
        repr(code.co_names),
        repr(code.co_varnames),
        repr(code.co_freevars),
        repr(code.co_cellvars),
        _const_stamp(code.co_consts),
    )
    stamp = blake2b("\0".join(parts).encode(), digest_size=16).digest()
    _code_stamps_cache.put((weakref.ref(code), code.co_qualname), stamp)
    return stamp


def _carried_encoding(obj: types.FunctionType) -> bytes | None:
    """The encoding carried on `obj` (see `CARRIED_ENCODING_ATTR`) if it was computed
    for the code `obj` holds"""
    carried = vars(obj).get(CARRIED_ENCODING_ATTR)
    if not (
        isinstance(carried, tuple)
        and len(carried) == 2
        and all(isinstance(c, bytes) for c in carried)
        and carried[1].startswith(AST_ENCODING.encode() + b":")
    ):
        return None
    return carried[1] if carried[0] == _code_stamp(obj.__code__) else None


def check_code_hash(code_hash: str) -> str:
    """Return `code_hash` if it names a tier of `CODE_HASH_TIERS`, otherwise raise"""
    if code_hash not in CODE_HASH_TIERS:
        raise ValueError(
            f"code_hash must be one of {', '.join(map(repr, CODE_HASH_TIERS))}, "
            f"not {code_hash!r}"
        )
    return code_hash


def code_hash_default() -> str:
    """The `code_hash` tier of tasks that do not set one, read on each call: the
    ``PYDRA_CODE_HASH`` environment variable if set, otherwise ``"user"``"""
    return check_code_hash(os.environ.get(CODE_HASH_ENV_VAR, CODE_HASH_DEFAULT))


@functools.cache
def _library_roots() -> tuple[str, ...]:
    """The directories of the standard library and installed distributions"""
    paths = {sysconfig.get_paths().get(k) for k in ("stdlib", "platstdlib")}
    paths.update(sysconfig.get_paths().get(k) for k in ("purelib", "platlib"))
    paths.update(getattr(site, "getsitepackages", list)())
    if site.ENABLE_USER_SITE:
        paths.add(site.getusersitepackages())
    return tuple(sorted(os.path.join(os.path.realpath(p), "") for p in paths if p))


@functools.lru_cache(maxsize=4096)
def _path_is_library(path: str) -> bool | None:
    """Whether a source file is library code, or None for a pseudo-file (``<...>``)
    other than a frozen module"""
    if path.startswith("<"):
        return True if path.startswith("<frozen") else None
    real = os.path.realpath(path)
    parts = Path(real).parts
    return (
        "site-packages" in parts
        or "dist-packages" in parts
        or real.startswith(_library_roots())
    )


@functools.lru_cache(maxsize=8)
def _package_overrides(setting: str) -> tuple[tuple[str, bool], ...]:
    """The packages whose classification is set, and whether each is library code,
    most specific first: `LIBRARY_PACKAGES`, then the comma-separated entries of
    `setting`, ``name`` for user code and ``-name`` for library code"""
    packages = dict.fromkeys(LIBRARY_PACKAGES, True)
    for entry in setting.split(","):
        entry = entry.strip()
        if entry.startswith("-"):
            packages[entry[1:].strip()] = True
        elif entry:
            packages[entry] = False
    return tuple(sorted(packages.items(), key=lambda p: -len(p[0])))


def _package_override(module: str) -> bool | None:
    for package, is_library in _package_overrides(
        os.environ.get(USER_PACKAGES_ENV_VAR, "")
    ):
        if module == package or module.startswith(package + "."):
            return is_library
    return None


def _module_is_library(module: str, file: str | None = None) -> bool:
    """Whether the module named `module` is library code: a package of
    ``PYDRA_USER_PACKAGES`` is user code and one prefixed by ``-`` (or pydra) library
    code; otherwise a module is library code if its file is in the standard library or
    site-packages, or, when it has no file, if its name is a standard library module's
    """
    override = _package_override(module)
    if override is not None:
        return override
    if file is None:
        file = getattr(sys.modules.get(module), "__file__", None)
    if file:
        in_library = _path_is_library(file)
        if in_library is not None:
            return in_library
    return module.partition(".")[0] in STDLIB_MODULES


def is_library(obj: object) -> bool:
    """Whether `obj` is library code (see `_module_is_library`), which is identified
    by its qualified name: a function by the file of its code, a module by its own
    file, and anything else by its ``__module__``. A function whose globals are not
    those of its module (defined by ``exec`` or in a notebook namespace) is user code
    unless its file is library code. A function unpickled by value
    (``"<dynamic-code>"``) is identified by the ``__file__`` its globals keep, or, if
    they keep none, by its module's name, never by a module of that name loaded
    here. A class its module here does not hold is identified as its functions
    unpickled by value are: those of its body first, then those whose globals are
    its module's (as dataclass generates them). With none, it is user code if it
    carries an encoding (see `_class_code`)."""
    if isinstance(obj, types.ModuleType):
        return _module_is_library(obj.__name__, getattr(obj, "__file__", None))
    if isinstance(obj, type):
        module = obj.__module__
        library = isinstance(module, str) and _module_is_library(module)
        if library and _owner_name(obj) is None:
            # a class unpickled by value is identified as the functions of its body,
            # or those generated in its module (dataclass methods), are
            qualname = _class_qualname(obj)
            by_value = [
                f
                for _, f in _class_functions(obj)
                if f.__code__.co_filename == _BY_VALUE_FILENAME
            ]
            own = [f for f in by_value if _in_body_of(f, qualname)] or [
                f for f in by_value if f.__globals__.get("__name__") == module
            ]
            if own:
                return is_library(own[0])
            # an encoding is carried only by a class hashed as user code
            if _carried_class_encoding(obj) is not None:
                return False
        return library
    else:
        module = inspect.getattr_static(obj, "__module__", None)
    if isinstance(obj, types.FunctionType):
        return _code_is_library(obj.__code__, obj.__module__ or "", obj.__globals__)
    return isinstance(module, str) and _module_is_library(module)


def _code_is_library(
    code: types.CodeType, module: str, globals_: Mapping[str, ty.Any]
) -> bool:
    """`is_library`'s rule for a function: its ``code`` in ``module`` with ``globals_``"""
    if code.co_filename == _BY_VALUE_FILENAME:
        # unpickled by value: its globals keep the file of its module
        file = globals_.get("__file__")
        return _module_is_library(module, file if isinstance(file, str) else "")
    override = _package_override(module)
    if override is None:
        override = _path_is_library(code.co_filename)
    if override is not None:
        return override
    if getattr(sys.modules.get(module), "__dict__", None) is not globals_:
        return False
    return _module_is_library(module)


ENGINE_PACKAGES = frozenset(
    {"compose", "engine", "environments", "utils", "workers", "scripts"}
)
"""The subpackages of pydra that are the engine, referenced by qualified name with no
identity, as the standard library is. ``pydra.tasks`` is not: it is keyed by its owner."""


def _is_stdlib(module: str) -> bool:
    top = module.partition(".")[0]
    return top == "builtins" or top in STDLIB_MODULES


def is_unversioned(module: str) -> bool:
    """Whether references to `module` carry no identity: the standard library, builtins
    and the engine (`ENGINE_PACKAGES`). The context records pydra's identity."""
    parts = module.split(".")
    return _is_stdlib(module) or (
        parts[0] == "pydra" and (len(parts) == 1 or parts[1] in ENGINE_PACKAGES)
    )


def _owners(module: str) -> list[str] | None:
    """The distributions that installed `module`: the one whose files include the
    module's file, or whose editable source holds it, or the one that
    ``packages_distributions()`` names for its top-level package, or for a module
    without a file (a namespace package) those providing its top-level name; None if
    there is none"""
    from pydra.engine.context import _distributions, _norm, _package_distributions

    distributions = _distributions()
    candidates = [
        c
        for c in _package_distributions().get(module.partition(".")[0], [])
        if c in distributions
    ]
    file = getattr(sys.modules.get(module), "__file__", None)
    if not file:
        return candidates or None
    path = _norm(file)
    for name in candidates:
        if path in distributions[name].files:
            return [name]
    roots = [
        (len(d.editable_root), d.name)
        for d in distributions.values()
        if d.editable_root and d.holds(path)
    ]
    if roots:
        return [max(roots)[1]]
    return candidates if len(candidates) == 1 else None


@functools.cache
def owner_of(module: str) -> tuple[str, str] | None:
    """The distribution that owns `module` and the identity it is keyed by, ``("numpy",
    "2.1.0")``, or None if no single distribution does. The identity is the public
    version of an index install, and ``version@commit``, ``version@hash`` or
    ``dir:digest`` of a local directory or editable one (`pydra.engine.context._Installed.keyed`);
    ``"?"`` if it cannot be computed. Memoised per module, forgotten by
    `pydra.engine.context.clear_caches`."""
    from pydra.engine.context import _distributions

    owners = _owners(module)
    if owners is None or len(owners) != 1:
        return None
    dist = _distributions()[owners[0]]
    return dist.name, dist.keyed or "?"


def forget_owners() -> None:
    """Forget the owners of modules and the memoised walks that carry them, so they are
    read again after a distribution is installed into the running interpreter"""
    with _walk_memo_lock:
        owner_of.cache_clear()
        _walk_memo.clear()


def library_owner(module: str) -> str:
    """The prefix a reference to library code of `module` carries: ``{dist}=={identity}:``,
    ``?:`` if no distribution owns it, and nothing for the standard library and the
    engine (`is_unversioned`)"""
    if is_unversioned(module):
        return ""
    owner = owner_of(module)
    return "?:" if owner is None else f"{owner[0]}=={owner[1]}:"


def _is_unowned_python(module: str) -> bool:
    """Whether `module` is a pure-Python library module that no distribution owns, which
    is walked as user code, not referenced by name"""
    if is_unversioned(module) or _package_override(module) is True:
        return False  # or named library code by ``-pkg``
    if owner_of(module) is not None:
        return False
    file = getattr(sys.modules.get(module), "__file__", None)
    return bool(file) and file.endswith(".py")


def _qualified_name(obj: object) -> str:
    name = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", "")
    return f"{getattr(obj, '__module__', None)}.{name}"


def _owner_name(obj: object, holder: object = None) -> str | None:
    """``module.qualname`` of a function or class if its live module holds `obj` (or
    `holder`, such as the task class made from a function) at that name, otherwise
    None"""
    module, qualname = obj.__module__, obj.__qualname__
    target = sys.modules.get(module) if isinstance(module, str) else None
    for part in qualname.split("."):
        target = getattr(target, part, None)
    held = target is obj or (holder is not None and target is holder)
    return f"{module}.{qualname}" if held else None


def _library_instance_name(value: object, name: str) -> tuple[str, str] | None:
    """The module and name at which a library module of `value`'s ``__module__`` or
    type holds `value`, otherwise None"""
    tp = type(value)
    if tp.__module__ == "builtins":
        return None
    modules = (inspect.getattr_static(value, "__module__", None), tp.__module__)
    for module_name in dict.fromkeys(m for m in modules if isinstance(m, str)):
        module = sys.modules.get(module_name)
        if module is None or not is_library(module):
            continue
        if inspect.getattr_static(module, name, None) is value:
            return module_name, name
        attrs_dict = vars(module)
        for key in sorted(attrs_dict):
            if attrs_dict[key] is value:
                return module_name, key
    return None


def type_module(tp: type) -> str:
    """The module of a type: its ``__module__``, except for an extension type that
    reports ``builtins`` without being a builtin, which is attributed to a module that
    holds it (one of the standard library if any does)"""
    module = tp.__module__
    if module != "builtins" or getattr(builtins, tp.__name__, None) is tp:
        return module
    return _holder_module(tp) or module


@functools.lru_cache(maxsize=256)
def _holder_module(tp: type) -> str | None:
    holders = []
    for name, module in list(sys.modules.items()):
        namespace = getattr(module, "__dict__", None)
        if namespace and any(v is tp for v in list(namespace.values())):
            holders.append(name)
    stdlib = [h for h in holders if h.partition(".")[0] in STDLIB_MODULES]
    return (stdlib or holders or [None])[0]


_GLOBAL_OPS = frozenset({"LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"})
_ATTR_OPS = frozenset({"LOAD_ATTR", "LOAD_METHOD"})
_global_chains_cache = _LRUCache(FUNCTION_BYTES_CACHE_SIZE)


def _global_chains(code: types.CodeType) -> tuple[tuple[str, ...], ...]:
    """The global names read by `code` and the code it defines, each with the
    attributes read from it in turn (``("utils", "helper")`` for ``utils.helper``)"""
    cached = _global_chains_cache.get(weakref.ref(code))
    if cached is not None:
        return cached
    chains = set()
    stack = [code]
    while stack:
        co = stack.pop()
        chain: tuple[str, ...] = ()
        for instr in dis.get_instructions(co):
            if instr.opname in _GLOBAL_OPS:
                if chain:
                    chains.add(chain)
                chain = (instr.argval,)
            elif chain and instr.opname in _ATTR_OPS:
                chain += (instr.argval,)
            elif instr.opname != "EXTENDED_ARG" and chain:
                chains.add(chain)
                chain = ()
        if chain:
            chains.add(chain)
        stack.extend(c for c in co.co_consts if isinstance(c, types.CodeType))
    result = tuple(sorted(chains))
    _global_chains_cache.put(weakref.ref(code), result)
    return result


def _carry_encoding(obj: types.FunctionType, encoding: bytes) -> None:
    """Carry `encoding` on `obj` with the stamp of its code (see
    `CARRIED_ENCODING_ATTR`)."""
    carried = (_code_stamp(obj.__code__), encoding)
    if vars(obj).get(CARRIED_ENCODING_ATTR) != carried:
        setattr(obj, CARRIED_ENCODING_ATTR, carried)


# The code objects this process encoded from the file named by their own
# co_filename, by id. Code matched only through its carried encoding or its module's
# file (see `_recovered_encoding`) is never registered, so it keeps taking a carried
# encoding first
_encoded_codes: "weakref.WeakValueDictionary[int, types.CodeType]" = (
    weakref.WeakValueDictionary()
)
_encoded_codes_lock = threading.Lock()


def _encoded_here(code: types.CodeType) -> bool:
    with _encoded_codes_lock:
        return _encoded_codes.get(id(code)) is code


def _mark_encoded_here(code: types.CodeType) -> None:
    with _encoded_codes_lock:
        _encoded_codes[id(code)] = code


def _function_code(obj: types.FunctionType, cache: Cache) -> bytes:
    """The encoded code of a function: its `ast@1` encoding, or its byte-code tagged
    with the Python version when its source is not available.

    Code this process has encoded from its own file follows that file, so an edit is
    hashed. Other code (a copy unpickled by value) first takes the encoding carried on
    the function (see `CARRIED_ENCODING_ATTR`) if it was computed for the code the
    function holds, as the encoding of the code that runs, whatever the files on disk
    hold now. Otherwise the source is the file the code was compiled from; failing
    that, the file of the loaded module the function's globals name, if the code
    compiled from it matches (see `_recovered_encoding`)."""
    code = obj.__code__
    if not _encoded_here(code):
        carried = _carried_encoding(obj)
        if carried is not None:
            return carried
    source_file = code.co_filename
    try:
        mtime_ns = os.stat(source_file).st_mtime_ns
    except OSError:
        mtime_ns = None
    cache_key = (source_file, mtime_ns, weakref.ref(code))
    cached = _function_bytes_cache.get(cache_key)
    if cached is not None:
        _mark_encoded_here(code)
        _carry_encoding(obj, cached)
        return cached
    # code naming a path that cannot be read (missing, or inside a zip archive) is
    # matched only where it can be checked against compiled code
    encoded = (
        _encode_function_code(obj)
        if mtime_ns is not None or source_file.startswith("<")
        else None
    )
    if encoded is not None:
        _mark_encoded_here(code)
    else:
        encoded = _recovered_encoding(obj)
    if encoded is None:
        # not cached, because the code object's bytes depend on the cache arg
        version = f"bytecode@{sys.version_info[0]}.{sys.version_info[1]}:"
        return version.encode() + b"".join(bytes_repr(obj.__code__, cache))
    result = f"{AST_ENCODING}:{encoded}".encode()
    _carry_encoding(obj, result)
    if mtime_ns is not None:
        _function_bytes_cache.put(cache_key, result)
    return result


def _member_functions(member: object) -> list[types.FunctionType]:
    """The functions of a class attribute: a method, the function of a static or class
    method, or the accessors of a property"""
    if isinstance(member, (staticmethod, classmethod)):
        member = member.__func__
    if isinstance(member, property):
        return [f for f in (member.fget, member.fset, member.fdel) if f is not None]
    return [member] if isinstance(member, types.FunctionType) else []


# Attributes the compiler adds to a class body: they hold the class namespace or line
# numbers, so they would move the digest with the class's position and the Python minor
_COMPILER_GENERATED = frozenset(
    {
        "__annotate__",
        "__annotate_func__",
        "__annotations_cache__",
        "__classdictcell__",
        "__firstlineno__",
        "__static_attributes__",
    }
)


def _wrapped_chain(func: types.FunctionType) -> list[types.FunctionType]:
    """The functions `func` wraps through ``__wrapped__`` (`functools.wraps`), nearest
    first"""
    chain: list[types.FunctionType] = []
    wrapped = vars(func).get("__wrapped__")
    while isinstance(wrapped, types.FunctionType) and wrapped not in chain:
        chain.append(wrapped)
        wrapped = vars(wrapped).get("__wrapped__")
    return chain


def _in_body_of(func: types.FunctionType, qualname: str) -> bool:
    """Whether the code of `func` was compiled in the body of a class with the
    qualified name `qualname`"""
    return func.__code__.co_qualname.rpartition(".")[0] == qualname


def _in_class_body(func: types.FunctionType, qualname: str) -> bool:
    """Whether `func`, or a function it wraps (`functools.wraps`), was compiled in the
    body of a class with the qualified name `qualname`"""
    return any(_in_body_of(f, qualname) for f in (func, *_wrapped_chain(func)))


def _class_qualname(klass: type) -> str:
    """The qualified name of `klass`, or, for a local class unpickled by value, whose
    qualified name cloudpickle reduces to its name, the qualified name its functions
    unpickled by value (``"<dynamic-code>"``) were compiled in the body of"""
    qualname = klass.__qualname__
    if qualname != klass.__name__:
        return qualname
    suffix = ".<locals>." + qualname
    for _, func in _class_functions(klass):
        for f in (func, *_wrapped_chain(func)):
            parent = f.__code__.co_qualname.rpartition(".")[0]
            if f.__code__.co_filename == _BY_VALUE_FILENAME and parent.endswith(suffix):
                return parent
    return qualname


def _class_functions(klass: type) -> Iterator[tuple[str, types.FunctionType]]:
    """The functions of the attributes of `klass` (see `_member_functions`), by
    attribute name in sorted order, leaving out those the compiler adds"""
    for name, member in sorted(vars(klass).items()):
        if name not in _COMPILER_GENERATED:
            for func in _member_functions(member):
                yield name, func


def _source_lines(klass: type, source_file: str) -> list[str]:
    """The lines of `source_file`, the source file of `klass`, as `inspect` reads
    them"""
    linecache.checkcache(source_file)
    module = inspect.getmodule(klass, source_file)
    return linecache.getlines(source_file, getattr(module, "__dict__", None))


def _compiled_from(
    func: types.FunctionType, source_file: str, lines: list[str]
) -> bool:
    """Whether the code compiled from a source at the qualified name and first line of
    `func`'s code has the code stamp of `func`'s code"""
    code = func.__code__
    compiled = _compiled_stamps(source_file, lines)
    return _code_stamp(code) in compiled.get(
        (code.co_qualname, code.co_firstlineno), ()
    )


def _class_source_file(klass: type) -> str | None:
    """The source file of `klass` (`inspect.getsourcefile`, ``""`` if that gives
    none), or None if it cannot be found or if `klass` was not defined in it: a
    function compiled in a class body of `klass`'s qualified name, but not from that
    file (unpickled by value, so named ``"<dynamic-code>"`` by cloudpickle >= 3.1.3,
    or named after another file), does not have the code compiled from it, or `klass`
    is not held by its module, is not a local class (cloudpickle reduces the
    qualified name of a local class it unpickles to its name), and its constant
    attributes are not those the file's definition assigns (see `_constants_match`).
    Such a class is a copy unpickled where the file of its module holds another
    definition (another ``__main__``, an edited file)."""
    try:
        source_file = inspect.getsourcefile(klass)
    except (OSError, TypeError):
        return None
    if not source_file:
        return ""
    lines = None
    qualname = _class_qualname(klass)
    for _, func in _class_functions(klass):
        for f in (func, *_wrapped_chain(func)):
            if f.__code__.co_filename == source_file or not _in_body_of(f, qualname):
                continue
            if lines is None:
                lines = _source_lines(klass, source_file)
            if not _compiled_from(f, source_file, lines):
                return None
    if (
        _owner_name(klass) is None
        and "<locals>" not in klass.__qualname__
        and not _constants_match(
            klass, source_file, lines or _source_lines(klass, source_file)
        )
    ):
        return None
    return source_file


def _constants_match(klass: type, source_file: str, lines: list[str]) -> bool:
    """Whether a definition of a class of `klass`'s name in a source (at
    ``__firstlineno__`` if `klass` has it) assigns each attribute of `klass` that holds
    a constant (see `_STAMPED_CONSTANTS`), and to which the last top-level statement
    of the definition binding it assigns a literal, the value `klass` holds; True if
    there is no such definition"""
    first = getattr(klass, "__firstlineno__", None)
    nodes = [
        node
        for line, defined in _definition_nodes(source_file, lines).items()
        if first is None or line == first
        for node in defined
        if isinstance(node, ast.ClassDef) and node.name == klass.__name__
    ]
    held = vars(klass)

    def matches(node: ast.ClassDef) -> bool:
        # the value the last top-level statement binding each name gives it, None if
        # it is not a literal
        last: dict[str, ast.expr | None] = {}
        for stmt in node.body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        last[target.id] = stmt.value
            elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
                if isinstance(stmt.target, ast.Name):
                    last[stmt.target.id] = (
                        stmt.value if isinstance(stmt, ast.AnnAssign) else None
                    )
            elif isinstance(stmt, (*_FUNCTION_DEFS, ast.ClassDef)):
                last[stmt.name] = None
        for name, value in last.items():
            if not (
                isinstance(value, ast.Constant)
                and not name.startswith("__")
                and type(held.get(name)) in _STAMPED_CONSTANTS
            ):
                continue
            literal, attribute = value.value, held[name]
            if type(literal) is not type(attribute) or literal != attribute:
                return False
        return True

    return not nodes or any(matches(n) for n in nodes)


def _class_members(klass: type) -> list[tuple[str, types.FunctionType]]:
    """The functions defined in the body of `klass`, by attribute name, leaving out
    those generated by decorators such as `attrs.define` or `dataclasses.dataclass`.

    They are the functions compiled from the class's source file (see
    `_class_source_file`) and, of the functions unpickled by value
    (``"<dynamic-code>"``), those whose code is the code compiled from that file at
    their qualified name and first line. If the class has no source file, they are
    the functions compiled from a file or a notebook cell, or unpickled by value, in a
    class body of the class's qualified name, or wrapping (`functools.wraps`) one that
    was."""
    source_file = _class_source_file(klass)
    qualname = _class_qualname(klass)
    lines = None
    members = []
    for name, func in _class_functions(klass):
        filename = func.__code__.co_filename
        if filename == _BY_VALUE_FILENAME:
            if source_file:
                if lines is None:
                    lines = _source_lines(klass, source_file)
                member = _compiled_from(func, source_file, lines)
            else:
                member = _in_class_body(func, qualname)
        elif source_file:
            member = filename == source_file
        else:
            member = _cell_or_file(filename) and _in_class_body(func, qualname)
        if member:
            members.append((name, func))
    return members


def _cell_or_file(filename: str) -> bool:
    """Whether code was compiled from a file or a registered notebook cell, rather
    than generated (by `attrs` or `dataclasses`)"""
    if not filename.startswith("<"):
        return True
    return filename in linecache.cache and not filename.startswith("<attrs generated")


# The class attribute values a class stamp holds: those whose repr is the same in
# every process
_STAMPED_CONSTANTS = (int, float, complex, str, bytes, bool, type(None))


def _class_stamp(klass: type) -> bytes:
    """A digest of what a class runs, but not of the files it names, to check an
    encoding carried on a class against it: its name (cloudpickle does not keep a
    local class's qualified name), the code stamps of the functions of its attributes
    and of the functions they wrap (`functools.wraps`), and its attributes holding
    constants other than dunders"""
    parts = [klass.__name__]
    for name, func in _class_functions(klass):
        for f in (func, *_wrapped_chain(func)):
            parts.append(f"{name}:{_code_stamp(f.__code__).hex()}")
    for name, value in sorted(vars(klass).items()):
        if type(value) in _STAMPED_CONSTANTS and not name.startswith("__"):
            parts.append(f"{name}={type(value).__name__}:{value!r}")
    return blake2b("\0".join(parts).encode(), digest_size=16).digest()


_CLASS_ENCODING_PREFIX = f"class:{AST_ENCODING}:".encode()


def _carried_class_encoding(klass: type) -> bytes | None:
    """The encoding carried on `klass` (see `CARRIED_ENCODING_ATTR`) if it was computed
    for the class it is now (see `_class_stamp`)"""
    carried = vars(klass).get(CARRIED_ENCODING_ATTR)
    if not (
        isinstance(carried, tuple)
        and len(carried) == 3
        and all(isinstance(c, bytes) for c in carried[:2])
        and carried[1].startswith(_CLASS_ENCODING_PREFIX)
        and isinstance(carried[2], tuple)
        and all(isinstance(n, str) for n in carried[2])
    ):
        return None
    return carried[1] if carried[0] == _class_stamp(klass) else None


def _carry_class_encoding(klass: type, encoding: bytes) -> None:
    """Carry `encoding` on `klass` with its class stamp (see `CARRIED_ENCODING_ATTR`),
    unless it is library code (see `is_library`) or does not take attributes"""
    if is_library(klass):
        return
    carried = (
        _class_stamp(klass),
        encoding,
        tuple(sorted(_literal_attributes(klass))),
    )
    if vars(klass).get(CARRIED_ENCODING_ATTR) != carried:
        try:
            setattr(klass, CARRIED_ENCODING_ATTR, carried)
        except (AttributeError, TypeError):
            pass


# The classes this process encoded from their source file with every function defined
# in their body compiled from that file, by id. Other classes (copies unpickled by
# value) take a carried encoding first
_encoded_classes: "weakref.WeakValueDictionary[int, type]" = (
    weakref.WeakValueDictionary()
)


def _class_encoded_here(klass: type) -> bool:
    with _encoded_codes_lock:
        return _encoded_classes.get(id(klass)) is klass


def _encoded_from(klass: type, source_file: str) -> None:
    """Register `klass` as encoded here (see `_encoded_classes`) if every function
    compiled in its body was compiled from `source_file`"""
    qualname = _class_qualname(klass)
    if all(
        f.__code__.co_filename == source_file
        for _, func in _class_functions(klass)
        for f in (func, *_wrapped_chain(func))
        if _in_body_of(f, qualname)
    ):
        with _encoded_codes_lock:
            _encoded_classes[id(klass)] = klass


def _class_definition(klass: type) -> "ast.ClassDef | None":
    """The definition `klass`'s code is encoded from (`_class_source_file`): its node
    when every definition of its qualified name there encodes alike, else None"""
    source_file = _class_source_file(klass)
    if source_file is None:
        return None
    try:
        lines, _ = inspect.findsource(klass)
    except (OSError, TypeError):
        return None
    nodes = _class_nodes(klass, source_file, lines)
    if not nodes or len({encode_ast(n) for n in nodes}) != 1:
        return None
    return nodes[0]


def _class_code(klass: type, cache: Cache) -> bytes:
    """The encoded code of a class: the `ast@1` encoding of its definition, or the
    encoded code of its functions when its source is not available.

    A class this process has encoded from its own source file follows that file.
    Another class (a copy unpickled by value) first takes the encoding carried on it
    (see `CARRIED_ENCODING_ATTR`) if it was computed for the class it is now (see
    `_class_stamp`). The source file is not read for a class that was not defined in
    it (see `_class_source_file`)."""
    if not _class_encoded_here(klass):
        carried = _carried_class_encoding(klass)
        if carried is not None:
            return carried
    source_file = _class_source_file(klass)
    lines = None
    if source_file is not None:
        try:
            lines, _ = inspect.findsource(klass)
        except (OSError, TypeError):
            pass
    if lines is not None:
        try:
            mtime_ns = os.stat(source_file).st_mtime_ns
        except OSError:
            mtime_ns = None
        cache_key = (source_file, mtime_ns, klass.__qualname__)
        cached = _function_bytes_cache.get(cache_key)
        if cached is not None:
            _encoded_from(klass, source_file)
            _carry_class_encoding(klass, cached)
            return cached
        encodings = {encode_ast(n) for n in _class_nodes(klass, source_file, lines)}
        if len(encodings) == 1:
            result = _CLASS_ENCODING_PREFIX + encodings.pop().encode()
            _encoded_from(klass, source_file)
            _carry_class_encoding(klass, result)
            if mtime_ns is not None:
                _function_bytes_cache.put(cache_key, result)
            return result
    return (
        b"class-members:("
        + b",".join(
            name.encode() + b"=" + _function_code(func, cache)
            for name, func in _class_members(klass)
        )
        + b")"
    )


def _class_nodes(klass: type, source_file: str, lines: list[str]) -> list[ast.ClassDef]:
    """Every definition of `klass`'s qualified name (`_class_qualname`) in a source"""
    return [
        node
        for nodes in _definition_nodes(source_file, lines).values()
        for node in nodes
        if isinstance(node, ast.ClassDef) and node.qualname == _class_qualname(klass)
    ]


def _attribute_values(klass: type) -> list[tuple[str, ty.Any]]:
    """The values of `klass` that its code does not carry, by name, sorted: each plain
    attribute in its namespace (not ``__dunder__`` or ``_sunder_``, which the language and
    `enum` reserve, and not a descriptor: a function, a property or a slot, whose code is
    hashed or which holds no value), and the default of each field of an ``attrs`` class
    """
    values = [
        (name, value)
        for name, value in sorted(vars(klass).items())
        if not (name.startswith("_") and name.endswith("_"))
        and not hasattr(type(value), "__get__")
    ]
    if attrs.has(klass):
        values += [
            (f"field:{f.name}", f.default)
            for f in attrs.fields(klass)
            if f.default is not attrs.NOTHING
        ]
    return values


def _literal_attributes(klass: type) -> frozenset[str]:
    """The names `klass`'s encoded definition binds only by assigning a literal at the
    top of its body: its code carries their values as defined. A copy unpickled by
    value takes those carried with its encoding (see `_class_code`)."""
    if not _class_encoded_here(klass) and _carried_class_encoding(klass) is not None:
        return frozenset(vars(klass)[CARRIED_ENCODING_ATTR][2])
    node = _class_definition(klass)
    if node is None:
        return frozenset()
    literal, computed = set(), set()
    for stmt in node.body:
        targets = (
            stmt.targets
            if isinstance(stmt, ast.Assign)
            else [stmt.target] if isinstance(stmt, ast.AnnAssign) and stmt.value else []
        )
        if targets and all(isinstance(t, ast.Name) for t in targets):
            try:
                ast.literal_eval(stmt.value)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                pass
            else:
                literal.update(t.id for t in targets)
                continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue  # binds its own name; its body's names are not attributes
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                computed.add(sub.id)
    return frozenset(literal - computed)


UNHASHED = "__pydra_unhashed__"
"""A class attribute naming the plain attributes `class_digest` leaves out"""


def _computed_attributes(klass: type) -> list[tuple[str, ty.Any]]:
    """The attribute values `class_digest` hashes: `_attribute_values` less those its
    code carries (`_literal_attributes`) and those it names in ``__pydra_unhashed__``"""
    unhashed = set(vars(klass).get(UNHASHED, ()))
    missing = unhashed - set(vars(klass))
    if missing:
        raise AttributeError(
            f"{klass.__qualname__}.{UNHASHED} names {sorted(missing)}, which it does not "
            "define"
        )
    skip = unhashed | _literal_attributes(klass)
    return [(n, v) for n, v in _attribute_values(klass) if n not in skip]


# the hashed attributes of each class at its first digest in this process, by code-hash
# tier: a later change to a class attribute leaves its digest as it was
_attribute_snapshots: (
    "weakref.WeakKeyDictionary[type, dict[tuple[str, bool], bytes]]"
) = weakref.WeakKeyDictionary()


class _Empty:
    """The value of an empty closure cell"""


_EMPTY_CELL = _Empty()


class _CodeWalk:
    """The code a function reaches at a `code_hash` tier and the values it reads.

    Each definition reached is numbered in the order it is found, starting with the
    function at 0, and is encoded once, as its code and the references it reads, so
    cycles and long call chains are walked without recursion. A reference is a
    closure cell, a global (followed through the attributes read from it while it is
    a user module), or a default of a function other than a task's own. It is
    serialized as:

    * library code (see `is_library`) by its qualified name, never its code, when its
      live module holds it at that name, otherwise (a closure made by a library
      factory, a generated function) by its definition, as user code is;
    * a function or class of user code within the tier by its definition number, and
      one outside the tier by its qualified name when its live module holds it there,
      otherwise by its definition;
    * a task class by its hash, or by the qualified name of its function if that is
      library code;
    * any other value by the ordinary value rules, and the type of a user-class
      instance as a reference.

    With a declared `version`, the code of every definition is left out and the
    function's is replaced by its qualified name and the version; the references are
    serialized as they are without it.

    The modules of the library code and of the library-typed values it reaches are
    collected in `modules`, and added to the cache's, for the record kept beside a
    result. The digest of the code of the definitions (see `code_digest`) is added to
    the cache's `digests`.
    """

    def __init__(
        self,
        root: types.FunctionType,
        cache: Cache,
        defaults: bool,
        version: str | None = None,
    ):
        self.cache = cache
        self.code_hash = check_code_hash(cache.code_hash or code_hash_default())
        self.root = root
        self.defaults = defaults
        self.version = version
        self.definitions: list[ty.Any] = [root]
        self.numbers = {id(root): 0}
        # set when a reference is serialized from values, so cannot be memoised
        self.dynamic = False
        self.modules: set[str] = set()
        self.found: set[str] = set()  # the modules of the reference being serialized
        # the references to library code with an identity, and those of the reference
        # being serialized
        self.refs: set[str] = set()
        self.found_refs: set[str] = set()
        # the user definitions outside the tier, referenced by name (see `serialize`)
        self.by_name: list[ty.Any] = []

    def library(self, module: str, kind: str, name: str) -> bytes:
        """The reference ``{kind}:{owner}:{name}`` to library code of `module`, where
        the owner is `library_owner` (RFC 0004 section 4.1)"""
        self.found.add(module)
        owner = library_owner(module)
        ref = f"{kind}:{owner}{name}"
        if owner:
            self.found_refs.add(ref)
        return ref.encode()

    def in_scope(self, obj: ty.Any) -> bool:
        if self.code_hash == "user":
            return True
        return self.code_hash == "module" and obj.__module__ == self.root.__module__

    def number(self, obj: ty.Any) -> int:
        if id(obj) not in self.numbers:
            self.numbers[id(obj)] = len(self.definitions)
            self.definitions.append(obj)
        return self.numbers[id(obj)]

    def function_references(
        self, func: types.FunctionType, prefix: str = ""
    ) -> Iterator[tuple[str, ty.Any]]:
        for name, cell in zip(func.__code__.co_freevars, func.__closure__ or ()):
            try:
                value = cell.cell_contents
            except ValueError:
                value = _EMPTY_CELL
            yield f"{prefix}closure:{name}", value
        namespace = func.__globals__
        found = {}
        for chain in _global_chains(func.__code__):
            if chain[0] not in namespace:
                continue  # a builtin, or not defined
            value, path = namespace[chain[0]], chain[0]
            for attr in chain[1:]:
                if not isinstance(value, types.ModuleType) or (
                    is_library(value) and not _is_unowned_python(value.__name__)
                ):
                    break
                try:
                    value = getattr(value, attr)
                except AttributeError:
                    break
                path += "." + attr
            found[path] = value
        for path in sorted(found):
            yield f"{prefix}global:{path}", found[path]
        if func is not self.root or self.defaults:
            for i, value in enumerate(func.__defaults__ or ()):
                yield f"{prefix}default:{i}", value
            for name, value in sorted((func.__kwdefaults__ or {}).items()):
                yield f"{prefix}kwdefault:{name}", value

    def class_references(self, klass: type) -> Iterator[tuple[str, ty.Any]]:
        for i, base in enumerate(klass.__bases__):
            yield f"base:{i}", base
        for name, func in _class_members(klass):
            yield from self.function_references(func, prefix=f"{name}.")
        try:
            annotations = inspect.get_annotations(klass)
        except Exception:  # an annotation that cannot be evaluated is in the source
            annotations = {}
        for name, annotation in sorted(annotations.items()):
            try:
                yield f"annotation:{name}", type_digest(annotation, self.cache)
            except TypeError as e:
                add_exc_note(
                    e, f"in the annotation of {name!r} of class {klass.__qualname__!r}"
                )
                raise

    def reference(self, name: str, value: ty.Any, reader: ty.Any) -> bytes:
        try:
            return self.serialize(value, name.rpartition(":")[2].split(".")[-1])
        except Exception as e:
            kind, _, var = name.rpartition(":")
            verb = "captured" if kind.endswith("closure") else "read"
            what = "class" if isinstance(reader, type) else "function"
            add_exc_note(
                e,
                f"in {var!r}, {verb} by {what} {reader.__qualname__!r}; pass it as an "
                "input, or give the task a checksum=",
            )
            raise

    def serialize(self, value: ty.Any, name: str) -> bytes:
        if value is _EMPTY_CELL:
            return b"<empty>"
        if isinstance(value, types.ModuleType):
            if is_library(value) and not _is_unowned_python(value.__name__):
                return self.library(value.__name__, "module", value.__name__)
            return f"module:{value.__name__}".encode()
        if isinstance(value, logging.Logger):
            return f"logger:{value.name}".encode()
        if isinstance(value, logging.LoggerAdapter):
            return f"logger:{value.logger.name}".encode()
        if isinstance(value, type) and (fields := get_fields(value)):
            field = fields.get(getattr(value, "_executor_name", None) or "")
            executor = getattr(field, "default", None)
            if (
                isinstance(executor, types.FunctionType)
                and is_library(executor)
                and (owner := _owner_name(executor, holder=value))
            ):
                return self.library(executor.__module__, "lib-task", owner)
            self.dynamic = True
            return b"task:" + bytes(hash_single(value, self.cache))
        if isinstance(value, (types.FunctionType, type)):
            library = is_library(value) and not _is_unowned_python(value.__module__)
            if library and (owner := _owner_name(value)):
                ref = self.library(value.__module__, "lib", owner)
                wrapped = vars(value).get("__wrapped__")
                if isinstance(value, types.FunctionType) and wrapped is not None:
                    self.dynamic = True
                    ref += b"(wraps:" + self.serialize(wrapped, name) + b")"
                return ref
            if not library and not self.in_scope(value):
                if owner := _owner_name(value):
                    self.by_name.append(value)
                    return f"name:{owner}".encode()
            return f"#{self.number(value)}".encode()
        if isinstance(value, types.MethodType):
            self.dynamic = True
            return (
                b"method:("
                + self.serialize(value.__func__, name)
                + b","
                + self.serialize(value.__self__, name)
                + b")"
            )
        if isinstance(value, (types.BuiltinFunctionType, types.MethodWrapperType)):
            owner = value.__self__
            if owner is None or isinstance(owner, types.ModuleType):
                module = getattr(value, "__module__", None) or owner.__name__
                return self.library(module, "lib", f"{module}.{value.__qualname__}")
            self.dynamic = True
            return (
                f"method:({value.__name__},".encode()
                + self.serialize(owner, name)
                + b")"
            )
        if isinstance(
            value,
            (
                types.MethodDescriptorType,
                types.WrapperDescriptorType,
                types.ClassMethodDescriptorType,
                types.GetSetDescriptorType,
                types.MemberDescriptorType,
            ),
        ):
            return self.library(
                value.__objclass__.__module__,
                "lib",
                f"{_qualified_name(value.__objclass__)}.{value.__name__}",
            )
        if isinstance(value, functools.partial):
            self.dynamic = True
            return (
                b"partial:("
                + self.serialize(value.func, name)
                + b",args:("
                + b",".join(self.serialize(a, name) for a in value.args)
                + b"),keywords:("
                + b",".join(
                    k.encode() + b"=" + self.serialize(v, name)
                    for k, v in sorted(value.keywords.items())
                )
                + b"))"
            )
        if (owner := _library_instance_name(value, name)) is not None:
            return self.library(owner[0], "lib", f"{owner[0]}.{owner[1]}")
        tp = type(value)
        wrapped = getattr(value, "__dict__", {}).get("__wrapped__")
        self.dynamic = True
        if is_library(tp):
            self.found.add(type_module(tp))
        if wrapped is not None and callable(value) and is_library(tp):
            return (
                f"wrapper:{_qualified_name(tp)}(".encode()
                + self.serialize(wrapped, name)
                + b")"
            )
        if isinstance(value, (dict, list, set, bytearray)):
            logger.debug("%r is mutable and is hashed by the value it holds now", name)
        ref = b"value:" + bytes(hash_single(value, self.cache))
        if not is_library(tp):
            ref += b",type:" + self.serialize(tp, name)
        return ref

    def checked(self, obj: ty.Any) -> list[tuple[str, ty.Any]]:
        """What a memoised walk must find unchanged in `obj`: its references and its
        code (a function's code object, a class's member functions)"""
        if isinstance(obj, type):
            refs = list(self.class_references(obj))
            return refs + [(f"member:{n}", f) for n, f in _class_members(obj)]
        return list(self.function_references(obj)) + [("code", obj.__code__)]

    def __iter__(self) -> Iterator[bytes]:
        """The serialized code: the function's code (or declared version) alone if it
        reads no references (so equal at every tier), otherwise tagged by the tier and
        followed by its references and the definitions they reach.

        The walk is memoised per process by function, tier and ``PYDRA_USER_PACKAGES``
        (see `_WalkMemo`)."""
        key = (self.code_hash, self.defaults, os.environ.get(USER_PACKAGES_ENV_VAR, ""))
        with _walk_memo_lock:
            memo = _walk_memo.get(self.root, {}).get(key)
        entries = self.replay(memo) if memo is not None else None
        if entries is None:
            self.definitions = [self.root]
            self.numbers = {id(self.root): 0}
            entries, memo = self.walk(key)
            with _walk_memo_lock:
                _walk_memo.setdefault(self.root, {})[key] = memo
        self.cache.modules.update(self.modules)
        self.cache.refs.update(self.refs)
        self.cache.keepalive.append(self.root)
        digest = self.cache.digests[id(self.root)] = sha256(
            b"".join(len(code).to_bytes(8, "big") + code for code, _ in entries)
        ).hexdigest()
        if self.version is not None:
            identity = f"{_qualified_name(self.root)}=={self.version}"
            self.cache.declared.setdefault(identity, set()).add(digest)
            self.cache.versioned[identity] = TaskFunction(self.root, self.version)
            declared = f"version:{identity}"
            entries = [(declared.encode(), entries[0][1])] + [
                (b"", refs) for _, refs in entries[1:]
            ]
        if len(entries) == 1 and not entries[0][1]:
            yield entries[0][0]
            return
        yield f"{self.code_hash}/".encode() + entries[0][0]
        yield b",refs:(" + entries[0][1] + b")"
        for n, (code, refs) in enumerate(entries[1:], start=1):
            yield f",#{n}=(".encode() + code + b",refs:(" + refs + b"))"

    def walk(self, key: tuple) -> tuple[list[tuple[bytes, bytes]], "_WalkMemo"]:
        memo = _WalkMemo(self.root, key)
        self.modules, self.refs = set(), set()
        entries = []
        n = 0
        while n < len(self.definitions):
            obj = self.definitions[n]
            if is_library(obj) and not _is_unowned_python(obj.__module__):
                memo.modules.add(obj.__module__)
            if isinstance(obj, type):
                code = _class_code(obj, self.cache)
                try:
                    source_file = inspect.getsourcefile(obj)
                except (OSError, TypeError):
                    source_file = None
            else:
                code = _function_code(obj, self.cache)
                source_file = obj.__code__.co_filename
            if source_file and source_file not in memo.files:
                memo.files[source_file] = _mtime(source_file)
            checked, refs, statics = [], [], []
            for name, value in self.checked(obj):
                if name == "code" or name.startswith("member:"):
                    checked.append((name, memo.ref(value)))
                    continue
                self.dynamic, self.found, self.found_refs = False, set(), set()
                ref = self.reference(name, value, obj)
                refs.append(name.encode() + b"=" + ref)
                held = None if self.dynamic else memo.ref(value)
                (self.modules if held is None else memo.modules).update(self.found)
                (self.refs if held is None else memo.refs).update(self.found_refs)
                checked.append((name, held))
                statics.append(None if held is None else ref)
            memo.checked.append(checked)
            memo.codes.append(code)
            memo.parts.append(statics)
            entries.append((code, b",".join(refs)))
            n += 1
        memo.definitions = [memo.ref(d) for d in self.definitions]
        if None in memo.definitions:
            memo.definitions = []  # cannot be checked, so never replayed
        self.modules.update(memo.modules)
        self.refs.update(memo.refs)
        return entries, memo

    def replay(self, memo: "_WalkMemo") -> list[tuple[bytes, bytes]] | None:
        """The entries of a memoised walk if it still holds, otherwise None"""
        definitions = [ref() for ref in memo.definitions]
        if not definitions or any(d is None for d in definitions):
            return None
        if any(_mtime(f) != mtime for f, mtime in memo.files.items()):
            return None
        self.definitions = definitions
        self.numbers = {id(d): i for i, d in enumerate(definitions)}
        self.modules, self.refs = set(memo.modules), set(memo.refs)
        entries = []
        for obj, checked, code, statics in zip(
            definitions, memo.checked, memo.codes, memo.parts
        ):
            current = self.checked(obj)
            if len(current) != len(checked) or any(
                name != was or (held is not None and held() is not value)
                for (name, value), (was, held) in zip(current, checked)
            ):
                return None
            parts = []
            for (name, value), static in zip(_references(current), statics):
                if static is None:
                    self.found, self.found_refs = set(), set()
                    static = self.reference(name, value, obj)
                    self.modules.update(self.found)
                    self.refs.update(self.found_refs)
                parts.append(name.encode() + b"=" + static)
            entries.append((code, b",".join(parts)))
        if len(self.definitions) != len(definitions):
            return None  # a reference serialized again reached another definition
        return entries


def _references(checked: list[tuple[str, ty.Any]]) -> list[tuple[str, ty.Any]]:
    return [
        (name, value)
        for name, value in checked
        if name != "code" and not name.startswith("member:")
    ]


def _mtime(path: str) -> int | None:
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None


class _WalkMemo:
    """A memoised `_CodeWalk`, holding nothing it reached alive: weak references to
    the definitions it reached, to what each read and to their code, the code, the
    serialization of each reference that is not serialized from values (None for
    those that are, or that cannot be referenced weakly), the mtimes of the source
    files reached, and the modules of the library code reached by the definitions
    and by the references it serialized. It is reused while those files keep their
    mtimes and every reference read is still the same object, and dropped when any of
    them dies."""

    def __init__(self, root: types.FunctionType, key: tuple):
        self.definitions: list[weakref.ref] = []
        self.checked: list[list[tuple[str, weakref.ref | None]]] = []
        self.codes: list[bytes] = []
        self.parts: list[list[bytes | None]] = []
        self.files: dict[str, int | None] = {}
        self.modules: set[str] = set()
        self.refs: set[str] = set()
        root_ref = weakref.ref(root)
        memo_ref = weakref.ref(self)
        lock, memos_by_root = (
            _walk_memo_lock,
            _walk_memo,
        )  # module globals are None at teardown

        def drop(_):
            with lock:
                root = root_ref()
                memos = memos_by_root.get(root) if root is not None else None
                memo = memo_ref()
                if memos is not None and memo is not None and memos.get(key) is memo:
                    del memos[key]

        self._drop = drop

    def ref(self, obj: ty.Any) -> weakref.ref | None:
        try:
            return weakref.ref(obj, self._drop)
        except TypeError:
            return None


# Memoised walks by function, then by tier, defaults and ``PYDRA_USER_PACKAGES``
_walk_memo: "weakref.WeakKeyDictionary[types.FunctionType, dict]" = (
    weakref.WeakKeyDictionary()
)
_walk_memo_lock = threading.RLock()


@attrs.frozen
class TaskFunction:
    """The function of a task as it enters the checksum. It is hashed as the function
    is, except for its defaults, which are hashed as the task's inputs, and for its
    code, which a declared `version` replaces (see `_CodeWalk`)."""

    function: types.FunctionType
    version: str | None = None


@attrs.frozen
class _VersionedExecutor:
    """The executor field of a task class with a declared version, hashed as the field
    is with its default function replaced by its `TaskFunction`"""

    field: ty.Any
    version: str


@register_serializer
def bytes_repr_versioned_executor(
    obj: _VersionedExecutor, cache: Cache
) -> Iterator[bytes]:
    cls = type(obj.field)
    yield f"{cls.__module__}.{cls.__name__}:{{".encode()
    dct = attrs.asdict(obj.field, recurse=False, filter=hashed_attribute)
    dct["default"] = TaskFunction(dct["default"], version=obj.version)
    yield from bytes_repr_mapping_contents(dct, cache)
    yield b"}"


def _versioned_fields(klass: type) -> list[ty.Any]:
    """The fields of a task class as they are hashed: the executor of a class with a
    declared version by its version (see `_VersionedExecutor`)"""
    version = getattr(klass, "_version", None)
    executor = getattr(klass, "_executor_name", None)
    return [
        (
            _VersionedExecutor(field, version)
            if version is not None
            and field.name == executor
            and isinstance(field.default, types.FunctionType)
            else field
        )
        for field in get_fields(klass)
    ]


def _bytes_repr_code(
    obj: types.FunctionType, cache: Cache, defaults: bool, version: str | None = None
) -> Iterator[bytes]:
    yield b"function:("
    if in_stdlib(obj):
        name = f"{obj.__module__}.{obj.__name__}"
        yield (name if version is None else f"version:{name}=={version}").encode()
    else:
        yield from _CodeWalk(obj, cache, defaults, version)
    yield b")"


def code_digest(obj: ty.Any, code_hash: str | None = None) -> str | None:
    """The digest of the code a function, or a Python task class's function, reaches
    at the `code_hash` tier (the task's, or `code_hash_default`): the `ast@1`
    encoding, or tagged byte-code, of each definition reached, without the values it
    reads. It is what a declared ``version`` stands for, so it is recorded beside the
    results of a versioned task, and a project can check its versions against a
    committed table of digests. None for a standard-library function."""
    if isinstance(obj, type):
        field = get_fields(obj).get(getattr(obj, "_executor_name", None) or "")
        code_hash = code_hash or getattr(obj, "_code_hash", None)
        obj = getattr(field, "default", None)
    if not isinstance(obj, types.FunctionType):
        raise TypeError(f"{obj!r} is not a function or a Python task class")
    cache = Cache(code_hash=code_hash)
    for _ in _bytes_repr_code(obj, cache, defaults=False):
        pass
    return cache.digests.get(id(obj))


def is_user_class(klass: type) -> bool:
    """Whether `klass` is user code, which is identified by its code (see
    `class_digest`): neither standard library nor library code (see `is_library`)"""
    return not in_stdlib(klass) and not is_library(klass)


def _class_digest(klass: type, cache: Cache) -> str:
    """`class_digest` with the memo of `cache`"""
    done = cache.classes.get(klass)
    if done is not None:
        return done
    if klass in cache._classes_open:
        # a method of the class reads an instance of it: the class is being walked
        return f"class@1:recursive:{_qualified_name(klass)}"
    cache._classes_open.add(klass)
    try:
        h = sha256()
        for chunk in _CodeWalk(klass, cache, defaults=True):
            h.update(chunk)
        h.update(_attribute_bytes(klass, cache))
    finally:
        cache._classes_open.discard(klass)
    digest = cache.classes[klass] = f"class@1:{h.hexdigest()}"
    return digest


def _attribute_bytes(klass: type, cache: Cache) -> bytes:
    """The hashed `_computed_attributes` of `klass`, as at its first digest in this
    process"""
    try:
        snapshots = _attribute_snapshots.setdefault(klass, {})
    except TypeError:  # a class that cannot be weakly referenced is not snapshotted
        snapshots = {}
    key = (cache.code_hash or code_hash_default(), cache.reduce)
    done = snapshots.get(key)
    if done is None:
        done = snapshots[key] = b"".join(
            b"attr:" + name.encode() + b"=" + hash_single(value, cache)
            for name, value in _computed_attributes(klass)
        )
    return done


def class_digest(klass: type, code_hash: str | None = None) -> str:
    """``class@1:<sha256>``, the digest of a user class (RFC 0004 section 4.2): its
    code, which is the ``ast@1`` encoding of its whole definition, every method
    included (see `_class_code`), followed by the references the walk yields for it:
    its bases, walked as classes in turn, and the closures, globals and defaults of its
    methods, walked as functions, so a base class's method or a module-level helper a
    method calls is in it, and the values of its plain attributes whose assignment is
    not a literal, as at the class's first digest in the process
    (`_computed_attributes`; ``__pydra_unhashed__ = ("name", ...)`` leaves attributes
    out). A class pickled by value after it was hashed keeps its encoding where its
    source cannot be read (see `_class_code`). `code_hash` is the tier of the walk
    (`code_hash_default` when None)."""
    return _class_digest(klass, Cache(code_hash=code_hash))


def type_digest(tp: ty.Any, cache: Cache | None = None) -> str:
    """``type@1:<sha256>``, the digest of a type (RFC 0004 section 5.1). It is the same
    on every Python minor pydra supports: a union is the sorted, de-duplicated digests
    of its flattened members, whatever its spelling, and ``Literal`` is order-free."""
    return "type@1:" + _type_token(tp, cache or Cache()).decode()


def library_modules(func: types.FunctionType) -> frozenset[str]:
    """The modules of the library code, and of the library-typed values, that `func`
    reaches at the ``"user"`` tier, and `func`'s own if it is library code (see
    `is_library`). It walks the function again, so it is for a task whose checksum
    did not walk it at that tier."""
    if in_stdlib(func) or is_library(func):
        return frozenset({func.__module__})
    cache = Cache(code_hash="user")
    for _ in _CodeWalk(func, cache, defaults=False):
        pass
    return frozenset(cache.modules)


@register_serializer
def bytes_repr_function(obj: types.FunctionType, cache: Cache) -> Iterator[bytes]:
    """Serialize a function by the `ast@1` encoding of its source (see `encode_ast`),
    falling back to its byte-code, tagged with the Python version, when the source is
    not available, together with the code it reaches at the cache's `code_hash` tier
    and the values it reads (see `_CodeWalk`)"""
    yield from _bytes_repr_code(obj, cache, defaults=True)


@register_serializer
def bytes_repr_task_function(obj: TaskFunction, cache: Cache) -> Iterator[bytes]:
    yield from _bytes_repr_code(
        obj.function, cache, defaults=False, version=obj.version
    )


def hashed_attribute(attribute: "attrs.Attribute", value: ty.Any = None) -> bool:
    """Whether an attrs attribute is part of the identity of its instance: the attributes
    that take part in comparisons, except documentation (``metadata={"pydra.documentation":
    True}``, a field's ``help``), which attrs equality sees and an identity does not, and
    an attribute marked ``hash_if_set`` (`hash_if_set_field`) while it is its default, so
    that adding such an attribute leaves the hash of every object that does not set it
    unchanged"""
    if attribute.metadata.get("hash_if_set"):
        _check_hash_if_set_default(attribute.name, attribute.default)
        if value is attribute.default:
            return False
    return bool(attribute.eq) and not attribute.metadata.get(
        "pydra.documentation", False
    )


def hash_if_set_field(default: bool | None = None) -> ty.Any:
    """An attrs field that is hashed only when it is not ``default``, which is ``None``,
    ``True`` or ``False`` (compared by identity); any other default raises ``TypeError``.
    """
    _check_hash_if_set_default("a hash_if_set field", default)
    return attrs.field(default=default, metadata={"hash_if_set": True})


def _check_hash_if_set_default(name: str, default: ty.Any) -> None:
    if not (default is None or isinstance(default, bool)):
        raise TypeError(
            f"{name} is hashed only when set, so its default must be None, True or "
            f"False, not {default!r}"
        )


def bytes_repr_mapping_contents(mapping: Mapping, cache: Cache) -> Iterator[bytes]:
    """Serialize the contents of a mapping

    Concatenates byte-serialized keys and hashed values.

    .. code-block:: python

        >>> from pydra.utils.hash import bytes_repr_mapping_contents, Cache
        >>> generator = bytes_repr_mapping_contents({"a": 1, "b": 2}, Cache())
        >>> b''.join(generator)
        b'str:1:a=...str:1:b=...'
    """
    try:
        keys = sorted(mapping)
    except TypeError:  # keys with no order: order the entries by their hashes
        keys = sorted(
            mapping,
            key=lambda k: (
                bytes(hash_single(k, cache)),
                bytes(hash_single(mapping[k], cache)),
            ),
        )
    for key in keys:
        yield from bytes_repr(key, cache)
        yield b"="
        yield bytes(hash_single(mapping[key], cache))
        yield b","


def bytes_repr_sequence_contents(seq: Sequence, cache: Cache) -> Iterator[bytes]:
    """Serialize the contents of a sequence

    Concatenates hashed values.

    .. code-block:: python

        >>> from pydra.utils.hash import bytes_repr_sequence_contents, Cache
        >>> generator = bytes_repr_sequence_contents([1, 2], Cache())
        >>> list(generator)
        [b'\x6d...', b'\xa3...']
    """
    for val in seq:
        yield bytes(hash_single(val, cache))


if HAVE_NUMPY:

    def _dtype_key(dtype: numpy.dtype) -> ty.Any:
        """The canonical key of ``dtype``: its ``str`` (byte order and units), a
        subarray's ``(base key, shape)``, or a structured dtype's itemsize and its
        fields' ``(name, title, key, offset)`` in order"""
        if dtype.names is not None:
            fields = []
            for name in dtype.names:
                field, offset, *title = dtype.fields[name]
                fields.append((name, *(title or [None]), _dtype_key(field), offset))
            return ("struct", dtype.itemsize, fields)
        if dtype.subdtype is not None:
            base, shape = dtype.subdtype
            return (_dtype_key(base), shape)
        return dtype.str

    @register_serializer(numpy.generic)
    @register_serializer(numpy.ndarray)
    def bytes_repr_numpy(obj: numpy.ndarray, cache: Cache) -> Iterator[bytes]:
        """The class, dtype (`_dtype_key`), shape and C-order data: equal values in any
        memory layout hash equal"""
        cls = obj.__class__
        key = _dtype_key(obj.dtype)
        yield f"{cls.__module__}{cls.__name__}:{key}:{obj.shape}:".encode()
        if isinstance(obj, numpy.ma.MaskedArray):
            # the data under a mask is not the value: the mask is
            yield b"mask:"
            yield numpy.ma.getmaskarray(obj).tobytes(order="C")
        if holds_references(obj.dtype):
            # the bytes of such an array are pointers: digest the elements, at any depth
            elements = obj.ravel().tolist()
            # the cache is keyed by ``id``, so these temporaries must outlive this call
            cache.keepalive.append(elements)
            yield from bytes_repr_sequence_contents(elements, cache)
        else:
            yield obj.tobytes(order="C")


def _register_pandas() -> None:
    import pandas

    def values_repr(obj: ty.Any, cache: Cache) -> Iterator[bytes]:
        """The dtype and values of a Series or Index: an extension dtype's type, name
        and metadata, then its NA mask and factorize values"""
        dtype = obj.dtype
        if isinstance(dtype, numpy.dtype):
            yield bytes(hash_single(obj.to_numpy(), cache))
            return
        yield f"{_qualified_name(type(dtype))}:{dtype.name}:".encode()
        yield from bytes_repr_sequence_contents(
            [getattr(dtype, attr) for attr in dtype._metadata], cache
        )
        yield bytes(hash_single(numpy.asarray(obj.isna()), cache))
        yield bytes(hash_single(obj.array._values_for_factorize()[0], cache))

    def prefix(obj: ty.Any) -> bytes:
        return f"{obj.__class__.__module__}.{obj.__class__.__name__}:".encode()

    def bytes_repr_index(obj: pandas.Index, cache: Cache) -> Iterator[bytes]:
        yield prefix(obj)
        yield from bytes_repr_sequence_contents(list(obj.names), cache)
        yield from values_repr(obj, cache)

    def bytes_repr_series(obj: pandas.Series, cache: Cache) -> Iterator[bytes]:
        yield prefix(obj)
        yield from bytes_repr_sequence_contents([obj.name, obj.attrs, obj.index], cache)
        yield from values_repr(obj, cache)

    def bytes_repr_dataframe(obj: pandas.DataFrame, cache: Cache) -> Iterator[bytes]:
        yield prefix(obj)
        yield from bytes_repr_sequence_contents(
            [obj.attrs, obj.index, obj.columns], cache
        )
        for i in range(obj.shape[1]):
            yield from values_repr(obj.iloc[:, i], cache)

    for cls, func in (
        (pandas.Index, bytes_repr_index),
        (pandas.Series, bytes_repr_series),
        (pandas.DataFrame, bytes_repr_dataframe),
    ):
        if bytes_repr.dispatch(cls) is bytes_repr.registry[object]:
            register_serializer(cls, func)


# the serializers of optional libraries, registered once the library is imported
_OPTIONAL_SERIALIZERS: dict[str, ty.Callable[[], None]] = {"pandas": _register_pandas}
_optional_registered: set[str] = set()
_optional_lock = threading.Lock()


def _register_imported_serializers() -> bool:
    """Register the serializers of the optional libraries imported since the last call;
    whether any were"""
    pending = [
        name
        for name in _OPTIONAL_SERIALIZERS
        if name not in _optional_registered and name in sys.modules
    ]
    if not pending:
        return False
    with _optional_lock:
        for name in pending:
            if name not in _optional_registered:
                _OPTIONAL_SERIALIZERS[name]()
                _optional_registered.add(name)
    return True


NUMPY_CHUNK_LEN = 8192


def is_user_code(code: types.CodeType, globals_: Mapping[str, ty.Any]) -> bool:
    """Whether the code object ``code``, running with the namespace ``globals_``, is
    code the walk reads as user code: the rule of `is_library` for a function, and not
    code that `attrs`, `dataclasses` or ``namedtuple`` generate (see `_cell_or_file`)"""
    if not _cell_or_file(code.co_filename):
        return False
    module = globals_.get("__name__") or ""
    return _is_unowned_python(module) or not _code_is_library(code, module, globals_)


def _definition_codes(obj: ty.Any) -> set[types.CodeType]:
    """The code objects of a function, or of the methods of a class, and those nested
    in them (inner functions, lambdas, comprehensions)"""
    funcs = [f for _, f in _class_members(obj)] if isinstance(obj, type) else [obj]
    codes: set[types.CodeType] = set()
    todo = [f.__code__ for f in funcs]
    while todo:
        code = todo.pop()
        codes.add(code)
        todo.extend(c for c in code.co_consts if isinstance(c, types.CodeType))
    return codes


def _input_roots(value: ty.Any, seen: set[int]) -> Iterator[ty.Any]:
    """The functions and user classes whose code the identity of the input ``value``
    keys: a function, the function of a method or partial, the class of a user-class
    instance, at any depth of the containers that hold them"""
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, types.MethodType):
        yield from _input_roots(value.__func__, seen)
        yield from _input_roots(value.__self__, seen)
    elif isinstance(value, functools.partial):
        yield from _input_roots(value.func, seen)
        for item in (*value.args, *value.keywords.values()):
            yield from _input_roots(item, seen)
    elif isinstance(value, types.FunctionType):
        yield value
    elif isinstance(value, type):
        if is_user_class(value):
            yield value
    elif isinstance(value, Mapping):
        for item in (*value.keys(), *value.values()):
            yield from _input_roots(item, seen)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            yield from _input_roots(item, seen)
    elif is_user_class(type(value)):
        yield type(value)
        for item in getattr(value, "__dict__", {}).values():
            yield from _input_roots(item, seen)


def reached_definitions(
    func: types.FunctionType,
    inputs: Mapping[str, ty.Any] | None = None,
    code_hash: str | None = None,
) -> tuple[frozenset[types.CodeType], frozenset[types.CodeType]]:
    """The code objects the identity of a task keyed by ``func`` and ``inputs`` reaches
    at the ``code_hash`` tier (`code_hash_default` when None), and those it references
    by name only, which at the ``function`` and ``module`` tiers are the user code
    outside the tier. The code reached is that of the walk of ``func`` and of the walk
    of each function, and of the class of each user-class instance, among ``inputs``."""
    cache = Cache(code_hash=code_hash)
    tier = check_code_hash(code_hash or code_hash_default())
    key = (tier, False, os.environ.get(USER_PACKAGES_ENV_VAR, ""))
    roots = [(func, False)]
    seen: set[int] = set()
    roots += [(r, True) for v in (inputs or {}).values() for r in _input_roots(v, seen)]
    keyed: set[types.CodeType] = set()
    named: set[types.CodeType] = set()
    for root, defaults in roots:
        if isinstance(root, types.FunctionType) and in_stdlib(root):
            continue
        if is_library(root) and not _is_unowned_python(root.__module__):
            continue
        walk = _CodeWalk(root, cache, defaults=defaults)
        walk.walk(key)
        for obj in walk.definitions:
            keyed |= _definition_codes(obj)
        for obj in walk.by_name:
            named |= _definition_codes(obj)
    return frozenset(keyed), frozenset(named - keyed)
