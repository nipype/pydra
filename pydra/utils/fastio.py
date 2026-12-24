# Copyright 2016 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# Adapted from fastio.walk ("Routines for multi-threaded i/o", The TensorFlow Authors,
# Apache-2.0): scandir instead of listdir and isdir, per-file work as items of the pool,
# threads started as work appears, results in os.walk order, and errors collected and
# raised instead of printed.
"""Multithreaded directory walks for hashing file sets.

:func:`walk` lists directories and applies a function to every file in a pool of
threads, taking work from a LIFO stack, and returns the results in :func:`os.walk`
order. :func:`ordered_map` applies a function to items in a pool and yields the results
in input order. The pool is at most ``PYDRA_IO_THREADS`` threads (see
:func:`io_threads`), the calling thread included, and a thread is started only when
there is work waiting for it, so a size of 1 or a single item runs in the calling
thread.
"""

from __future__ import annotations

import itertools
import os
import threading
import typing as ty
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor

R = ty.TypeVar("R")
T = ty.TypeVar("T")

IO_THREADS_ENV_VAR = "PYDRA_IO_THREADS"


def io_threads() -> int:
    """The pool size: ``PYDRA_IO_THREADS`` if set, else ``min(32, cpus + 4)``, the
    formula of ``ThreadPoolExecutor``'s default for I/O-bound work, over the CPUs this
    process may run on."""
    value = os.environ.get(IO_THREADS_ENV_VAR)
    if value is None:
        return min(32, _usable_cpus() + 4)
    try:
        threads = int(value)
    except ValueError:
        threads = 0
    if threads < 1:
        raise ValueError(
            f"{IO_THREADS_ENV_VAR} must be a positive integer, not {value!r}"
        )
    return threads


def _usable_cpus() -> int:
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _pool_size(threads: int | None) -> int:
    if threads is None:
        return io_threads()
    if threads < 1:
        raise ValueError(f"threads must be at least 1, not {threads}")
    return threads


class WalkError(OSError):
    """Directories that could not be listed, as sorted ``(path, error)`` pairs in
    ``errors``."""

    def __init__(self, errors: list[tuple[str, OSError]]):
        self.errors = errors
        super().__init__(
            f"{len(errors)} directories could not be listed, first "
            f"{errors[0][0]}: {errors[0][1]}"
        )


def walk(
    top: str | os.PathLike[str],
    per_file: ty.Callable[[str], R],
    *,
    threads: int | None = None,
    on_error: ty.Callable[[str, OSError], None] | None = None,
) -> list[tuple[str, list[str], list[tuple[str, R]]]]:
    """Walk ``top`` as ``os.walk(top)`` does, calling ``per_file`` on each file's path in
    a pool of up to ``threads`` (default `io_threads`), the calling thread included.

    Returns ``(root, dirs, [(file name, per_file(path)), ...])`` for each directory in
    top-down order, names sorted. A symlink to a directory is listed in ``dirs`` and not
    entered; anything that is not a directory, broken symlinks included, is a file.
    ``top`` that is not a directory gives ``[]``. Directories that cannot be listed are
    passed to ``on_error`` after the walk, else raised as `WalkError`; an exception from
    ``per_file`` stops the walk and is raised.
    """
    size = _pool_size(threads)
    root = os.fspath(top)
    if not os.path.isdir(root):
        return []
    lock = threading.Lock()
    has_work = threading.Condition(lock)
    pending: list[tuple[bool, str]] = [(True, root)]
    # idle: threads not holding an item, the calling thread and those just started
    state = {"tasks": 1, "idle": 1, "stop": False}
    helpers: list[threading.Thread] = []
    listings: dict[str, tuple[list[str], list[str]]] = {}
    results: dict[str, ty.Any] = {}
    errors: list[tuple[str, OSError]] = []
    failures: list[BaseException] = []

    def list_dir(path: str) -> list[tuple[bool, str]]:
        try:
            with os.scandir(path) as listing:
                entries = list(listing)
        except OSError as error:
            with lock:
                errors.append((path, error))
            return []
        dirs, files, children = [], [], []
        for entry in entries:
            try:
                is_dir = entry.is_dir()
            except OSError:
                is_dir = False
            if not is_dir:
                files.append(entry.name)
                children.append((False, entry.path))
                continue
            dirs.append(entry.name)
            try:
                is_link = entry.is_symlink()
            except OSError:
                is_link = False
            if not is_link:
                children.append((True, entry.path))
        with lock:
            listings[path] = (sorted(dirs), sorted(files))
        return children

    def worker() -> None:
        while True:
            with lock:
                while not pending and state["tasks"] and not state["stop"]:
                    has_work.wait()
                if state["stop"] or not state["tasks"]:
                    return
                is_dir, path = pending.pop()
                state["idle"] -= 1
            try:
                if is_dir:
                    children = list_dir(path)
                else:
                    value = per_file(path)
                    children = []
            except BaseException as error:
                with lock:
                    failures.append(error)
                    state["stop"] = True
                    has_work.notify_all()
                return
            with lock:
                if not is_dir:
                    results[path] = value
                pending.extend(children)
                state["tasks"] += len(children) - 1
                state["idle"] += 1
                waiting = len(pending) - state["idle"]
                while waiting > 0 and len(helpers) < size - 1 and not state["stop"]:
                    helper = threading.Thread(
                        target=worker,
                        name=f"pydra.fastio {len(helpers)}",
                        daemon=True,
                    )
                    helpers.append(helper)
                    state["idle"] += 1
                    waiting -= 1
                    helper.start()
                if not state["tasks"]:
                    has_work.notify_all()
                elif children:
                    has_work.notify(len(children))

    try:
        worker()
    finally:
        with lock:
            state["stop"] = True
            has_work.notify_all()
            started = list(helpers)
        for helper in started:
            helper.join()
    if failures:
        raise failures[0]
    errors.sort(key=lambda e: e[0])
    if errors and on_error is None:
        raise WalkError(errors)
    for path, error in errors:
        on_error(path, error)
    walked = []
    stack = [root]
    while stack:
        path = stack.pop()
        if path not in listings:
            continue
        dirs, files = listings[path]
        walked.append(
            (path, dirs, [(f, results[os.path.join(path, f)]) for f in files])
        )
        stack.extend(os.path.join(path, d) for d in reversed(dirs))
    return walked


def ordered_map(
    fn: ty.Callable[[T], R], items: ty.Iterable[T], *, threads: int | None = None
) -> ty.Iterator[R]:
    """Yield ``fn(item)`` for each of ``items`` in order, computed in a pool of up to
    ``threads`` (default `io_threads`), started as items are submitted; one item runs
    in the calling thread. An exception from ``fn`` is raised here and the
    items not yet started are cancelled."""
    size = _pool_size(threads)
    rest = iter(items)
    head = list(itertools.islice(rest, 2))
    if size == 1 or len(head) < 2:
        yield from map(fn, itertools.chain(head, rest))
        return
    window_size = 2 * size
    window: deque[Future] = deque()
    with ThreadPoolExecutor(size, thread_name_prefix="pydra.fastio") as pool:
        try:
            for item in itertools.chain(head, rest):
                window.append(pool.submit(fn, item))
                if len(window) >= window_size:
                    yield window.popleft().result()
            while window:
                yield window.popleft().result()
        finally:
            for future in window:
                future.cancel()
