"""Links from names people can follow to the directories of results (see
`~pydra.engine.store.RUNS_DIR` and `~pydra.engine.store.NODES_DIR`)."""

import errno
import logging
import os
from pathlib import Path
from uuid import uuid4

from pydra.utils.storagedir import IS_WINDOWS

logger = logging.getLogger("pydra")

_NO_PRIVILEGE = 1314  # ERROR_PRIVILEGE_NOT_HELD
_NO_SYMLINKS = frozenset({errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS})
_none_reported = False


def make_link(link: Path, target: Path, *, update: bool = False) -> None:
    """Make ``link`` a relative symlink to the directory ``target``; one that cannot be
    made is logged.

    An existing link is kept. With ``update`` nothing but an existing link that names
    another directory is written: it is replaced.
    """
    try:
        relative = os.path.relpath(target, start=link.parent)
        if not update:
            link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            if not update or os.readlink(link) == relative:
                return
            temporary = link.with_name(f".{link.name}-{uuid4().hex}.tmp")
            try:
                temporary.symlink_to(relative, target_is_directory=True)
                try:
                    os.replace(temporary, link)
                except PermissionError:  # Windows, onto a link to a directory
                    link.unlink()
                    os.replace(temporary, link)
            finally:
                temporary.unlink(missing_ok=True)
        elif link.exists():
            logger.warning(
                "Cannot create cache reference %s because a non-symlink path exists",
                link,
            )
        elif not update:
            link.symlink_to(relative, target_is_directory=True)
    except FileExistsError:
        pass
    except (OSError, ValueError) as exc:  # ValueError: on another Windows drive
        report_no_link("cache", link, target, exc)


def report_no_link(kind: str, link: Path, target: Path, exc: Exception) -> None:
    """Log that ``link`` could not be made: once per process if the filesystem or the
    user can make no symlink at all, which every later link would repeat"""
    global _none_reported
    refused = isinstance(exc, OSError) and (
        exc.errno in _NO_SYMLINKS or (IS_WINDOWS and exc.winerror == _NO_PRIVILEGE)
    )
    if refused and _none_reported:
        return
    _none_reported = _none_reported or refused
    logger.warning(
        "Could not create %s reference %s -> %s: %s%s",
        kind,
        link,
        target,
        exc,
        " (no link is made here; not reported again)" if refused else "",
    )
