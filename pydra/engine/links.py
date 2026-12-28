"""Links from names people can follow to the directories of results (see
`~pydra.engine.store.RUNS_DIR` and `~pydra.engine.store.NODES_DIR`)."""

import logging
import os
from pathlib import Path
from uuid import uuid4

logger = logging.getLogger("pydra")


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
        logger.warning(
            "Could not create cache reference %s -> %s: %s", link, target, exc
        )
