"""Writes that are atomic and survive a power cut, and careful opening."""

import json
import os
import stat
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO


def fsync_dir(path: Path, fsync: Callable[[int], object] | None = None) -> None:
    """Make the folder's entries (new and renamed files) durable."""
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        (fsync or os.fsync)(descriptor)
    finally:
        os.close(descriptor)


def open_own_file(path: str | Path, flags: int) -> int:
    """Open a file that only Spool writes, refusing what could be something else.

    A link, symbolic or hard, could lead to a master, and a FIFO could keep the
    caller waiting for ever. Raises OSError; the caller closes the descriptor.
    """
    # O_NONBLOCK: opening a FIFO must return, so that it can be refused.
    descriptor = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o666)
    try:
        found = os.fstat(descriptor)
        if not stat.S_ISREG(found.st_mode) or found.st_nlink > 1:
            raise OSError(
                f"{path} is not used: it is not a regular file, or it has "
                "another hard link"
            )
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def open_regular(path: Path) -> BinaryIO:
    """Open a regular file to read it, following links, without ever waiting.

    Raises OSError for anything else: a FIFO could keep the caller waiting for
    ever, even after it was told to stop. The caller closes the file.
    """
    # O_NONBLOCK: opening a FIFO must return, so that it can be refused.
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise OSError(f"{path} is not a regular file")
        return open(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


def encode_json(data: dict) -> bytes:
    """What ``write_json`` writes. Raises ValueError for text that is not UTF-8."""
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def write_json(
    path: Path, data: dict, on_replace: Callable[[], object] = lambda: None
) -> None:
    """Replace ``path`` as a whole: readers see the old content or the new.

    ``on_replace`` runs once the new content is in place, so a caller knows it
    is there even if syncing the folder then fails.
    """
    content = encode_json(data)
    descriptor, name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(name)
    try:
        with open(descriptor, "wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    on_replace()
    fsync_dir(path.parent)


def read_json(path: Path) -> dict:
    """Read a JSON object. Raises OSError, or ValueError naming the file."""
    with open_regular(path) as file:
        content = file.read()
    try:
        data = json.loads(content)
    except (ValueError, RecursionError) as error:  # RecursionError: nested too deep
        raise ValueError(f"{path}: not valid JSON: {error}") from error
    if not isinstance(data, dict):
        # A bad file, reported like any other bad content.
        raise ValueError(f"{path}: expected a JSON object")  # noqa: TRY004
    return data
