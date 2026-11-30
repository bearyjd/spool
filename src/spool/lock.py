"""One recording at a time, and which take it is.

The lock is an ``flock``, so the system drops it when its holder dies. What the
file says counts only while the lock is held.
"""

import fcntl
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from spool.fsutil import open_own_file
from spool.library import library_folders, safe_path
from spool.limits import LOCK_POLL_S, LOCK_RETRY_S
from spool.take import TAKES_FOLDER, take_folder_name

LOCK_FILE = ".record.lock"
DESCRIPTION_BYTES = 1024  # far more than any description takes


class Busy(Exception):
    """Another process, recording or importing, holds the lock."""


@dataclass(frozen=True)
class _Description:
    """What the holder of the lock says it is recording."""

    tape: str
    take: int
    folder: tuple[int, int]  # the tape folder's st_dev and st_ino


def _identity(folder: Path) -> tuple[int, int]:
    """Which folder this is, whatever it is called. Links are followed."""
    found = folder.stat()
    return found.st_dev, found.st_ino


def _open(root: Path, flags: int) -> int:
    # The file is emptied, so it must never be another file under this name.
    return open_own_file(safe_path(root) / LOCK_FILE, flags)


def _try_lock(descriptor: int, kind: int) -> bool:
    try:
        fcntl.flock(descriptor, kind | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _lock_with_retries(descriptor: int, root: Path) -> None:
    # active_take holds the lock for a moment, so one refusal proves nothing.
    for _ in range(round(LOCK_RETRY_S / LOCK_POLL_S)):
        if _try_lock(descriptor, fcntl.LOCK_EX):
            return
        time.sleep(LOCK_POLL_S)
    if not _try_lock(descriptor, fcntl.LOCK_EX):
        raise Busy(f"a recording or an import is using the library {root}")


class RecordingLock:
    """The held lock of a library. Release it, or use it in a ``with`` block."""

    def __init__(self, descriptor: int, root: Path) -> None:
        self._descriptor: int | None = descriptor
        self._root = root

    @classmethod
    def acquire(cls, root: Path) -> Self:
        """Take the lock of an existing library, or raise ``Busy``."""
        descriptor = _open(root, os.O_RDWR | os.O_CREAT)
        try:
            _lock_with_retries(descriptor, root)
            os.ftruncate(descriptor, 0)  # an earlier holder's description
        except BaseException:
            os.close(descriptor)
            raise
        return cls(descriptor, root)

    def describe(self, tape: str, take: int) -> None:
        """Say which take is being recorded. Do this before creating it.

        The tape folder must exist: it is later known by its identity, so that
        renaming it, or a link to it, does not make the take look dead.
        """
        if self._descriptor is None:
            raise ValueError("the recording lock has been released")
        device, inode = _identity(self._root / tape)
        described = {"tape": tape, "take": take, "dev": device, "ino": inode}
        content = json.dumps(described).encode("utf-8")
        if os.pwrite(self._descriptor, content, 0) != len(content):
            raise OSError(f"{LOCK_FILE} was only partly written")
        os.ftruncate(self._descriptor, len(content))

    def release(self) -> None:
        if self._descriptor is not None:
            descriptor, self._descriptor = self._descriptor, None
            os.close(descriptor)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception: object) -> None:
        self.release()


def _parse(content: bytes) -> _Description | None:
    try:
        data = json.loads(content)
        tape, take = data["tape"], data["take"]
        device, inode = data["dev"], data["ino"]
    except (ValueError, KeyError, TypeError):
        return None
    # An exact type check: true is not a number of anything.
    if isinstance(tape, str) and all(type(n) is int for n in (take, device, inode)):
        return _Description(tape, take, (device, inode))
    return None


def _live_description(root: Path) -> _Description | None:
    """What is being recorded now, or None.

    Looking takes a shared lock for a moment, so that two who look at once do not
    take each other for a recorder. Creates nothing.
    """
    try:
        descriptor = _open(root, os.O_RDONLY)
    except FileNotFoundError:
        return None
    try:
        if _try_lock(descriptor, fcntl.LOCK_SH):
            return None  # nobody is recording; closing lets go
        return _parse(os.read(descriptor, DESCRIPTION_BYTES))
    finally:
        os.close(descriptor)


def active_take(root: Path) -> tuple[str, int] | None:
    """The tape number and take being recorded now, or None.

    The number is the one the recorder was given; the folder may since have been
    renamed.
    """
    live = _live_description(root)
    return None if live is None else (live.tape, live.take)


def _is_take(take_dir: Path, tape: Path, live: _Description) -> bool:
    """Whether ``take_dir`` is the described take, taking ``tape`` for its tape."""
    try:
        if _identity(tape) != live.folder:
            return False
        return take_dir.samefile(tape / TAKES_FOLDER / take_folder_name(live.take))
    except FileNotFoundError:
        return False  # the recorder has described its take but not yet made it


def is_live(root: Path, take_dir: Path) -> bool:
    """Whether ``take_dir`` is the folder of the take being recorded now.

    Judged by which folder it is, not what it is called: through links one folder
    can be reached under several tape and take names, and the tape folder can be
    renamed while it is recorded. So the described tape folder is looked for by
    identity, above ``take_dir`` and in the library.
    """
    live = _live_description(root)
    if live is None:
        return False
    tapes = (take_dir.parent.parent, *library_folders(root))
    return any(_is_take(take_dir, tape, live) for tape in tapes)
