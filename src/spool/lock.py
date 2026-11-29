"""One recording at a time, and which take it is.

The lock is an ``flock``, so the system drops it when its holder dies. What the
file says counts only while the lock is held.
"""

import fcntl
import json
import os
import time
from pathlib import Path
from typing import Self

from spool.library import safe_path
from spool.limits import LOCK_POLL_S, LOCK_RETRY_S
from spool.take import TAKES_FOLDER, take_folder_name

LOCK_FILE = ".record.lock"
DESCRIPTION_BYTES = 1024  # far more than any description takes


class Busy(Exception):
    """Another process holds the recording lock."""


def _open(root: Path, flags: int) -> int:
    # O_NOFOLLOW: the file is emptied, so it must never be a link to another.
    return os.open(safe_path(root) / LOCK_FILE, flags | os.O_NOFOLLOW, 0o666)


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
        raise Busy(f"another recording is using the library {root}")


class RecordingLock:
    """The held lock of a library. Release it, or use it in a ``with`` block."""

    def __init__(self, descriptor: int) -> None:
        self._descriptor: int | None = descriptor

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
        return cls(descriptor)

    def describe(self, tape: str, take: int) -> None:
        """Say which take is being recorded. Do this before creating it."""
        if self._descriptor is None:
            raise ValueError("the recording lock has been released")
        content = json.dumps({"tape": tape, "take": take}).encode("utf-8")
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


def _parse(content: bytes) -> tuple[str, int] | None:
    try:
        data = json.loads(content)
        tape, take = data["tape"], data["take"]
    except (ValueError, KeyError, TypeError):
        return None
    if isinstance(tape, str) and type(take) is int:
        return tape, take
    return None


def active_take(root: Path) -> tuple[str, int] | None:
    """The tape number and take being recorded now, or None.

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


def is_live(root: Path, take_dir: Path) -> bool:
    """Whether ``take_dir`` is the folder of the take being recorded now.

    Judged by which folder it is, not what it is called: through links one folder
    can be reached under several tape and take names.
    """
    live = active_take(root)
    if live is None:
        return False
    tape, number = live
    described = root / tape / TAKES_FOLDER / take_folder_name(number)
    try:
        return take_dir.samefile(described)
    except FileNotFoundError:
        return False  # the recorder has described its take but not yet made it
