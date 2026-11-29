"""Writes that are atomic and survive a power cut."""

import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path


def fsync_dir(path: Path, fsync: Callable[[int], object] | None = None) -> None:
    """Make the folder's entries (new and renamed files) durable."""
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        (fsync or os.fsync)(descriptor)
    finally:
        os.close(descriptor)


def write_json(
    path: Path, data: dict, on_replace: Callable[[], object] = lambda: None
) -> None:
    """Replace ``path`` as a whole: readers see the old content or the new.

    ``on_replace`` runs once the new content is in place, so a caller knows it
    is there even if syncing the folder then fails.
    """
    content = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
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
    try:
        data = json.loads(path.read_bytes())
    except ValueError as error:
        raise ValueError(f"{path}: not valid JSON: {error}") from error
    if not isinstance(data, dict):
        # A bad file, reported like any other bad content.
        raise ValueError(f"{path}: expected a JSON object")  # noqa: TRY004
    return data
