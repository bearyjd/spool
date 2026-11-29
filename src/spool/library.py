"""Safe paths and tape folders: nothing personal may land in a source checkout."""

import os
import re
import tomllib
from pathlib import Path

PROJECT_NAME = "spool"
TAPE_NUMBER = re.compile(r"[0-9]{3}")
STATE_FILE = "state"


class LibraryError(Exception):
    """A library or tape folder that Spool will not use."""


def _project_name(pyproject: Path) -> object:
    try:
        with pyproject.open("rb") as file:
            data = tomllib.load(file)
    except (FileNotFoundError, ValueError):
        return None  # no project file, or not one that names Spool
    project = data.get("project")
    return project.get("name") if isinstance(project, dict) else None


def _is_checkout(folder: Path) -> bool:
    # ".git" is a folder in a clone and a file in a worktree.
    if not os.path.lexists(folder / ".git"):
        return False
    return _project_name(folder / "pyproject.toml") == PROJECT_NAME


def safe_path(path: Path) -> Path:
    """Resolve symlinks and refuse anything inside a Spool source checkout."""
    try:
        resolved = path.resolve()
        checkout = next(
            (f for f in (resolved, *resolved.parents) if _is_checkout(f)), None
        )
    except (OSError, RuntimeError) as error:  # RuntimeError: symlink loop
        raise LibraryError(f"cannot check {path}: {error}") from error
    if checkout is not None:
        raise LibraryError(
            f"refusing {path}: it is inside the Spool source checkout {checkout}"
        )
    return resolved


def tape_dir(root: Path, number: str) -> Path:
    """The checked folder of one tape. It need not exist yet."""
    if not TAPE_NUMBER.fullmatch(number):
        raise LibraryError(
            f"a tape number is three digits, such as 002, not {number!r}"
        )
    return safe_path(safe_path(root) / number)


def is_spool_tape(path: Path) -> bool:
    return (path / STATE_FILE).is_file()


def is_managed_tape(folder: Path) -> bool:
    """A Spool tape under a name that is a tape number."""
    return TAPE_NUMBER.fullmatch(folder.name) is not None and is_spool_tape(folder)


def library_folders(root: Path) -> tuple[Path, ...]:
    """The library's folders, tapes or not, by name; hidden ones are left out."""
    try:
        entries = tuple(root.iterdir())
    except FileNotFoundError:
        return ()
    return tuple(
        sorted(
            entry
            for entry in entries
            if not entry.name.startswith(".") and entry.is_dir()
        )
    )
