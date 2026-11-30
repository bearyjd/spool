"""The text of ``spool status``. Only reads."""

from dataclasses import dataclass
from pathlib import Path

from spool.library import (
    LibraryError,
    is_managed_tape,
    library_folders,
    safe_path,
    tape_dir,
)
from spool.limits import RATE
from spool.lock import is_live
from spool.take import TakeRecord, load_take, partial_dirs, take_dirs

# A tape's step is that of the first of these states any of its takes is in.
STEPS = (
    ("recording", "recording"),
    ("complete", "captured"),
    ("interrupted", "interrupted"),
    ("unusable", "needs attention"),
)
NO_TAKE = "no take"
DETAIL = "    "


@dataclass(frozen=True)
class _Take:
    state: str  # the first of a pair in STEPS
    lines: tuple[str, ...]


def _clock(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}"


def _shown(text: str) -> str:
    # Control characters and bytes that are not text must not reach the terminal.
    return text if text.isprintable() else repr(text)


def _load(take_dir: Path) -> TakeRecord | None:
    try:
        return load_take(take_dir)
    except FileNotFoundError:
        return None


def _look(root: Path, take_dir: Path) -> tuple[TakeRecord | None, bool]:
    """The take's record if it has one, and whether it is being recorded."""
    record = _load(take_dir)
    if record is not None and record.status != "recording":
        return record, False
    if is_live(root, take_dir):
        return record, True
    # Loaded again: the recorder may have saved and let go since the first load.
    return _load(take_dir), False


def _described(label: str, take_dir: Path, record: TakeRecord) -> _Take:
    """A take that is not being recorded."""
    if record.status == "recording":
        state, text = "interrupted", "interrupted (not yet recovered)"
    else:
        reason = f" ({record.stop_reason})" if record.stop_reason else ""
        # Whole numbers throughout, however large a damaged record claims.
        length = _clock(sum(segment.frames for segment in record.segments) // RATE)
        state, text = record.status, f"{record.status}{reason}  {length}"
    words = ", ".join(flag.replace("_", " ") for flag in record.flags)
    flags = (f"{DETAIL}flags: {words}",) if record.flags else ()
    warnings = tuple(
        f"{DETAIL}{_clock(notice.at_s)}  {notice.kind}: {_shown(notice.message)}"
        for notice in record.notices
    )
    missing = tuple(
        f"{DETAIL}segment {segment.file} is missing"
        for segment in record.segments
        if not (take_dir / segment.file).is_file()
    )
    return _Take(state, (f"{label}{text}", *flags, *warnings, *missing))


def _take(root: Path, number: int, take_dir: Path) -> _Take:
    label = f"  take {number:02d}  "
    try:
        record, live = _look(root, take_dir)
        if live:
            return _Take("recording", (f"{label}recording",))
        if record is None:
            text = f"no record in {take_dir}; left as it is"
            return _Take("unusable", (f"{label}{text}",))
        return _described(label, take_dir, record)
    except (OSError, ValueError) as error:
        return _Take("unusable", (f"{label}cannot read the record: {error}",))


def _unfinished_import(folder: Path) -> str:
    # Never deleted: it may belong to an import that is still copying.
    where = _shown(str(folder))
    return (
        f"  unfinished import in {where} (still running, or cut off); left as it is; "
        "safe to delete once no import is running"
    )


def _step(takes: tuple[_Take, ...]) -> str:
    states = {take.state for take in takes}
    return next((step for state, step in STEPS if state in states), NO_TAKE)


def _folder(root: Path, folder: Path) -> tuple[str, ...]:
    name = folder.name
    shown = _shown(name)
    try:
        if not is_managed_tape(folder):
            return (f"{shown}  not managed by Spool",)
        tape = tape_dir(root, name)
        takes = tuple(
            _take(root, number, take_dir) for number, take_dir in take_dirs(tape)
        )
        partials = tuple(_unfinished_import(path) for path in partial_dirs(tape))
    except (LibraryError, OSError) as error:
        return (f"{shown}  cannot be read: {error}",)
    lines = (line for take in takes for line in take.lines)
    return (f"{shown}  {_step(takes)}", *lines, *partials)


def render_status(root: Path) -> str:
    """Every tape: its step, and each take with its flags and warnings."""
    root = safe_path(root)
    folders = library_folders(root)
    if not folders:
        return f"No tapes in {root}"
    return "\n".join(line for folder in folders for line in _folder(root, folder))
