"""Take records: what one recording attempt holds and how it ended."""

import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from spool.fsutil import encode_json, fsync_dir, read_json, write_json
from spool.library import safe_path
from spool.notice import Notice

RECORD_FILE = "take.json"
RECORD_VERSION = 1
TAKES_FOLDER = "takes"
# Starts the name of the folder an import copies into before it is a take.
PARTIAL_PREFIX = ".partial-"
TAKE_NAME = re.compile(r"[0-9]+")
SEGMENT_NAME = re.compile(r"seg-([0-9]{3,})\.wav")

SOURCES = ("recorded", "imported")
STATUSES = ("recording", "complete", "interrupted")
COMPLETE_REASONS = ("owner", "cap")
INTERRUPTED_REASONS = (
    "startup_timeout", "disconnect", "stall", "moved", "disk_full", "terminated",
    "error", "killed",
)  # fmt: skip
STOP_REASONS = COMPLETE_REASONS + INTERRUPTED_REASONS
# The audio may end before the tape did.
TRUNCATING_REASONS = ("cap", "disconnect", "stall", "moved", "disk_full", "killed")
FLAGS = (
    "possibly_truncated", "gap", "clipping", "channel_lost", "overrun",
    "gain_changed", "calibration_override", "possible_dropout", "no_programme",
)  # fmt: skip
NOTICE_FLAGS = {
    "clipping": "clipping",
    "channel_lost": "channel_lost",
    "overrun": "overrun",
    "gain_changed": "gain_changed",
    "resumed": "gap",
    "dropout": "possible_dropout",
}


@dataclass(frozen=True)
class Segment:
    file: str
    frames: int
    gap_before_s: float | None  # 0.0 for the first segment, None if unknown


@dataclass(frozen=True)
class TakeRecord:
    number: int
    source: str  # one of SOURCES
    status: str  # one of STATUSES
    stop_reason: str | None = None
    segments: tuple[Segment, ...] = ()
    gain_db: float | None = None
    calibration: dict | None = None
    notices: tuple[Notice, ...] = ()
    flags: tuple[str, ...] = ()
    source_sha256: tuple[str, ...] = ()


def add_flag(record: TakeRecord, flag: str) -> TakeRecord:
    if flag in record.flags:
        return record
    return replace(record, flags=(*record.flags, flag))


def _flag_full_disk(record: TakeRecord) -> TakeRecord:
    """Flag an interrupted take that met a full disk, whatever stopped it."""
    full = any(notice.kind == "disk_full" for notice in record.notices)
    if full and record.status == "interrupted":
        return add_flag(record, "possibly_truncated")
    return record


def add_notice(record: TakeRecord, notice: Notice) -> TakeRecord:
    """The record with the notice, and the flag that kind of notice calls for."""
    noted = replace(record, notices=(*record.notices, notice))
    flag = NOTICE_FLAGS.get(notice.kind)
    return _flag_full_disk(noted if flag is None else add_flag(noted, flag))


def finish(record: TakeRecord, reason: str) -> TakeRecord:
    """The record of a take that ended for ``reason``."""
    if reason not in STOP_REASONS:
        raise ValueError(f"unknown stop reason {reason!r}")
    status = "complete" if reason in COMPLETE_REASONS else "interrupted"
    done = replace(record, status=status, stop_reason=reason)
    if reason in TRUNCATING_REASONS:
        return add_flag(done, "possibly_truncated")
    return _flag_full_disk(done)


def segment_name(position: int) -> str:
    """The file name of a take's segment, counting from 1."""
    return f"seg-{position:03d}.wav"


def segment_files(take_dir: Path) -> tuple[str, ...]:
    """The names in a take folder that are segment names, in segment order."""
    matches = (SEGMENT_NAME.fullmatch(entry.name) for entry in take_dir.iterdir())
    found = sorted((int(match[1]), match[0]) for match in matches if match)
    return tuple(name for _, name in found)


def take_folder_name(number: int) -> str:
    return f"{number:02d}"


def _take_entries(tape: Path) -> tuple[Path, ...]:
    """Everything in a tape's takes folder; nothing if there is none."""
    try:
        return tuple((tape / TAKES_FOLDER).iterdir())
    except FileNotFoundError:
        return ()


def take_dirs(tape: Path) -> tuple[tuple[int, Path], ...]:
    """A tape's take folders and their numbers, in number order."""
    return tuple(
        sorted(
            (int(entry.name), entry)
            for entry in _take_entries(tape)
            if TAKE_NAME.fullmatch(entry.name) and entry.is_dir()
        )
    )


def partial_dirs(tape: Path) -> tuple[Path, ...]:
    """A tape's folders of imports that have not finished, by name."""
    return tuple(
        sorted(
            entry
            for entry in _take_entries(tape)
            if entry.name.startswith(PARTIAL_PREFIX) and entry.is_dir()
        )
    )


def next_take_number(tape: Path) -> int:
    """The number after every one that is in use.

    Anything named with a number uses it, a take folder or not (a file, a link to
    nowhere): no new take could be made under that name.
    """
    names = (entry.name for entry in _take_entries(tape))
    used = (int(name) for name in names if TAKE_NAME.fullmatch(name))
    return max(used, default=0) + 1


def ensure_takes_folder(tape: Path) -> Path:
    """The checked folder of a tape's takes, made durably if it is missing."""
    takes = tape / TAKES_FOLDER
    try:
        takes.mkdir()
    except FileExistsError:
        pass
    else:
        fsync_dir(tape)
    return safe_path(takes)


def create_take_dir(tape: Path, number: int) -> Path:
    """Make the folder of a new take, durably.

    Raises FileExistsError rather than reuse one.
    """
    folder = ensure_takes_folder(tape) / take_folder_name(number)
    folder.mkdir()
    fsync_dir(folder.parent)
    return folder


def _data(record: TakeRecord) -> dict:
    """The record as it is stored."""
    return {"version": RECORD_VERSION, **asdict(record)}


def save_take(take_dir: Path, record: TakeRecord) -> None:
    """Replace the take's record, atomically and durably."""
    write_json(take_dir / RECORD_FILE, _data(record))


def _is_count(value: object) -> bool:
    # An exact type check: true is not a number of anything.
    return type(value) is int and value >= 0


def _is_duration(value: object) -> bool:
    return type(value) in (int, float) and 0 <= value < float("inf")


def _require(valid: bool, name: str, value: object) -> None:
    if not valid:
        raise ValueError(f"bad {name}: {value!r}")


def _check_segment(segment: Segment) -> None:
    name, frames, gap = segment.file, segment.frames, segment.gap_before_s
    # A plain segment name: recovery must never be led out of the take folder.
    _require(
        isinstance(name, str) and SEGMENT_NAME.fullmatch(name) is not None,
        "segment file",
        name,
    )
    _require(_is_count(frames), "frames", frames)
    _require(gap is None or _is_duration(gap), "gap_before_s", gap)


def _check_notice(notice: Notice) -> None:
    _require(_is_duration(notice.at_s), "at_s", notice.at_s)
    _require(isinstance(notice.message, str), "message", notice.message)


def _check_record(record: TakeRecord) -> None:
    number, reason = record.number, record.stop_reason
    gain, calibration = record.gain_db, record.calibration
    _require(_is_count(number) and number >= 1, "number", number)
    _require(record.source in SOURCES, "source", record.source)
    _require(record.status in STATUSES, "status", record.status)
    _require(reason is None or reason in STOP_REASONS, "stop_reason", reason)
    _require(gain is None or type(gain) in (int, float), "gain_db", gain)
    _require(
        calibration is None or isinstance(calibration, dict),
        "calibration",
        calibration,
    )
    for flag in record.flags:
        _require(flag in FLAGS, "flag", flag)
    for digest in record.source_sha256:
        _require(isinstance(digest, str), "source_sha256", digest)
    for segment in record.segments:
        _check_segment(segment)
    for notice in record.notices:
        _check_notice(notice)


def _items(data: dict, key: str) -> tuple:
    _require(isinstance(data[key], list), key, data[key])
    return tuple(data[key])


def _decode(data: dict) -> TakeRecord:
    _require(data["version"] == RECORD_VERSION, "version", data["version"])
    values = {key: value for key, value in data.items() if key != "version"}
    lists = {
        "segments": tuple(Segment(**item) for item in _items(data, "segments")),
        "notices": tuple(Notice(**item) for item in _items(data, "notices")),
        "flags": _items(data, "flags"),
        "source_sha256": _items(data, "source_sha256"),
    }
    record = TakeRecord(**values | lists)
    _check_record(record)
    return record


def load_take(take_dir: Path) -> TakeRecord:
    """Read and validate a take's record.

    Raises OSError if it cannot be read (FileNotFoundError if there is none) and
    ValueError, naming the file, if it is not a take record.
    """
    path = take_dir / RECORD_FILE
    data = read_json(path)
    try:
        record = _decode(data)
        encode_json(_data(record))  # one that cannot be saved again is damaged too
    except UnicodeError as error:  # its full text would repeat the whole record
        message = f"{path}: not a take record: text that is not valid UTF-8"
        raise ValueError(message) from error
    except (KeyError, TypeError, ValueError, RecursionError) as error:
        raise ValueError(f"{path}: not a take record: {error!r}") from error
    return record
