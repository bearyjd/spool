"""Copy existing raw captures into a tape as a new take.

The originals are only read. They are copied into a ``.partial-*`` folder, which
becomes the take once everything in it is on disk. The folder of an import that
did not finish is never deleted.
"""

import hashlib
import math
import os
import secrets
import shutil
import stat
import struct
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from spool.fsutil import fsync_dir
from spool.library import is_managed_tape, safe_path, tape_dir
from spool.limits import BYTES_PER_FRAME, CHANNELS, RATE, Limits
from spool.lock import RecordingLock
from spool.take import (
    PARTIAL_PREFIX,
    TAKES_FOLDER,
    Segment,
    TakeRecord,
    ensure_takes_folder,
    load_take,
    next_take_number,
    save_take,
    segment_name,
    take_dirs,
    take_folder_name,
)
from spool.wav import find_later_audio_chunk, find_stale_header

SAMPLE_BYTES = BYTES_PER_FRAME // CHANNELS
COPY_BYTES = 1024 * 1024
READ_FRAMES = RATE  # one second at a time: a capture can be very large

Fsync = Callable[[int], object]
Gaps = Sequence[float | None]


class ImportRefused(Exception):
    """Files that were not imported, and why."""


@dataclass(frozen=True)
class _Original:
    path: Path
    size: int
    sha256: str
    frames: int


def _tape_folder(tape: Path) -> Path:
    if not is_managed_tape(tape):
        raise ImportRefused(
            f"{tape} is not a Spool tape; create one with: spool new {tape.name}"
        )
    return tape_dir(tape.parent, tape.name)


def _joins(files: int, gaps: Gaps) -> tuple[float | None, ...]:
    """The gap before each file after the first; unknown if none are given."""
    if not gaps:
        return (None,) * (files - 1)
    if len(gaps) != files - 1:
        raise ImportRefused(
            f"{files} files need {files - 1} gaps, one per join, or none at all; "
            f"{len(gaps)} were given"
        )
    for gap in gaps:
        if gap is not None and not 0 <= gap < math.inf:
            raise ImportRefused(f"a gap is 0 or more seconds, or unknown, not {gap}")
    return tuple(gaps)


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _audio_frames(path: Path, audio: wave.Wave_read) -> int:
    """The frames of a file in the one accepted layout, all of them readable."""
    rate, channels = audio.getframerate(), audio.getnchannels()
    width = audio.getsampwidth()
    if (rate, channels, width) != (RATE, CHANNELS, SAMPLE_BYTES):
        raise ImportRefused(
            f"{path}: {rate} Hz, {channels} channel(s), {width * 8}-bit; only "
            f"{RATE} Hz, {CHANNELS} channels, {SAMPLE_BYTES * 8}-bit is imported"
        )
    declared = audio.getnframes()
    if declared == 0:
        raise ImportRefused(f"{path}: holds no audio")
    held = 0
    while block := audio.readframes(READ_FRAMES):
        held += len(block)
    if held < declared * BYTES_PER_FRAME:
        raise ImportRefused(
            f"{path}: truncated: its header declares {declared} frames but only "
            f"{held // BYTES_PER_FRAME} can be read"
        )
    return declared


def _told_apart(first: float, second: float) -> tuple[str, str]:
    """Two different lengths in seconds, with enough decimals to differ."""
    for decimals in range(1, 13):
        shown = f"{first:.{decimals}f}", f"{second:.{decimals}f}"
        if shown[0] != shown[1]:
            break
    return shown


def _checked_frames(path: Path) -> int:
    later = find_later_audio_chunk(path)
    if later is not None:
        raise ImportRefused(
            f"{path}: a '{later}' chunk follows the first stretch of audio, so the "
            "file holds a second stretch or another WAV appended to it, and only "
            "the first would be imported. The file was not changed."
        )
    # wave reads a file whose header gives no byte rate, so check that one too,
    # at the rate of the only layout accepted.
    stale = find_stale_header(path, RATE * BYTES_PER_FRAME)
    if stale is not None:
        declared, held = _told_apart(stale.claimed_seconds, stale.held_seconds)
        raise ImportRefused(
            f"{path}: its header declares {declared} s of audio but {held} s follow "
            "where the audio starts. The cause may be a capture that was never "
            "finished, or extra bytes after the audio, such as a damaged trailer "
            "or a long run of zeros. "
            "The file was not changed."
        )
    try:
        with path.open("rb") as file, wave.open(file, "rb") as audio:
            return _audio_frames(path, audio)
    except (wave.Error, EOFError, RuntimeError, struct.error) as error:
        reason = str(error) or "it ends too soon"
        raise ImportRefused(f"{path}: not a readable WAV file: {reason}") from error


def _examine(path: Path) -> _Original:
    """What is to be copied, or ImportRefused naming the file."""
    try:
        status = path.stat()
        # Checked before opening: opening a pipe would wait for its writer.
        if not stat.S_ISREG(status.st_mode):
            raise ImportRefused(f"{path}: not a regular file")
        # Hashed first, so a file that changes after this fails to verify.
        digest = _sha256(path)
        return _Original(path, status.st_size, digest, _checked_frames(path))
    except OSError as error:
        raise ImportRefused(f"{path}: cannot be read: {error}") from error


def _earlier_import(
    tape: Path, digests: tuple[str, ...]
) -> tuple[Path, TakeRecord] | None:
    """The folder and record of the take that records these files, in this order."""
    for _, take_dir in take_dirs(tape):
        try:
            record = load_take(take_dir)
        except (OSError, ValueError):
            continue  # it cannot be matched; status reports it
        if record.source == "imported" and record.source_sha256 == digests:
            return take_dir, record
    return None


def _segment_fault(path: Path, digest: str) -> str | None:
    """Why a segment file no longer holds what was imported, or None if it does."""
    try:
        # Not followed: a link may lead to an original, and a pipe would hang.
        if not stat.S_ISREG(path.lstat().st_mode):
            return "is not a regular file"
        return None if _sha256(path) == digest else "is changed since the import"
    except FileNotFoundError:
        return "is missing"
    except OSError as error:
        return f"cannot be read ({error})"


def _check_earlier(take_dir: Path, record: TakeRecord) -> None:
    """Refuse to vouch for a take that no longer holds the files it records."""
    digests = record.source_sha256
    if len(record.segments) != len(digests):
        count = len(record.segments)
        faults = [f"its record lists {count} segment(s) for {len(digests)} files"]
    else:
        paths = (take_dir / segment.file for segment in record.segments)
        found = (
            (path, _segment_fault(path, digest))
            for path, digest in zip(paths, digests, strict=True)
        )
        faults = [f"{path} {fault}" for path, fault in found if fault is not None]
    if faults:
        raise ImportRefused(
            f"{take_dir} records these files as imported, but {'; '.join(faults)}. "
            "Nothing was changed; keep the originals."
        )


def _check_space(takes: Path, originals: tuple[_Original, ...]) -> None:
    margin = Limits().disk_margin_bytes
    needed = sum(original.size for original in originals) + margin
    free = shutil.disk_usage(takes).free
    if free < needed:
        raise ImportRefused(
            f"not enough disk space in {takes}: {needed} bytes needed, {free} free"
        )


def _copy(original: _Original, target: Path, fsync: Fsync) -> None:
    """Copy byte for byte into a new file, sync it and verify it."""
    with original.path.open("rb") as source, target.open("xb") as copy:
        shutil.copyfileobj(source, copy, COPY_BYTES)
        copy.flush()
        fsync(copy.fileno())
    if _sha256(target) != original.sha256:
        raise ImportRefused(f"{original.path}: its copy does not match it")


def _imported(
    number: int,
    originals: tuple[_Original, ...],
    joins: tuple[float | None, ...],
) -> TakeRecord:
    gaps = (0.0, *joins)
    segments = tuple(
        Segment(segment_name(position), original.frames, gap)
        for position, (original, gap) in enumerate(
            zip(originals, gaps, strict=True), start=1
        )
    )
    return TakeRecord(
        number,
        "imported",
        "complete",
        segments=segments,
        flags=("gap",) if any(gap != 0 for gap in joins) else (),
        source_sha256=tuple(original.sha256 for original in originals),
    )


def _rename_new(partial: Path, take_dir: Path) -> None:
    # Looked for first: renaming onto an empty folder would silently replace it.
    if os.path.lexists(take_dir):
        raise ImportRefused(f"{take_dir} already exists and was left alone")
    os.rename(partial, take_dir)


def _add_take(
    tape: Path,
    takes: Path,
    originals: tuple[_Original, ...],
    joins: tuple[float | None, ...],
    fsync: Fsync,
) -> TakeRecord:
    partial = takes / f"{PARTIAL_PREFIX}{secrets.token_hex(4)}"
    partial.mkdir()
    try:
        record = _imported(next_take_number(tape), originals, joins)
        for original, segment in zip(originals, record.segments, strict=True):
            _copy(original, partial / segment.file, fsync)
        save_take(partial, record)
        fsync_dir(partial, fsync)
        _rename_new(partial, takes / take_folder_name(record.number))
    except (ImportRefused, OSError) as error:
        raise ImportRefused(
            f"{error}; no take was made, and the unfinished copy is left in "
            f"{partial}, which is safe to delete once no import is running"
        ) from error
    fsync_dir(takes, fsync)
    return record


def import_take(
    tape: Path, files: Sequence[Path], gaps: Gaps, fsync: Fsync = os.fsync
) -> tuple[TakeRecord, bool]:
    """Import ``files``, in order, as the segments of a new take of ``tape``.

    ``tape`` is the tape's folder as the library names it, and ``gaps`` has one
    entry per join (seconds, or None if unknown) or none at all. Returns the take
    and True, or the take that already holds these files and False.

    Raises ImportRefused (also if the take that records these files no longer
    holds them), or ``lock.Busy`` while the library is being recorded or
    imported into. An OSError from the last sync leaves the take in place;
    importing again makes it durable.
    """
    folder = _tape_folder(tape)
    if not files:
        raise ImportRefused("no files to import")
    joins = _joins(len(files), gaps)
    # Held throughout: no one else may number a take, and copying loads the disk.
    with RecordingLock.acquire(tape.parent):
        originals = tuple(_examine(Path(file)) for file in files)
        digests = tuple(original.sha256 for original in originals)
        earlier = _earlier_import(folder, digests)
        if earlier is not None:
            _check_earlier(*earlier)
            # The run that made it may have failed to sync its name.
            fsync_dir(safe_path(folder / TAKES_FOLDER), fsync)
            return earlier[1], False
        takes = ensure_takes_folder(folder)
        _check_space(takes, originals)
        return _add_take(folder, takes, originals, joins, fsync), True
