"""Recover the takes of a recorder that died, without touching any other."""

import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from spool.library import (
    LibraryError,
    is_managed_tape,
    library_folders,
    safe_path,
    tape_dir,
)
from spool.limits import RATE
from spool.lock import active_take
from spool.notice import Notice
from spool.take import (
    Segment,
    TakeRecord,
    add_flag,
    add_notice,
    finish,
    load_take,
    save_take,
    segment_files,
    take_dirs,
)
from spool.wav import check_segment, recover_wav

CUT_OFF = "the recording was cut off before it finished"

logger = logging.getLogger(__name__)

Save = Callable[[Path, TakeRecord], object]
Report = Callable[[str], object]


def _unfinished(take_dir: Path) -> TakeRecord | None:
    """The record of a take still marked as recording, if it has one."""
    try:
        record = load_take(take_dir)
    except FileNotFoundError:
        return None  # status reports a take folder without a record
    return record if record.status == "recording" else None


def _all_segments(take_dir: Path, listed: tuple[Segment, ...]) -> tuple[Segment, ...]:
    """The listed segments, then those on disk that the record does not have."""
    names = {segment.file for segment in listed}
    found = (name for name in segment_files(take_dir) if name not in names)
    unlisted = tuple(
        # How long the take paused before an unlisted segment is not known.
        Segment(name, 0, None if listed or index else 0.0)
        for index, name in enumerate(found)
    )
    return (*listed, *unlisted)


def _recovered(take_dir: Path, record: TakeRecord) -> TakeRecord:
    """Finish the take's segments and return the record to save.

    Raises OSError or ValueError if a segment cannot be recovered.
    """
    segments = _all_segments(take_dir, record.segments)
    paths = tuple(take_dir / segment.file for segment in segments)
    # All are checked before any is touched. A link could lead to another take.
    absent = [p.name for p in paths if p.is_symlink() or not p.is_file()]
    if absent:
        raise ValueError(f"missing or not a regular file: {', '.join(absent)}")
    for path in paths:
        check_segment(path)  # only reads; refuses what recover_wav would
    segments = tuple(
        replace(segment, frames=recover_wav(path))
        for segment, path in zip(segments, paths, strict=True)
    )
    if any(s.gap_before_s is None for s in segments[len(record.segments) :]):
        record = add_flag(record, "gap")
    seconds = sum(segment.frames for segment in segments) / RATE
    noted = add_notice(
        replace(record, segments=segments), Notice("interrupted", seconds, CUT_OFF)
    )
    return finish(noted, "killed")


def _recover_take(
    root: Path, take: tuple[str, int], take_dir: Path, save: Save
) -> TakeRecord | None:
    # The order matters. A recorder describes its take before creating it, so a
    # record loaded first belongs to a recorder the check can see.
    if _unfinished(take_dir) is None or active_take(root) == take:
        return None
    # Loaded again: the recorder may have saved and let go since the first load.
    record = _unfinished(take_dir)
    if record is None:
        return None
    recovered = _recovered(take_dir, record)
    save(take_dir, recovered)
    return recovered


def _recover_tape(
    root: Path, folder: Path, save: Save, report: Report
) -> tuple[tuple[str, TakeRecord], ...]:
    name = folder.name
    try:
        if not is_managed_tape(folder):
            return ()
        takes = take_dirs(tape_dir(root, name))
    except (LibraryError, OSError) as error:
        report(f"tape {name} was not checked for unfinished takes: {error}")
        return ()
    recovered: tuple[tuple[str, TakeRecord], ...] = ()
    for number, take_dir in takes:
        try:
            record = _recover_take(root, (name, number), take_dir, save)
        except (OSError, ValueError) as error:
            report(f"tape {name} take {number:02d} was not recovered: {error}")
            continue
        if record is not None:
            recovered = (*recovered, (name, record))
    return recovered


def reconcile(
    root: Path, save: Save = save_take, report: Report = logger.warning
) -> tuple[tuple[str, TakeRecord], ...]:
    """Recover every unfinished take that no one is recording.

    Returns the tape number and new record of each take recovered by this call.
    A take that cannot be recovered keeps its record as it was and is described
    to ``report``; a later call tries again.
    """
    root = safe_path(root)
    return tuple(
        entry
        for folder in library_folders(root)
        for entry in _recover_tape(root, folder, save, report)
    )
