"""Recover the takes of a recorder that died, without touching any other.

The disk reserve such a recorder left behind is removed too.
"""

import logging
import stat
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from spool.faults import RESERVE_FILE
from spool.library import (
    LibraryError,
    is_managed_tape,
    library_folders,
    safe_path,
    tape_dir,
)
from spool.limits import RATE
from spool.lock import is_live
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
from spool.wav import recover_wav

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


def _recover_segment(path: Path) -> tuple[int, str | None]:
    """A segment's frames; or 0 and what is wrong with it, leaving it as it is.

    That is for a segment that will never be recoverable. An OSError may pass, so
    it is raised, for the take to be tried again.
    """
    try:
        # Not following links: one could lead to the audio of another take.
        if not stat.S_ISREG(path.lstat().st_mode):
            return 0, f"{path.name} is not a regular file"
    except FileNotFoundError:
        return 0, f"{path.name} is missing"
    try:
        return recover_wav(path), None
    except ValueError as error:
        reason = str(error).removeprefix(f"{path}: ")
        return 0, f"{path.name} could not be recovered: {reason}"


def _recovered(
    take_dir: Path, record: TakeRecord
) -> tuple[TakeRecord, tuple[str, ...]]:
    """Finish the take's segments; return the record to save and any bad segments.

    A bad segment keeps its entry, with no frames. Raises OSError if the take
    should be tried again.
    """
    segments = _all_segments(take_dir, record.segments)
    if any(s.gap_before_s is None for s in segments[len(record.segments) :]):
        record = add_flag(record, "gap")
    results = tuple(_recover_segment(take_dir / segment.file) for segment in segments)
    segments = tuple(
        replace(segment, frames=frames)
        for segment, (frames, _) in zip(segments, results, strict=True)
    )
    problems = tuple(problem for _, problem in results if problem is not None)
    seconds = sum(segment.frames for segment in segments) / RATE
    noted = replace(record, segments=segments)
    for message in (CUT_OFF, *problems):
        noted = add_notice(noted, Notice("interrupted", seconds, message))
    return finish(noted, "killed"), problems


def _remove_reserve(root: Path, take_dir: Path) -> None:
    """Remove the disk reserve of a take that no one is recording.

    Only a plain file of that name is Spool's, and only in a folder that sits
    directly in the takes folder: a link under a take's number could lead
    anywhere. Raises OSError if it stays.
    """
    folder = take_dir.resolve()
    if folder.parent != take_dir.parent.resolve():
        return
    reserve = folder / RESERVE_FILE  # not through a link that may yet change
    try:
        mode = reserve.lstat().st_mode
    except FileNotFoundError:
        return
    if stat.S_ISREG(mode) and not is_live(root, folder):
        reserve.unlink(missing_ok=True)


def _recover_take(
    root: Path, take_dir: Path, save: Save
) -> tuple[TakeRecord, tuple[str, ...]] | None:
    # The order matters. A recorder describes its take before creating it, so a
    # record loaded first belongs to a recorder the check can see.
    if _unfinished(take_dir) is None or is_live(root, take_dir):
        return None
    # Loaded again: the recorder may have saved and let go since the first load.
    record = _unfinished(take_dir)
    if record is None:
        return None
    recovered, problems = _recovered(take_dir, record)
    save(take_dir, recovered)
    return recovered, problems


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
        label = f"tape {name} take {number:02d}"
        try:
            # First: on a full disk, its room is what recovery can save into.
            _remove_reserve(root, take_dir)
        except OSError as error:
            report(f"{label}: {RESERVE_FILE} was not removed: {error}")
        try:
            outcome = _recover_take(root, take_dir, save)
        except (OSError, ValueError) as error:
            report(f"{label} was not recovered: {error}")
            continue
        if outcome is not None:
            record, problems = outcome
            for problem in problems:
                report(f"{label}: {problem}")
            recovered = (*recovered, (name, record))
    return recovered


def reconcile(
    root: Path, save: Save = save_take, report: Report = logger.warning
) -> tuple[tuple[str, TakeRecord], ...]:
    """Recover every unfinished take that no one is recording.

    Returns the tape number and new record of each take recovered by this call.
    A segment that is missing or is not Spool's does not hold its take back: it
    is described to ``report`` and the rest is recovered. A take that cannot be
    read or saved keeps its record as it was and is also described to
    ``report``; a later call tries again.
    """
    root = safe_path(root)
    return tuple(
        entry
        for folder in library_folders(root)
        for entry in _recover_tape(root, folder, save, report)
    )


def recover_and_warn(root: Path, warn: Report) -> None:
    """Reconcile, telling ``warn`` what is reported and which takes were recovered."""
    for tape, record in reconcile(root, report=warn):
        warn(
            f"tape {tape} take {record.number:02d} was interrupted; "
            "what could be recovered of it has been"
        )
