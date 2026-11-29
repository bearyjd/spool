"""Programme, thumps and flip-like quiet gaps on a level envelope."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby

from spool.envelope import BLOCK_SECONDS, Block

QUIET_RMS_DB = -45.0  # a block is quiet when both channels are below this
MAX_TRANSIENT_SECONDS = 1.0  # louder runs up to this long are never programme
MIN_GAP_SECONDS = 4.0
MAX_GAP_SECONDS = 30.0  # anything longer is blank tape
MIN_STEADY_QUIET_SECONDS = 1.5  # a gap needs one unbroken stretch this long
MAX_INTERRUPTED_FRACTION = 0.35
THUMP_LIMIT_SECONDS = 3.0  # a shorter noise with quiet around it is a thump
THUMP_FLANK_SECONDS = 2.0  # unbroken quiet needed on each side of a thump
MAX_THUMPS_PER_GAP = 2
PROGRAMME_WINDOW_SECONDS = 30.0
MIN_PROGRAMME_SECONDS = 10.0  # sustained audio needed within that window


def count_blocks(seconds: float) -> int:
    return round(seconds / BLOCK_SECONDS)


@dataclass(frozen=True)
class Span:
    start: int  # block indices, end exclusive
    end: int

    def __len__(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class Timeline:
    blocks: tuple[Block, ...]
    loud: tuple[bool, ...]
    sustained: tuple[bool, ...]  # loud for too long to be a transient: programme

    def programme(self, start: int, end: int) -> tuple[Block, ...]:
        start = max(start, 0)
        pairs = zip(self.blocks[start:end], self.sustained[start:end])
        return tuple(block for block, is_programme in pairs if is_programme)

    def has_programme(self, start: int, end: int) -> bool:
        return len(self.programme(start, end)) >= count_blocks(MIN_PROGRAMME_SECONDS)


def _runs(flags: Sequence[bool]) -> list[tuple[bool, Span]]:
    result, start = [], 0
    for flag, group in groupby(flags):
        end = start + sum(1 for _ in group)
        result.append((flag, Span(start, end)))
        start = end
    return result


def build_timeline(blocks: tuple[Block, ...]) -> Timeline:
    loud = tuple(max(b.rms_left, b.rms_right) >= QUIET_RMS_DB for b in blocks)
    sustained: list[bool] = []
    for is_loud, span in _runs(loud):
        long_enough = len(span) > count_blocks(MAX_TRANSIENT_SECONDS)
        sustained.extend([is_loud and long_enough] * len(span))
    return Timeline(blocks, loud, tuple(sustained))


def _quiet_throughout(timeline: Timeline, start: int, end: int) -> bool:
    inside = start >= 0 and end <= len(timeline.loud)
    return inside and not any(timeline.loud[start:end])


def _is_short_then_quiet(timeline: Timeline, run: Span) -> bool:
    flank = count_blocks(THUMP_FLANK_SECONDS)
    return len(run) < count_blocks(THUMP_LIMIT_SECONDS) and _quiet_throughout(
        timeline, run.end, run.end + flank
    )


def _thumps(timeline: Timeline) -> tuple[Span, ...]:
    """Short sustained noises with steady quiet on both sides."""
    flank = count_blocks(THUMP_FLANK_SECONDS)
    return tuple(
        run
        for is_sustained, run in _runs(timeline.sustained)
        if is_sustained
        and _is_short_then_quiet(timeline, run)
        and _quiet_throughout(timeline, run.start - flank, run.start)
    )


def _is_flip_like(timeline: Timeline, gap: Span, thumps: int) -> bool:
    if not count_blocks(MIN_GAP_SECONDS) <= len(gap) <= count_blocks(MAX_GAP_SECONDS):
        return False
    inside = timeline.loud[gap.start : gap.end]
    steadiest = max(len(span) for is_loud, span in _runs(inside) if not is_loud)
    return (
        thumps <= MAX_THUMPS_PER_GAP
        and steadiest >= count_blocks(MIN_STEADY_QUIET_SECONDS)
        and sum(inside) / len(gap) <= MAX_INTERRUPTED_FRACTION
    )


def find_gaps(timeline: Timeline) -> tuple[Span, ...]:
    """Flip-like quiet stretches with programme before them.

    Thumps do not end a stretch. A stretch touching either end of the file has
    an unknown length, and nothing shows that the player switched there, so it
    is never proposed. At the start, the demand for earlier programme already
    rules it out.
    """
    thumps = _thumps(timeline)
    bridged = {index for run in thumps for index in range(run.start, run.end)}
    breaks = tuple(
        flag and index not in bridged for index, flag in enumerate(timeline.sustained)
    )
    window = count_blocks(PROGRAMME_WINDOW_SECONDS)
    return tuple(
        gap
        # Between two breaks, a stretch starts and ends quiet.
        for is_break, gap in _runs(breaks)
        if not is_break
        and gap.end < len(timeline.blocks)
        and _is_flip_like(
            timeline, gap, sum(gap.start <= run.start < gap.end for run in thumps)
        )
        and timeline.has_programme(gap.start - window, gap.start)
    )


def programme_start(timeline: Timeline) -> int | None:
    """First block of sustained programme: where side timing is counted from.

    A short noise followed by quiet is passed over, even if real programme
    starts soon enough afterwards to share its window.
    """
    window = count_blocks(PROGRAMME_WINDOW_SECONDS)
    return next(
        (
            run.start
            for is_sustained, run in _runs(timeline.sustained)
            if is_sustained
            and not _is_short_then_quiet(timeline, run)
            and timeline.has_programme(run.start, run.start + window)
        ),
        None,
    )
