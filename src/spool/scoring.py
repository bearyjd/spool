"""Evidence about one quiet gap, turned into a confidence score and reasons."""

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

from spool.envelope import BLOCK_SECONDS, Block

BALANCE_CONTEXT_SECONDS = 60.0
MIN_BALANCE_SECONDS = 5.0
BALANCE_CHANGE_DB = 4.0
TRANSIENT_PEAK_RISE_DB = 12.0  # above the median peak of the gap
TRANSIENT_MIN_PEAK_DB = -40.0
MAX_PLAUSIBLE_TRANSIENTS = 8
HEAVY_INTERRUPTION_FRACTION = 0.25
TYPICAL_GAP_SECONDS = (5.0, 15.0)
SIDE_STRETCH = (0.98, 1.09)  # measured sides ran up to about 8 percent long
TIMING_FALLOFF = 0.05  # of one nominal side, outside the stretch window
MAX_SIDE_MULTIPLE = 4
TAPE_MINUTES_RANGE = (1.0, 600.0)

BASE_SCORE = 0.30
TYPICAL_LENGTH_SCORE = 0.20
UNUSUAL_LENGTH_SCORE = 0.05
FOLLOWING_PROGRAMME_SCORE = 0.10
TRANSIENT_SCORE = 0.10
BALANCE_SCORE = 0.10
INTERRUPTION_PENALTY = 0.10
TIMING_BONUS = 0.20
TIMING_PENALTY = 0.15


@dataclass(frozen=True)
class Timing:
    fit: float  # 1 inside the expected window, 0 well away from it
    reason: str


@dataclass(frozen=True)
class Evidence:
    duration: float
    transient_count: int
    interrupted_fraction: float  # share of the gap above the quiet level
    followed_by_programme: bool
    balance_change_db: float | None
    timing: Timing | None


def format_time(seconds: float) -> str:
    hundredths = round(seconds * 100)
    minutes, hundredths = divmod(hundredths, 6000)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{hundredths / 100:05.2f}"


def count_transients(gap: Sequence[Block], loud: Sequence[bool]) -> int:
    """Count separate bursts inside a gap, by loudness or by peak excursion.

    The first and last blocks are skipped: they can hold the edge of programme.
    """
    peaks = [max(block.peak_left, block.peak_right) for block in gap]
    threshold = max(median(peaks) + TRANSIENT_PEAK_RISE_DB, TRANSIENT_MIN_PEAK_DB)
    flags = [is_loud or peak >= threshold for peak, is_loud in zip(peaks, loud)]
    inner = flags[1:-1]
    return sum(flag and not before for before, flag in zip([False, *inner], inner))


def _balance(programme: Sequence[Block]) -> float | None:
    if len(programme) * BLOCK_SECONDS < MIN_BALANCE_SECONDS:
        return None
    return median(block.rms_left - block.rms_right for block in programme)


def balance_change(before: Sequence[Block], after: Sequence[Block]) -> float | None:
    """Change in left minus right level between programme before and after."""
    first, second = _balance(before), _balance(after)
    if first is None or second is None:
        return None
    return abs(second - first)


def timing_evidence(elapsed: float, tape_minutes: float) -> Timing:
    """Compare time since the first programme with whole numbers of sides."""
    side = tape_minutes * 60 / 2

    def distance(multiple: int) -> float:
        low, high = (multiple * side * factor for factor in SIDE_STRETCH)
        return max(low - elapsed, elapsed - high, 0.0)

    multiple = min(range(1, MAX_SIDE_MULTIPLE + 1), key=distance)
    fit = max(0.0, 1.0 - distance(multiple) / (side * TIMING_FALLOFF))
    expected = multiple * side
    verdict = "fits" if fit == 1 else "is near" if fit > 0 else "is far from"
    reason = (
        f"{format_time(elapsed)} after programme start {verdict} the expected side "
        f"end {multiple} x {format_time(side)} "
        f"({(elapsed - expected) / expected:+.1%})"
    )
    return Timing(fit, reason)


def validate_tape_minutes(tape_minutes: float | None) -> None:
    if tape_minutes is None:
        return
    low, high = TAPE_MINUTES_RANGE
    # The comparison is also false for NaN.
    if not low <= tape_minutes <= high:
        raise ValueError(
            f"tape minutes must be between {low:g} and {high:g}, not {tape_minutes}"
        )


def _parts(evidence: Evidence) -> list[tuple[float, str]]:
    """Each piece of evidence as (score contribution, reason)."""
    low, high = TYPICAL_GAP_SECONDS
    typical = low <= evidence.duration <= high
    length = "a typical" if typical else "an unusual"
    parts = [
        (BASE_SCORE, "programme audio runs into the quiet gap"),
        (
            TYPICAL_LENGTH_SCORE if typical else UNUSUAL_LENGTH_SCORE,
            f"{evidence.duration:.2f} s is {length} switch-over length",
        ),
    ]
    if evidence.followed_by_programme:
        parts.append((FOLLOWING_PROGRAMME_SCORE, "programme resumes after the gap"))
    else:
        parts.append((0.0, "little programme follows the gap"))
    count = evidence.transient_count
    plausible = 0 < count <= MAX_PLAUSIBLE_TRANSIENTS
    parts.append(
        (TRANSIENT_SCORE if plausible else 0.0, f"short transients in the gap: {count}")
    )
    if evidence.interrupted_fraction > HEAVY_INTERRUPTION_FRACTION:
        share = f"{evidence.interrupted_fraction:.0%}"
        parts.append((-INTERRUPTION_PENALTY, f"{share} of the gap is not quiet"))
    return [*parts, *_balance_parts(evidence), *_timing_parts(evidence)]


def _balance_parts(evidence: Evidence) -> list[tuple[float, str]]:
    change = evidence.balance_change_db
    if change is None:
        return [(0.0, "left/right balance could not be compared")]
    points = BALANCE_SCORE if change >= BALANCE_CHANGE_DB else 0.0
    return [(points, f"left/right balance changes by {change:.1f} dB")]


def _timing_parts(evidence: Evidence) -> list[tuple[float, str]]:
    timing = evidence.timing
    if timing is None:
        return []
    points = timing.fit * (TIMING_BONUS + TIMING_PENALTY) - TIMING_PENALTY
    return [(points, timing.reason)]


def score(evidence: Evidence) -> tuple[float, tuple[str, ...]]:
    parts = _parts(evidence)
    total = min(1.0, max(0.0, sum(points for points, _ in parts)))
    reasons = tuple(f"{points:+.2f} {reason}" for points, reason in parts)
    return round(total, 3), reasons
