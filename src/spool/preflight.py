"""What must hold before a take: the programs, the player and the disk space.

It takes no mixer, so it cannot change the volume.
"""

import math
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

from spool.audio.base import Identity, Player, PlayerBusy, SourceError
from spool.faults import MIB, READ_TIMEOUT_S, busy, close_stream
from spool.limits import BYTES_PER_FRAME, RATE, Limits


class PreflightError(Exception):
    """A take cannot start; ``problems`` names everything that stops it."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(self.problems))


def preflight(
    player: Player,
    free_bytes: Callable[[Path], int],
    library: Path,
    cap_s: float,
    required: Sequence[str],
    limits: Limits,
    now: Callable[[], float],
    which: Callable[[str], str | None] = shutil.which,
) -> Identity:
    """The player to record from, or PreflightError with every problem found."""
    problems = [
        f"the program {name} was not found" for name in required if which(name) is None
    ]
    identity, player_problem = _check_player(player, limits, now)
    disk_problem = _check_disk(free_bytes, library, cap_s, limits)
    problems += [found for found in (player_problem, disk_problem) if found]
    if problems:
        raise PreflightError(problems)
    return identity


def _check_player(
    player: Player, limits: Limits, now: Callable[[], float]
) -> tuple[Identity | None, str | None]:
    """The player if it delivers audio, else what is wrong with it."""
    try:
        identity = player.find()
        if identity is None:
            return None, "the player was not found, or more than one matches"
        if not _delivers(player, identity, limits.stall_s, now):
            silence = f"the player delivered no audio within {limits.stall_s:g} s"
            return None, silence
    except PlayerBusy as error:
        return None, busy(error).message
    except (SourceError, OSError) as error:
        return None, f"the player could not be read: {error}"
    return identity, None


def _delivers(
    player: Player, identity: Identity, within_s: float, now: Callable[[], float]
) -> bool:
    """Whether any audio arrives in time. What does arrive is discarded."""
    stream = player.open(identity)
    try:
        deadline = now() + within_s
        while not stream.read(READ_TIMEOUT_S):
            if now() >= deadline:
                return False
        return True
    finally:
        close_stream(stream)


def _check_disk(
    free_bytes: Callable[[Path], int], library: Path, cap_s: float, limits: Limits
) -> str | None:
    """Room for the longest take, waiting for play included, and a margin."""
    frames = math.ceil((limits.startup_s + cap_s) * RATE)
    needed = frames * BYTES_PER_FRAME + limits.disk_margin_bytes
    try:
        free = free_bytes(library)
    except OSError as error:
        return f"the free space in {library} could not be checked: {error}"
    if free >= needed:
        return None
    return (
        f"not enough disk space in {library}: "
        f"{math.ceil(needed / MIB)} MiB needed, {free // MIB} MiB free"
    )
