"""A recorder to be killed: one take of a synthetic tone, paced in real time.

Run by the crash tests as ``python killable.py LIBRARY``. It records into tape
002 of that library and ends by itself if nobody kills it.
"""

import sys
import time
from pathlib import Path

from fakes import Audio, FakePlayer, harness, tone

from spool.lock import RecordingLock

SECONDS = 30  # far longer than a test needs before it kills this process


class RealClock:
    """The clock of the fakes, but waiting for real."""

    def __call__(self) -> float:
        return time.monotonic()

    def advance(self, seconds: float) -> None:
        time.sleep(seconds)


def main(library: Path) -> None:
    clock = RealClock()
    chunk = Audio(tone(-12, 0.25))
    player = FakePlayer([chunk] * (SECONDS * 4), clock)
    (library / "002").mkdir(parents=True)  # a tape exists before it is described
    with RecordingLock.acquire(library) as lock:
        lock.describe("002", 1)  # the take that harness creates
        harness(library, [], clock=clock, player=player)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
