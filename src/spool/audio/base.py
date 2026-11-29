"""What the recorder needs of a capture backend: a player and its volume control."""

from dataclasses import dataclass
from typing import Protocol

LOSS_KINDS = ("disconnect", "stall", "restart", "error")


@dataclass(frozen=True)
class Identity:
    """One player as it is attached now."""

    usb_id: str
    serial: str
    instance: str  # changes on every re-plug

    def same_player(self, other: "Identity") -> bool:
        """Whether both are one player, however often it was re-plugged."""
        return (self.usb_id, self.serial) == (other.usb_id, other.serial)


class SourceError(Exception):
    """The audio source cannot do what was asked of it."""


class StreamLost(SourceError):
    """The stream, or the device behind it, is gone. ``kind`` says how."""

    def __init__(self, message: str = "", kind: str = "disconnect") -> None:
        if kind not in LOSS_KINDS:
            raise ValueError(f"unknown stream loss kind {kind!r}")
        super().__init__(message)
        self.kind = kind


class PlayerBusy(SourceError):
    """Another client is already capturing this player."""


class Stream(Protocol):
    """Open capture from one instance of a player."""

    identity: Identity  # what was opened

    def read(self, timeout_s: float) -> bytes:
        """Whole frames in the order captured; b"" if none arrived in time.

        Capture runs from ``open`` and goes on between calls, so audio may be
        waiting. A read with a timeout that finds audio waiting returns at once,
        with at least ``timeout_s`` worth of it, or with all of it if there is
        less, however small the pieces it was captured or queued in. So a read
        that returns less than ``timeout_s`` worth left none waiting; the recorder
        relies on this to tell lost audio from late audio.

        ``read(0)`` calls with no other read between them, up to the first
        that returns b"", are a run. For the instant of its first call:

        - The run returns every frame captured before then, partial periods
          included, wherever the backend or the system holds it. No later read
          returns one.
        - The run then returns b"" although capture goes on. It may also return
          some audio captured after that instant; the rest is for later reads.
        - A call may wait for earlier audio still in flight, but the whole run
          takes well under a second. If it cannot tell by then that all of that
          audio has been returned, it raises StreamLost (kind "stall"): b"" is
          never a guess.

        The recorder discards a run's audio: it is from before the gain was
        verified.
        """
        ...

    def current_identity(self) -> Identity | None:
        """What the bytes last returned by ``read`` were captured from.

        It answers for the time of capture, not for the moment of this call: audio
        captured before a loss keeps its identity. None if that is not known.
        """
        ...

    def overruns(self) -> int:
        """How often the capture buffer has dropped audio so far."""
        ...

    def close(self) -> None: ...


class Player(Protocol):
    def find(self) -> Identity | None:
        """The player, or None if it is absent or more than one matches."""
        ...

    def open(self, identity: Identity) -> Stream:
        """Start capturing it. Raises PlayerBusy if another client already is."""
        ...


class Mixer(Protocol):
    """The input volume of a player.

    Every call raises StreamLost if the device behind ``identity`` is no longer
    that instance: the volume of another device is never read or changed.
    """

    def range_db(self, identity: Identity) -> tuple[float, float]: ...

    def get_db(self, identity: Identity) -> float: ...

    def set_db(self, identity: Identity, db: float) -> None: ...
