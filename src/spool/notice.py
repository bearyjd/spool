"""Warnings about a take, kept in its record."""

from dataclasses import dataclass

KINDS = (
    "clipping", "channel_lost", "zeros", "silence", "repeat", "no_frames",
    "disconnected", "moved", "resumed", "gain_changed", "overrun", "dropout",
    "disk_low", "disk_full", "startup_timeout", "cap_reached", "interrupted",
)  # fmt: skip


@dataclass(frozen=True)
class Notice:
    kind: str  # one of KINDS
    at_s: float
    message: str

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown notice kind {self.kind!r}")
