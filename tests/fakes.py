"""Stand-ins for the player and its audio. Everything here is generated."""

import numpy as np

from spool.limits import CHANNELS, RATE

FULL_SCALE = 32768


def _sine(db: float, frames: int, hz: float) -> np.ndarray:
    """A sine whose peak is ``db`` dBFS; ``-inf`` gives exact zeros."""
    amplitude = 10 ** (db / 20) * FULL_SCALE
    wave = amplitude * np.sin(2 * np.pi * hz * np.arange(frames) / RATE)
    return np.clip(np.round(wave), -FULL_SCALE, FULL_SCALE - 1).astype("<i2")


def tone(
    db: float, seconds: float, hz: float = 440.0, right_db: float | None = None
) -> bytes:
    """Stereo PCM of a sine; ``right_db`` sets the right channel's own level."""
    frames = round(seconds * RATE)
    left = _sine(db, frames, hz)
    right = left if right_db is None else _sine(right_db, frames, hz)
    return np.column_stack((left, right)).tobytes()


def zeros(seconds: float) -> bytes:
    return bytes(round(seconds * RATE) * CHANNELS * 2)
