"""Live checks on the audio of a take, as it is captured.

The audio is measured in blocks of ``Limits.block_s``. Each problem is reported
once when it starts, and again only after it has cleared. Every feed costs the
same however long the take or the silence window is.
"""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from spool.levels import (
    FULL_SCALE,
    HighPass,
    flat_topped,
    has_full_scale,
    rms_db,
)
from spool.limits import CHANNELS, RATE, Limits
from spool.notice import Notice

CHANNEL_NAMES = ("left", "right")


def _blocks_in(seconds: float, limits: Limits) -> int:
    """The number of whole blocks needed to span ``seconds``."""
    return max(1, math.ceil(seconds / limits.block_s - 1e-9))


@dataclass(frozen=True)
class _Episode:
    """How long a condition has held, and whether it has been reported."""

    blocks: int = 0
    reported: bool = False

    def step(self, holds: bool, cleared: bool, needed: int) -> tuple["_Episode", bool]:
        """The next state, and whether to report now.

        ``holds`` must be true for ``needed`` blocks in a row. A reported
        episode lasts until ``cleared``.
        """
        blocks = self.blocks + 1 if holds else 0
        reported = self.reported and not cleared
        report = not reported and blocks >= needed
        return _Episode(blocks, reported or report), report


class _QuietWindow:
    """Which of the latest blocks were quiet, with a running count."""

    def __init__(self, size: int, fraction: float) -> None:
        self._blocks: deque[bool] = deque(maxlen=size)
        self._needed = fraction * size - 1e-9
        self._quiet = 0

    def add(self, quiet: bool) -> bool:
        """Add a block; true if the window is full and quiet enough."""
        if len(self._blocks) == self._blocks.maxlen:
            self._quiet -= self._blocks[0]  # about to be pushed out
        self._blocks.append(quiet)
        self._quiet += quiet
        full = len(self._blocks) == self._blocks.maxlen
        return full and self._quiet >= self._needed


class Monitor:
    """Watches int16 stereo frames; ``at_s`` of a notice counts the audio fed."""

    def __init__(self, limits: Limits) -> None:
        self._limits = limits
        self._block_frames = round(limits.block_s * RATE)
        self._pending = np.empty((0, CHANNELS), dtype=np.int16)
        self._frames_done = 0
        self._high_pass = HighPass(limits.highpass_hz)
        self._recent: deque[np.ndarray] = deque(
            maxlen=_blocks_in(limits.flat_window_s, limits)
        )
        self._loud_blocks = 0  # in a row, up to the latest block
        self._heard = False
        self._sound_since_silence = False
        self._clipping = _Episode()
        self._unclipped_blocks = 0  # in a row with no clipping in the window
        self._zeros = _Episode()
        self._lost = (_Episode(),) * CHANNELS
        self._silence = _Episode()
        self._quiet = _QuietWindow(
            _blocks_in(limits.silence_s, limits), limits.silence_fraction
        )

    @property
    def has_first_audio(self) -> bool:
        return self._heard

    def confirm_play(self) -> None:
        """The owner says the tape is playing, whether or not it was heard."""
        self._heard = True

    def feed(self, frames: np.ndarray) -> tuple[Notice, ...]:
        """Take any number of frames and report the problems that began."""
        if frames.dtype != np.int16 or frames.shape[1:] != (CHANNELS,):
            raise ValueError(
                f"expected int16 frames of shape (n, {CHANNELS}), "
                f"got {frames.dtype} {frames.shape}"
            )
        # Always a new array: the caller may reuse its buffer.
        audio = np.concatenate((self._pending, frames))
        size = self._block_frames
        whole = len(audio) - len(audio) % size
        notices = tuple(
            notice
            for start in range(0, whole, size)
            for notice in self._block(audio[start : start + size])
        )
        self._pending = audio[whole:].copy()
        return notices

    def _block(self, block: np.ndarray) -> list[Notice]:
        self._frames_done += len(block)
        filtered = self._high_pass(block / FULL_SCALE)
        levels = tuple(rms_db(filtered[:, channel]) for channel in range(CHANNELS))
        found = [
            *self._check_clipping(block),
            *self._check_zeros(block),
            *self._check_channels(block, levels),
            *self._check_silence(max(levels)),
        ]
        at_s = self._frames_done / RATE
        return [Notice(kind, at_s, message) for kind, message in found]

    def _check_clipping(self, block: np.ndarray) -> list[tuple[str, str]]:
        self._recent.append(block.copy())
        window = np.concatenate(self._recent)
        clipped = has_full_scale(window) or flat_topped(window, self._limits)
        self._unclipped_blocks = 0 if clipped else self._unclipped_blocks + 1
        # The window still shows clipping for this many blocks of clean audio.
        lag = self._recent.maxlen - 1
        rearm = _blocks_in(self._limits.clip_rearm_s, self._limits)
        cleared = not clipped and self._unclipped_blocks + lag >= rearm
        self._clipping, report = self._clipping.step(clipped, cleared, 1)
        if not report:
            return []
        return [("clipping", "the audio is clipping; this take will be flagged")]

    def _check_zeros(self, block: np.ndarray) -> list[tuple[str, str]]:
        silent = not block.any()
        needed = _blocks_in(self._limits.zeros_s, self._limits)
        self._zeros, report = self._zeros.step(silent, not silent, needed)
        if not report:
            return []
        return [("zeros", "the input is delivering exact zeros on both channels")]

    def _check_channels(
        self, block: np.ndarray, levels: tuple[float, ...]
    ) -> list[tuple[str, str]]:
        limits = self._limits
        needed = _blocks_in(limits.dead_s, limits)
        found, episodes = [], []
        for channel, episode in enumerate(self._lost):
            dead = levels[channel] < limits.dead_db or not block[:, channel].any()
            other_live = levels[1 - channel] > limits.live_db
            # While both channels are quiet the time is held: starting again at
            # every pause would hide a dead channel in speech. Signal on this
            # channel restarts the time and ends the episode.
            report = False
            if other_live or not dead:
                episode, report = episode.step(dead, not dead, needed)
            episodes.append(episode)
            if report:
                name = CHANNEL_NAMES[channel]
                found.append(("channel_lost", f"no signal on the {name} channel"))
        self._lost = tuple(episodes)
        return found

    def _check_silence(self, loudest_db: float) -> list[tuple[str, str]]:
        limits = self._limits
        loud = loudest_db > limits.first_audio_db
        self._loud_blocks = self._loud_blocks + 1 if loud else 0
        sustained = self._loud_blocks >= _blocks_in(limits.first_audio_s, limits)
        if not self._heard:
            self._heard = sustained
            return []
        silent = self._quiet.add(loudest_db < limits.first_audio_db)
        # A silence ends only once sustained sound has been heard as well, so
        # that clicks on blank tape do not end it and bring the alert back.
        self._sound_since_silence |= sustained
        cleared = self._sound_since_silence and not silent
        self._silence, report = self._silence.step(silent, cleared, 1)
        if not report:
            return []
        self._sound_since_silence = False
        return [("silence", "long silence; consider stopping the recording")]
