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
    flat_history_frames,
    flat_top_end,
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


@dataclass(frozen=True)
class _ZeroRun:
    """The unbroken exact zeros on both channels up to the latest frame."""

    frames: int = 0
    reported: bool = False

    def step(self, block: np.ndarray, needed: int) -> tuple["_ZeroRun", bool]:
        """The run after ``block``, and whether to report one now."""
        sounding = np.flatnonzero(block.any(axis=1))
        # A run that ends inside this block still includes its leading zeros.
        frames = self.frames + int(sounding[0] if sounding.size else len(block))
        report = not self.reported and frames >= needed
        if not sounding.size:
            return _ZeroRun(frames, self.reported or report), report
        return _ZeroRun(len(block) - 1 - int(sounding[-1])), report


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
        self._history = np.empty((0, CHANNELS), dtype=np.int16)  # for flat tops
        self._flat_end = 0  # frames fed up to the end of the latest flat top
        self._loud_blocks = 0  # in a row, up to the latest block
        self._heard = False
        self._programme = False  # first audio by its loudness, never confirmed
        self._sound_blocks = 0  # loud for longer than a click, since a silence
        self._clipping = _Episode()
        self._unclipped_blocks = 0  # in a row
        self._zeros = _ZeroRun()
        self._lost = (_Episode(),) * CHANNELS
        self._silence = _Episode()
        self._quiet = _QuietWindow(
            _blocks_in(limits.silence_s, limits), limits.silence_fraction
        )

    @property
    def has_first_audio(self) -> bool:
        return self._heard

    @property
    def heard_no_programme(self) -> bool:
        """Whether audio was measured and none of it counted as first audio.

        Only loudness counts here: ``confirm_play`` does not.
        """
        return self._frames_done > 0 and not self._programme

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

    def finish(self) -> tuple[Notice, ...]:
        """Check the audio still waiting for a full block for clipping.

        For the end of a take. Nothing else is judged on so short a stretch, and a
        second call finds nothing left.
        """
        tail, self._pending = self._pending, self._pending[:0]
        if not len(tail):
            return ()
        self._frames_done += len(tail)
        at_s = self._frames_done / RATE
        return tuple(
            Notice(kind, at_s, message)
            for kind, message in self._check_clipping(tail)
        )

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
        limits = self._limits
        size = flat_history_frames(limits)
        self._history = np.concatenate((self._history, block))[-size:]
        cut = self._frames_done > len(self._history)
        end = flat_top_end(self._history, limits, cut=cut)
        flat_end = self._frames_done - len(self._history) + end if end else 0
        # A flat top counts once: it stays in the history after it has passed.
        clipped = has_full_scale(block) or flat_end > self._flat_end
        self._flat_end = max(self._flat_end, flat_end)
        self._unclipped_blocks = 0 if clipped else self._unclipped_blocks + 1
        cleared = self._unclipped_blocks >= _blocks_in(limits.clip_rearm_s, limits)
        self._clipping, report = self._clipping.step(clipped, cleared, 1)
        if not report:
            return []
        return [("clipping", "the audio is clipping; this take will be flagged")]

    def _check_zeros(self, block: np.ndarray) -> list[tuple[str, str]]:
        needed = round(self._limits.zeros_s * RATE)
        self._zeros, report = self._zeros.step(block, needed)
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
        needed = _blocks_in(limits.first_audio_s, limits)
        self._programme = self._programme or self._loud_blocks >= needed
        if not self._heard:
            self._heard = self._loud_blocks >= needed
            return []
        silent = self._quiet.add(loudest_db < limits.first_audio_db)
        # A silence ends only once enough sound has been heard as well. Clicks
        # do not count as sound, or they would bring the alert back.
        click = _blocks_in(limits.click_s, limits)
        if self._loud_blocks > click:
            first = self._loud_blocks == click + 1  # count the whole run so far
            self._sound_blocks += self._loud_blocks if first else 1
        cleared = self._sound_blocks >= needed and not silent
        self._silence, report = self._silence.step(silent, cleared, 1)
        if not report:
            return []
        self._sound_blocks = 0
        return [("silence", "long silence; consider stopping the recording")]
