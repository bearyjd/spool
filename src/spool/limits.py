"""The audio format and every threshold and timing Spool uses."""

from dataclasses import dataclass

RATE = 48_000
CHANNELS = 2
BYTES_PER_FRAME = 4  # 16-bit stereo

# A take may start anywhere on the tape, so the cap allows half the tape again:
# enough for the side the take started on to play whole once more.
CAP_TAPE_FACTOR = 1.5
CAP_MARGIN_S = 15 * 60  # allowed beyond that
CAP_UNKNOWN_TAPE_MINUTES = 120  # assumed when the card gives no length

LOCK_RETRY_S = 0.5  # how long to try for the recording lock before giving up
LOCK_POLL_S = 0.05


@dataclass(frozen=True)
class Limits:
    """Times are in seconds, levels in dBFS and sizes in bytes."""

    startup_s: float = 900.0
    silence_s: float = 600.0
    stall_s: float = 10.0
    reconnect_s: float = 300.0
    flush_s: float = 2.0
    loss_bound_s: float = 5.0
    disk_check_s: float = 10.0
    disk_floor_bytes: int = 512 * 2**20
    disk_warn_bytes: int = 2**30
    disk_margin_bytes: int = 2**30
    reserve_bytes: int = 16 * 2**20
    first_audio_db: float = -55.0
    first_audio_s: float = 3.0
    dead_db: float = -68.0
    live_db: float = -45.0
    dead_s: float = 10.0
    zeros_s: float = 1.0
    block_s: float = 0.25  # the monitor measures audio in blocks of this length
    highpass_hz: float = 20.0  # removes a DC offset before levels are measured
    silence_fraction: float = 0.90  # quiet blocks within silence_s
    flat_run: int = 8  # identical samples that make a flat top
    flat_runs: int = 3  # flat tops within flat_window_s that mean clipping
    flat_peak_db: float = -12.0  # flat stretches below this level are ignored
    flat_window_s: float = 1.0
    clip_rearm_s: float = 30.0  # audio without clipping that ends a clipping episode
    click_s: float = 0.75  # loud runs no longer than this, tail included, are clicks
    gain_tolerance_db: float = 1.0  # a gain read-back this close is the gain set
    # Calibration puts the highest sample of a loud passage within these.
    target_low_db: float = -9.0
    target_high_db: float = -6.0
    # Audio short of the clock by more than both together was lost. Provisional:
    # to be tuned from tests on the hardware.
    dropout_tolerance_ppm: float = 500.0  # how far the player's clock may drift
    dropout_jitter_s: float = 2.0  # how late audio may arrive
    # The boot clock gaining more than this on the main clock means a sleep.
    sleep_tolerance_s: float = 2.0


def cap_seconds(tape_minutes: int | None) -> float:
    """The longest capture allowed, counted from the first audio."""
    minutes = CAP_UNKNOWN_TAPE_MINUTES if tape_minutes is None else tape_minutes
    return minutes * 60 * CAP_TAPE_FACTOR + CAP_MARGIN_S
