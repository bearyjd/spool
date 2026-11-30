import dataclasses

import pytest

from spool.limits import BYTES_PER_FRAME, CHANNELS, RATE, Limits, cap_seconds


def test_cap_seconds():
    assert cap_seconds(60) == 75 * 60 and cap_seconds(None) == 135 * 60
    assert Limits().startup_s == 900 and Limits().silence_s == 600


def test_audio_format():
    assert (RATE, CHANNELS, BYTES_PER_FRAME) == (48000, 2, 4)


def test_defaults():
    assert dataclasses.asdict(Limits()) == {
        "startup_s": 900.0,
        "silence_s": 600.0,
        "stall_s": 10.0,
        "reconnect_s": 300.0,
        "flush_s": 2.0,
        "loss_bound_s": 5.0,
        "disk_check_s": 10.0,
        "disk_floor_bytes": 512 * 2**20,
        "disk_warn_bytes": 2**30,
        "disk_margin_bytes": 2**30,
        "reserve_bytes": 16 * 2**20,
        "first_audio_db": -55.0,
        "first_audio_s": 3.0,
        "dead_db": -68.0,
        "live_db": -45.0,
        "dead_s": 10.0,
        "zeros_s": 1.0,
        "block_s": 0.25,
        "highpass_hz": 20.0,
        "silence_fraction": 0.90,
        "flat_run": 8,
        "flat_runs": 3,
        "flat_peak_db": -12.0,
        "flat_window_s": 1.0,
        "clip_rearm_s": 30.0,
        "click_s": 0.75,
        "gain_tolerance_db": 1.0,
        "target_low_db": -9.0,
        "target_high_db": -6.0,
        "dropout_tolerance_ppm": 500.0,
        "dropout_jitter_s": 2.0,
    }


def test_limits_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Limits().stall_s = 1.0
