import math
from dataclasses import replace

import numpy as np
import pytest
from fakes import tone, zeros

from spool.levels import to_frames
from spool.limits import RATE, Limits
from spool.monitor import Monitor

SHORT = Limits(first_audio_s=1.0, dead_s=2.0, silence_s=4.0, zeros_s=1.0)
OFF = float("-inf")
BLANK_DB = -80.0


def blank(seconds: float) -> bytes:
    """Blank tape: floor noise, not exact zeros."""
    return tone(BLANK_DB, seconds)


def sound(seconds: float) -> bytes:
    return tone(-25.0, seconds)


def feed(monitor: Monitor, *pieces: bytes) -> list:
    return [n for piece in pieces for n in monitor.feed(to_frames(piece))]


def heard(pcm: bytes, limits: Limits = SHORT) -> list[tuple[str, float]]:
    return [(n.kind, n.at_s) for n in feed(Monitor(limits), pcm)]


def clipping(seconds: float) -> bytes:
    ceiling = round(10 ** (-3.5 / 20) * 32768)
    return np.clip(to_frames(tone(-2.0, seconds)), -ceiling, ceiling).tobytes()


def test_dead_channel_alerts_once():
    notices = feed(Monitor(SHORT), tone(-25.0, 6.0, right_db=OFF))
    assert [(n.kind, n.at_s) for n in notices] == [("channel_lost", 2.0)]
    assert "right" in notices[0].message


def test_dead_left_channel_is_named():
    notices = feed(Monitor(SHORT), tone(OFF, 3.0, right_db=-25.0))
    assert [n.kind for n in notices] == ["channel_lost"]
    assert "left" in notices[0].message


def test_floor_noise_channel_is_dead():
    assert heard(tone(-25.0, 4.0, right_db=-73.0)) == [("channel_lost", 2.0)]


def test_quiet_healthy_channel_is_silent_alert_free():
    assert heard(tone(-25.0, 6.0, right_db=-40.0)) == []


def test_no_channel_is_dead_while_the_other_is_not_live():
    assert heard(tone(-50.0, 5.0, right_db=OFF)) == []


def test_signal_on_the_dead_channel_restarts_its_time():
    lost = tone(-25.0, 1.75, right_db=OFF)
    assert feed(Monitor(SHORT), lost, sound(0.5), lost) == []


def test_dead_channel_is_found_in_sound_with_pauses():
    burst_then_pause = tone(-25.0, 1.5, right_db=OFF) + tone(
        BLANK_DB, 0.5, right_db=OFF
    )
    assert heard(burst_then_pause * 3) == [("channel_lost", 2.5)]


def test_pause_on_the_live_channel_does_not_repeat_the_dead_alert():
    lost = tone(-25.0, 3.0, right_db=OFF)
    notices = feed(Monitor(SHORT), lost, blank(1.0), lost)
    assert [n.kind for n in notices] == ["channel_lost"]


def test_dead_channel_alert_rearms_after_the_channel_returns():
    lost = tone(-25.0, 3.0, right_db=OFF)
    notices = feed(Monitor(SHORT), lost, sound(0.5), lost)
    assert [(n.kind, n.at_s) for n in notices] == [
        ("channel_lost", 2.0),
        ("channel_lost", 5.5),
    ]


def test_exact_zeros_alert():
    assert heard(zeros(3.0)) == [("zeros", 1.0)]


def test_zeros_alert_needs_the_whole_time_and_rearms():
    assert heard(zeros(0.75) + blank(0.25) + zeros(0.75)) == []
    twice = zeros(1.5) + blank(0.25) + zeros(1.5)
    assert heard(twice) == [("zeros", 1.0), ("zeros", 2.75)]


def dropout(start: int, frames: int, seconds: float = 3.0) -> np.ndarray:
    """A steady signal holding exact zeros from frame ``start``."""
    audio = np.full((round(seconds * RATE), 2), 1000, dtype=np.int16)
    audio[start : start + frames] = 0
    return audio


@pytest.mark.parametrize("start", [1, 4800, 11_999, 30_000])
def test_zeros_are_found_wherever_they_start(start):
    notices = Monitor(SHORT).feed(dropout(start, RATE))
    block_end = math.ceil((start + RATE) / 12_000) * 0.25
    assert [(n.kind, n.at_s) for n in notices] == [("zeros", block_end)]


@pytest.mark.parametrize("start", [1, 4800, 11_999])
def test_zeros_one_frame_short_are_not_reported(start):
    assert Monitor(SHORT).feed(dropout(start, RATE - 1)) == ()


def test_one_long_run_of_zeros_off_the_grid_alerts_once():
    notices = Monitor(SHORT).feed(dropout(4800, 2 * RATE))
    assert [(n.kind, n.at_s) for n in notices] == [("zeros", 1.25)]


def test_one_sounding_frame_breaks_a_run_of_zeros():
    audio = dropout(4800, round(1.5 * RATE))
    audio[40_000, 1] = 1
    assert Monitor(SHORT).feed(audio) == ()


def test_dc_offset_alone_is_silence():
    offset = np.full((3 * RATE, 2), 3000, dtype=np.int16)
    monitor = Monitor(SHORT)
    assert monitor.feed(offset) == ()
    assert not monitor.has_first_audio


def test_short_click_is_not_first_audio():
    monitor = Monitor(Limits())
    feed(monitor, tone(-6.0, 0.5), blank(3.0))
    assert not monitor.has_first_audio


def test_sustained_audio_on_one_channel_is_first_audio():
    monitor = Monitor(Limits())
    one_side = tone(OFF, 3.0, right_db=-25.0)
    feed(monitor, one_side[:-RATE])
    assert not monitor.has_first_audio
    feed(monitor, one_side[-RATE:])
    assert monitor.has_first_audio


def test_first_audio_must_be_sustained_without_a_break():
    monitor = Monitor(Limits())
    feed(monitor, sound(2.0), blank(0.5), sound(2.0))
    assert not monitor.has_first_audio


def test_silence_alert_only_after_first_audio():
    monitor = Monitor(SHORT)
    assert feed(monitor, blank(6.0)) == []
    notices = feed(monitor, sound(1.0), blank(5.0))
    assert [(n.kind, n.at_s) for n in notices] == [("silence", 11.0)]
    assert "stop" in notices[0].message


def test_silence_on_one_channel_only_is_not_silence():
    limits = replace(SHORT, dead_s=60.0)
    assert heard(sound(1.0) + tone(BLANK_DB, 6.0, right_db=-40.0), limits) == []


def test_clicks_on_blank_tape_still_count_as_silence():
    monitor = Monitor(replace(SHORT, silence_s=10.0))
    monitor.confirm_play()
    # The high-pass tail makes the block after a loud click loud as well.
    click_then_blank = tone(-6.0, 0.25) + blank(4.75)
    notices = feed(monitor, click_then_blank * 2)
    assert [(n.kind, n.at_s) for n in notices] == [("silence", 10.0)]


def test_too_much_sound_is_not_silence():
    monitor = Monitor(SHORT)
    monitor.confirm_play()
    assert feed(monitor, (sound(0.5) + blank(1.5)) * 4) == []


def test_silence_alert_rearms_after_sound():
    episode = sound(1.0) + blank(5.0)
    assert heard(episode * 2) == [("silence", 5.0), ("silence", 10.75)]


def test_clicks_after_a_silence_alert_do_not_repeat_it():
    monitor = Monitor(SHORT)
    monitor.confirm_play()
    two_clicks = sound(0.25) + blank(0.5) + sound(0.25)
    notices = feed(monitor, blank(4.0), two_clicks, blank(5.0))
    assert [(n.kind, n.at_s) for n in notices] == [("silence", 4.0)]


def test_brief_sound_within_a_silence_does_not_repeat_the_alert():
    monitor = Monitor(replace(SHORT, silence_s=10.0, first_audio_s=0.5))
    monitor.confirm_play()
    notices = feed(monitor, blank(10.0), sound(1.0), blank(1.0))
    assert [(n.kind, n.at_s) for n in notices] == [("silence", 10.0)]


def test_second_silence_is_reported_after_sound_in_short_phrases():
    limits = replace(SHORT, silence_s=4.0, first_audio_s=2.0)
    phrases = (sound(1.25) + blank(0.5)) * 3
    pcm = sound(2.0) + blank(4.0) + phrases + blank(4.0)
    assert heard(pcm, limits) == [("silence", 6.0), ("silence", 14.5)]


def test_loud_clicks_across_blocks_do_not_repeat_the_silence_alert():
    monitor = Monitor(replace(SHORT, first_audio_s=0.5))
    monitor.confirm_play()
    # 0.25 s starting just before a block ends: three loud blocks with the tail.
    click = blank(0.249) + tone(-6.0, 0.25) + blank(0.501)
    notices = feed(monitor, blank(4.0), click * 2, blank(5.0))
    assert [(n.kind, n.at_s) for n in notices] == [("silence", 4.0)]


def test_confirm_play_starts_silence_tracking():
    monitor = Monitor(SHORT)
    monitor.confirm_play()
    assert monitor.has_first_audio
    first = feed(monitor, blank(2.0))
    monitor.confirm_play()
    notices = first + feed(monitor, blank(4.0))
    assert [(n.kind, n.at_s) for n in notices] == [("silence", 4.0)]


def test_clipping_alerts_once():
    assert heard(clipping(3.0)) == [("clipping", 0.25)]


def test_one_full_scale_sample_alerts():
    frames = to_frames(sound(1.0)).copy()
    frames[RATE // 2, 1] = -32768
    notices = Monitor(SHORT).feed(frames)
    assert [(n.kind, n.at_s) for n in notices] == [("clipping", 0.75)]


def test_clipped_bursts_close_together_alert_once():
    burst_then_clean = clipping(0.5) + sound(5.0)
    pcm = burst_then_clean * 2 + clipping(0.5)
    assert heard(pcm, Limits()) == [("clipping", 0.25)]


@pytest.mark.parametrize(
    ("clean_s", "expected"),
    [(2.75, [0.25]), (3.0, [0.25, 3.75]), (4.0, [0.25, 4.75])],
)
def test_clipping_alerts_again_only_after_a_long_enough_clean_stretch(
    clean_s, expected
):
    pcm = clipping(0.5) + sound(clean_s) + clipping(0.5)
    notices = heard(pcm, replace(SHORT, clip_rearm_s=3.0))
    assert notices == [("clipping", at_s) for at_s in expected]


def test_every_clipped_burst_restarts_the_clean_time():
    pcm = (clipping(0.5) + sound(2.0)) * 3
    assert heard(pcm, replace(SHORT, clip_rearm_s=3.0)) == [("clipping", 0.25)]


def test_unbroken_clipping_alerts_once_however_short_the_rearm_time():
    limits = replace(SHORT, clip_rearm_s=0.25)
    assert heard(clipping(3.0), limits) == [("clipping", 0.25)]


def flats_at(*starts: float, seconds: float = 2.0) -> np.ndarray:
    frames = to_frames(tone(-6.0, seconds)).copy()
    for start in starts:
        first = round(start * RATE)
        frames[first : first + 8] = 20000
    return frames


def test_flat_tops_spread_over_several_blocks_are_clipping():
    notices = Monitor(SHORT).feed(flats_at(0.1, 0.35, 0.6))
    assert [(n.kind, n.at_s) for n in notices] == [("clipping", 0.75)]


def test_flat_tops_further_apart_than_the_window_are_not_clipping():
    assert Monitor(SHORT).feed(flats_at(0.1, 0.6, 1.35)) == ()


@pytest.mark.parametrize("starts", [(0.2, 0.7, 1.1), (0.24, 0.6, 1.2)])
def test_flat_tops_within_a_window_are_clipping_across_blocks(starts):
    notices = Monitor(SHORT).feed(flats_at(*starts))
    assert [(n.kind, n.at_s) for n in notices] == [("clipping", 1.25)]


@pytest.mark.parametrize("shift", [0, 1, 5999, 11_993, 11_999])
def test_flat_tops_a_whole_window_apart_are_clipping(shift):
    first = 0.5 + shift / RATE
    frames = flats_at(first, first + 0.5, first + 1.0, seconds=3.0)
    assert [n.kind for n in Monitor(SHORT).feed(frames)] == ["clipping"]


@pytest.mark.parametrize("size", [997, 12_000, 31_013])
def test_any_chunk_size_gives_the_same_notices(size):
    pcm = sound(1.0) + tone(-25.0, 3.0, right_db=OFF) + zeros(1.5) + blank(3.0)
    frames = to_frames(pcm + clipping(0.5))
    whole = Monitor(SHORT).feed(frames)
    monitor = Monitor(SHORT)
    pieces = [
        notice
        for start in range(0, len(frames), size)
        for notice in monitor.feed(frames[start : start + size])
    ]
    assert {n.kind for n in whole} == {"channel_lost", "zeros", "silence", "clipping"}
    assert tuple(pieces) == whole


def test_caller_may_reuse_its_buffer():
    buffer = np.zeros((6000, 2), dtype=np.int16)
    monitor = Monitor(replace(SHORT, zeros_s=0.25))
    buffer[:] = 1000
    assert monitor.feed(buffer) == ()
    buffer[:] = 0
    assert monitor.feed(buffer) == ()


def test_empty_feed():
    assert Monitor(SHORT).feed(to_frames(b"")) == ()


@pytest.mark.parametrize(
    "frames",
    [
        np.zeros((10, 2), dtype=np.float64),
        np.zeros((10, 1), dtype=np.int16),
        np.zeros(10, dtype=np.int16),
    ],
)
def test_wrong_kind_of_frames_is_refused(frames):
    with pytest.raises(ValueError, match="int16"):
        Monitor(SHORT).feed(frames)


def spiked(pcm: bytes):
    """The audio as frames, with one sample at full scale in the middle."""
    frames = to_frames(pcm).copy()
    frames[len(frames) // 2, 0] = 32767
    return frames


def test_finish_checks_the_last_partial_block_for_clipping():
    monitor = Monitor(SHORT)
    assert feed(monitor, sound(1.0)) == []
    assert monitor.feed(spiked(sound(0.1))) == ()
    [notice] = monitor.finish()
    assert (notice.kind, notice.at_s) == ("clipping", 1.1)


def test_finish_finds_a_flat_top_below_full_scale_in_the_last_partial_block():
    monitor = Monitor(SHORT)
    assert feed(monitor, sound(1.0), clipping(0.1)) == []
    assert [n.kind for n in monitor.finish()] == ["clipping"]


def test_finish_reports_the_last_partial_block_only_once():
    monitor = Monitor(SHORT)
    monitor.feed(spiked(sound(0.1)))
    assert [n.kind for n in monitor.finish()] == ["clipping"]
    assert monitor.finish() == ()


def test_finish_does_not_repeat_a_clipping_episode_already_reported():
    monitor = Monitor(SHORT)
    assert [n.kind for n in feed(monitor, clipping(0.6))] == ["clipping"]
    assert monitor.finish() == ()


def test_finish_with_no_audio_left_over_reports_nothing():
    monitor = Monitor(SHORT)
    assert monitor.finish() == ()
    feed(monitor, sound(0.5))
    assert monitor.finish() == ()


@pytest.mark.parametrize("before_s", [0.0, 2.0])
@pytest.mark.parametrize("frames", [1, 8, 25, 480, 11_999])
@pytest.mark.parametrize("db", [OFF, BLANK_DB, -25.0, -0.5])
def test_finish_raises_no_false_alarm_on_a_short_unclipped_tail(before_s, frames, db):
    monitor = Monitor(SHORT)
    if before_s:
        feed(monitor, sound(before_s))
    assert feed(monitor, tone(db, frames / RATE)) == []
    assert monitor.finish() == ()


def test_finish_checks_nothing_but_clipping():
    monitor = Monitor(replace(SHORT, zeros_s=1.1, silence_s=1.25, dead_s=1.25))
    monitor.confirm_play()
    assert feed(monitor, zeros(1.2)) == []
    assert monitor.finish() == ()
