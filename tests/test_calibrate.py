import dataclasses
import math
from collections.abc import Container

import numpy as np
import pytest
from fakes import FULL_SCALE, PLAYER, FakeClock, FakeMixer
from takes import make_tape

from spool.audio.base import Identity, SourceError, StreamLost
from spool.calibrate import CalibrationResult, calibrate
from spool.limits import RATE, Limits
from spool.take import TakeRecord, create_take_dir, load_take, save_take

LIMITS = Limits()
WINDOW_S = 0.5
OTHER = Identity("ffff:0002", "SN0002", "1/5")
SILENT = -math.inf


def amplitude(db: float) -> float:
    return 10 ** (db / 20) * FULL_SCALE


class GainStream:
    """A player playing a tone whose level follows the mixer's volume.

    ``left_db`` and ``right_db`` are the peaks at a volume of 0 dB. A ``flat_db``
    clips the tone before the volume control. ``waiting`` is audio already
    captured, which read(0) and timed reads return before anything new.
    ``after`` maps a number of timed reads to what happens from then on.
    """

    def __init__(
        self,
        mixer: FakeMixer,
        clock: FakeClock,
        left_db: float = -10.0,
        right_db: float | None = None,
        flat_db: float | None = None,
    ) -> None:
        self.identity = PLAYER
        self.mixer = mixer
        self.clock = clock
        self.levels = (left_db, left_db if right_db is None else right_db)
        self.flat_db = flat_db
        self.waiting: list[bytes] = []
        self.after: dict[int, object] = {}
        self.fault: object = None
        self.reads = 0
        self._current: Identity | None = PLAYER
        self._frame = 0

    def tone(self, seconds: float) -> bytes:
        frames = round(seconds * RATE)
        times = (self._frame + np.arange(frames)) / RATE
        self._frame += frames
        wave = np.sin(2 * np.pi * 440.0 * times)
        channels = [self._channel(wave, level) for level in self.levels]
        return np.column_stack(channels).astype("<i2").tobytes()

    def _channel(self, wave: np.ndarray, level_db: float) -> np.ndarray:
        signal = wave * amplitude(level_db)
        if self.flat_db is not None:
            top = amplitude(self.flat_db)
            signal = np.clip(signal, -top, top)
        signal = signal * 10 ** (self.mixer.db / 20)
        return np.clip(np.round(signal), -FULL_SCALE, FULL_SCALE - 1)

    def read(self, timeout_s: float) -> bytes:
        if timeout_s:
            self.reads += 1
            self.fault = self.after.get(self.reads, self.fault)
        if isinstance(self.fault, Exception):
            raise self.fault
        if isinstance(self.fault, Identity) or self.fault == "unknown":
            self._current = None if self.fault == "unknown" else self.fault
        if self.waiting:
            return self.waiting.pop(0)
        if self.fault == "endless":
            self.clock.advance(0.01)
            return self.tone(0.01)
        if not timeout_s:
            return b""
        self.clock.advance(timeout_s)
        if self.fault == "stall":
            return b""
        if self.fault == "trickle":
            return self.tone(1 / RATE)
        return self.tone(timeout_s)

    def current_identity(self) -> Identity | None:
        return self._current

    def overruns(self) -> int:
        return 0

    def close(self) -> None:
        raise AssertionError("the stream belongs to the caller")


class Bench:
    def __init__(self, mixer: FakeMixer | None = None, **levels: float) -> None:
        self.clock = FakeClock()
        self.mixer = mixer or FakeMixer()
        self.stream = GainStream(self.mixer, self.clock, **levels)

    def run(self, **options: object) -> CalibrationResult:
        defaults = {"limits": LIMITS, "window_s": WINDOW_S, "now": self.clock}
        return calibrate(self.stream, self.mixer, **(defaults | options))

    def sets(self) -> list[float]:
        return [call[2] for call in self.mixer.calls if call[0] == "set_db"]


def in_target(peak: float) -> bool:
    return LIMITS.target_low_db <= peak <= LIMITS.target_high_db


def only_problem(result: CalibrationResult) -> str:
    assert not result.ok
    assert len(result.problems) == 1, result.problems
    return result.problems[0]


def play(bench: Bench, levels: tuple[float, float], during: Container[int]) -> None:
    """Play the channels at ``levels`` during the given timed reads of 0.25 s."""
    tone = bench.stream.tone
    usual = bench.stream.levels

    def played(seconds: float) -> bytes:
        bench.stream.levels = levels if bench.stream.reads in during else usual
        return tone(seconds)

    bench.stream.tone = played


def test_lowers_gain_into_target():
    bench = Bench(left_db=-2.0)
    result = bench.run()
    assert result.ok and result.problems == ()
    assert result.gain_db == pytest.approx(-5.5, abs=0.05)
    assert result.peak_db == pytest.approx(-7.5, abs=0.05)
    assert len(bench.sets()) == 1


def test_raises_gain_into_target():
    bench = Bench(left_db=-16.0)
    result = bench.run()
    assert result.ok
    assert result.gain_db == pytest.approx(8.5, abs=0.05)
    assert result.gain_db == bench.mixer.db


@pytest.mark.parametrize("level", [4.0, 0.5, -5.8, -9.2, -18.0])
def test_final_peak_between_minus_9_and_minus_6(level):
    result = Bench(left_db=level).run()
    assert result.ok, result.problems
    assert in_target(result.peak_db)
    assert result.peak_db == pytest.approx(level + result.gain_db, abs=0.1)


@pytest.mark.parametrize("level", [-6.2, -7.5, -8.8])
def test_a_level_already_in_target_leaves_the_volume_alone(level):
    bench = Bench(left_db=level)
    result = bench.run()
    assert result.ok and result.gain_db == 0.0
    assert bench.sets() == []


def test_full_scale_audio_lowers_the_volume_in_3_db_steps():
    bench = Bench(left_db=4.0)
    assert bench.run().ok
    assert bench.sets()[:2] == [-3.0, -6.0]


def test_channel_levels_are_reported():
    result = Bench(left_db=-7.5, right_db=-19.5).run()
    sine_rms = -20 * math.log10(math.sqrt(2))
    assert result.channel_rms_db == pytest.approx(
        (-7.5 + sine_rms, -19.5 + sine_rms), abs=0.1
    )


def test_too_quiet_at_max_gain_fails():
    bench = Bench(left_db=-30.0)
    result = bench.run()
    problem = only_problem(result)
    assert "below the target" in problem and "cannot be moved further" in problem
    assert result.gain_db == 12.0
    assert result.peak_db == pytest.approx(-18.0, abs=0.1)
    assert bench.sets() == [12.0]


def test_too_loud_at_min_gain_fails():
    bench = Bench(left_db=8.0, flat_db=None)
    result = bench.run()
    assert "cannot be moved further" in only_problem(result)
    assert result.gain_db == -12.0


def test_clipping_before_volume_control_fails():
    # Flat tops at +2 dB before the volume control: still -10 dBFS at the minimum.
    bench = Bench(left_db=8.0, flat_db=2.0)
    result = bench.run()
    problem = only_problem(result)
    assert "clipping" in problem and "before the volume control" in problem
    assert result.gain_db == -12.0
    assert result.peak_db < 0
    assert bench.sets() == [-3.0, -6.0, -9.0, -12.0]


def test_flat_tops_in_target_are_not_accepted():
    bench = Bench(left_db=4.0, flat_db=-7.5)
    result = bench.run()
    assert not result.ok
    assert any("before the volume control" in text for text in result.problems)


def test_rounds_running_out_leaves_the_last_measured_volume():
    bench = Bench(left_db=8.0, flat_db=2.0)
    result = bench.run(max_rounds=2)
    problem = only_problem(result)
    assert "no round is left of 2" in problem and "clipping" in problem
    assert bench.sets() == [-3.0]  # no change that nothing would measure
    assert result.gain_db == -3.0


def test_running_out_of_rounds_without_clipping_does_not_blame_it():
    bench = Bench(left_db=-16.0)
    problem = only_problem(bench.run(max_rounds=1))
    assert "below the target" in problem and "no round is left of 1" in problem
    assert "clip" not in problem and bench.sets() == []


def test_a_single_full_scale_sample_lowers_the_volume():
    bench = Bench(left_db=-7.5)
    tone = bench.stream.tone

    def spiked(seconds: float) -> bytes:
        pcm = np.frombuffer(tone(seconds), "<i2").copy()
        if bench.stream.reads == 1:
            pcm[101] = FULL_SCALE - 1
        return pcm.tobytes()

    bench.stream.tone = spiked
    result = bench.run()
    assert result.ok, result.problems
    assert bench.sets()[0] == -3.0


@pytest.mark.parametrize("right", [SILENT, -85.0])
def test_dead_channel_fails(right):
    result = Bench(left_db=-10.0, right_db=right).run()
    assert only_problem(result) == "no signal on the right channel"
    assert in_target(result.peak_db)  # the volume is still set for the other one


def test_dead_left_channel_is_named():
    result = Bench(left_db=SILENT, right_db=-10.0).run()
    assert only_problem(result) == "no signal on the left channel"


def test_a_failed_level_also_reports_the_dead_channel():
    result = Bench(left_db=-30.0, right_db=SILENT).run()
    assert not result.ok and len(result.problems) == 2
    assert result.problems[1] == "no signal on the right channel"


@pytest.mark.parametrize("right", [SILENT, -85.0])
def test_a_channel_that_drops_out_part_way_fails(right):
    bench = Bench(left_db=-7.5)
    play(bench, (-7.5, right), during=range(2, 5))  # live 0.25 s, dead 0.75 s
    limits = dataclasses.replace(LIMITS, dead_s=0.5)
    result = bench.run(limits=limits, window_s=1.0)
    assert only_problem(result) == "no signal on the right channel"


def test_a_dropout_shorter_than_dead_s_passes():
    bench = Bench(left_db=-7.5)
    play(bench, (-7.5, SILENT), during=[4])
    limits = dataclasses.replace(LIMITS, dead_s=0.5)
    result = bench.run(limits=limits, window_s=1.0)
    assert result.ok, result.problems


def test_a_channel_lost_twice_in_a_window_is_reported_once():
    bench = Bench(left_db=-7.5)
    play(bench, (-7.5, SILENT), during=[1, 3])
    limits = dataclasses.replace(LIMITS, dead_s=0.25)
    result = bench.run(limits=limits, window_s=1.0)
    assert only_problem(result) == "no signal on the right channel"


def test_a_short_window_needs_the_channel_dead_all_through():
    bench = Bench(left_db=-7.5)
    play(bench, (-7.5, SILENT), during=[2])
    result = bench.run()
    assert result.ok, result.problems


def test_a_window_ending_part_way_through_a_block_finds_a_dead_channel():
    result = Bench(left_db=-7.5, right_db=SILENT).run(window_s=0.6)
    assert only_problem(result) == "no signal on the right channel"


def no_audio(result: CalibrationResult) -> bool:
    return not result.ok and result.problems[0].startswith("no audio was heard")


@pytest.mark.parametrize("level", [SILENT, -85.0])
def test_hearing_nothing_fails_and_puts_the_volume_back(level):
    bench = Bench(left_db=level)
    result = bench.run()
    assert no_audio(result) and len(result.problems) == 1, result.problems
    assert bench.sets() == [12.0, 0.0]  # raised while listening, then restored
    assert result.gain_db == bench.mixer.db == 0.0


def test_exact_silence_is_reported_with_finite_levels():
    result = Bench(left_db=SILENT).run()
    assert result.peak_db == -120.0 and result.channel_rms_db == (-120.0, -120.0)


def test_the_volume_put_back_is_the_one_found_at_the_start():
    bench = Bench(left_db=SILENT)
    bench.mixer.db = 3.0
    result = bench.run()
    assert no_audio(result)
    assert bench.sets() == [12.0, 3.0] and result.gain_db == 3.0


def test_the_volume_put_back_is_reported_as_read_back():
    bench = Bench(FakeMixer(offset_db=0.5), left_db=SILENT)
    result = bench.run()
    assert no_audio(result) and len(result.problems) == 1, result.problems
    assert bench.sets()[-1] == 0.5
    assert result.gain_db == 1.0


def test_hearing_nothing_without_a_change_sets_nothing():
    bench = Bench(left_db=SILENT)
    result = bench.run(max_rounds=1)
    assert no_audio(result) and bench.sets() == []


def test_audio_that_stops_puts_the_volume_back_to_the_start():
    bench = Bench(left_db=-16.0)
    play(bench, (SILENT, SILENT), during=range(3, 100))
    result = bench.run()
    assert no_audio(result)
    assert bench.sets() == pytest.approx([8.5, 12.0, 0.0], abs=0.05)
    assert result.gain_db == 0.0


def test_audio_that_starts_after_a_silent_round_is_calibrated():
    bench = Bench(left_db=-16.0)
    play(bench, (SILENT, SILENT), during=[1, 2])
    result = bench.run()
    assert result.ok, result.problems
    assert bench.sets() == pytest.approx([12.0, 8.5], abs=0.05)


def test_a_click_in_silence_is_not_a_level():
    bench = Bench(left_db=SILENT)
    tone = bench.stream.tone

    def clicking(seconds: float) -> bytes:
        pcm = np.frombuffer(tone(seconds), "<i2").copy()
        if bench.stream.reads == 1:
            pcm[100] = round(amplitude(-8.5))
        return pcm.tobytes()

    bench.stream.tone = clicking
    result = bench.run(window_s=1.5)
    assert in_target(result.peak_db)
    assert no_audio(result) and bench.sets() == []


def test_a_fault_after_a_silent_window_also_puts_the_volume_back():
    bench = Bench(left_db=SILENT)
    bench.stream.after[3] = StreamLost("it was unplugged")
    result = bench.run()
    assert no_audio(result) and len(result.problems) == 2, result.problems
    assert "it was unplugged" in result.problems[1]
    assert bench.sets() == [12.0, 0.0] and result.gain_db == 0.0


class SecondSetFails(FakeMixer):
    """Takes one change, then raises ``failure``, or ignores the rest."""

    def __init__(self, failure: Exception | None) -> None:
        super().__init__()
        self.failure = failure

    def set_db(self, identity: Identity, db: float) -> None:
        if not any(call[0] == "set_db" for call in self.calls):
            super().set_db(identity, db)
            return
        self._call("set_db", identity, db)
        if self.failure:
            raise self.failure


@pytest.mark.parametrize(
    ("failure", "words"),
    [
        (OSError("mixer gone"), "could not be put back to 0.0 dB: mixer gone"),
        (None, "reads back as 12.0 dB, not 0.0 dB"),
    ],
)
def test_a_volume_that_cannot_be_put_back_is_reported(failure, words):
    bench = Bench(SecondSetFails(failure), left_db=SILENT)
    result = bench.run()
    assert no_audio(result) and len(result.problems) == 2, result.problems
    assert words in result.problems[1]
    assert result.gain_db == 12.0


class FlakyMixer(FakeMixer):
    """Raises on the numbered calls of get_db and set_db, once a set is made.

    ``gets`` counts the reads after the first set. ``sets`` numbers the sets,
    each of which changes the volume before it raises.
    """

    def __init__(self, gets: Container[int] = (), sets: Container[int] = ()) -> None:
        super().__init__()
        self.bad_gets, self.bad_sets = gets, sets
        self.set_count = self.get_count = 0

    def get_db(self, identity: Identity) -> float:
        found = super().get_db(identity)
        if self.set_count:
            self.get_count += 1
            if self.get_count in self.bad_gets:
                raise OSError("read failed")
        return found

    def set_db(self, identity: Identity, db: float) -> None:
        super().set_db(identity, db)
        self.set_count += 1
        if self.set_count in self.bad_sets:
            raise OSError("set failed")


@pytest.mark.parametrize(
    "faults",
    [
        {"gets": [1]},  # the read-back of the first change
        {"sets": [1]},  # the first change, after it was made
        {"gets": [1, 2]},  # and the read before putting the volume back
        {"gets": [1, 3]},  # and the read-back of putting it back
        {"sets": [1, 2]},  # both changes, each after it was made
    ],
)
def test_a_change_that_raised_is_still_put_back(faults):
    bench = Bench(FlakyMixer(**faults), left_db=SILENT)
    result = bench.run()
    assert no_audio(result) and len(result.problems) == 2, result.problems
    assert "could not finish" in result.problems[1]
    assert bench.sets() == [12.0, 0.0]
    assert result.gain_db == bench.mixer.db == 0.0


@pytest.mark.parametrize(
    ("bad_gets", "stream_lost"),
    [
        (range(3, 100), True),  # the first change was read back
        ([1, *range(3, 100)], False),  # only the read before putting it back works
    ],
)
def test_a_volume_put_back_but_never_read_again_is_reported(bad_gets, stream_lost):
    bench = Bench(FlakyMixer(gets=bad_gets), left_db=SILENT)
    if stream_lost:
        bench.stream.after[3] = StreamLost("it was unplugged")
    result = bench.run()
    assert no_audio(result) and len(result.problems) == 3, result.problems
    assert "could not be put back to 0.0 dB: read failed" in result.problems[2]
    assert bench.sets() == [12.0, 0.0]
    assert result.gain_db == 12.0  # the last volume that could be read


def test_quiet_healthy_channel_passes():
    result = Bench(left_db=-10.0, right_db=-25.0).run()
    assert result.ok and result.problems == ()


@pytest.mark.parametrize("moved_to", [OTHER, "unknown"])
def test_moved_stream_aborts_without_more_gain_changes(moved_to):
    bench = Bench(left_db=-16.0)
    bench.stream.after[4] = moved_to  # during the window after the first change
    result = bench.run()
    assert "moved" in only_problem(result)
    assert len(bench.sets()) == 1
    assert bench.stream.reads == 4


def test_a_stream_moved_from_the_start_changes_nothing():
    bench = Bench(left_db=-16.0)
    bench.stream.after[1] = OTHER
    assert "moved" in only_problem(bench.run())
    assert bench.sets() == []


def test_moved_audio_that_was_waiting_aborts():
    bench = Bench(left_db=-16.0)
    bench.stream._current = OTHER
    bench.stream.waiting = [bench.stream.tone(0.1)]
    assert "moved" in only_problem(bench.run())
    assert bench.sets() == []


def test_gain_that_does_not_read_back_fails():
    bench = Bench(FakeMixer(offset_db=2.0), left_db=-18.0)
    result = bench.run()
    assert "reads back" in only_problem(result)
    assert len(bench.sets()) == 1
    assert result.gain_db == bench.sets()[0] + 2.0


def test_a_coarse_read_back_is_recorded_as_the_gain():
    bench = Bench(FakeMixer(offset_db=0.5), left_db=-16.0)
    result = bench.run()
    assert result.ok, result.problems
    assert result.gain_db == bench.mixer.db + 0.5
    assert result.gain_db != bench.sets()[-1]


class StuckMixer(FakeMixer):
    """Reads back the given values in turn, whatever was set."""

    def __init__(self, *readings: float) -> None:
        super().__init__()
        self.readings = list(readings)

    def get_db(self, identity: Identity) -> float:
        self._call("get_db", identity)
        return self.readings.pop(0) if len(self.readings) > 1 else self.readings[0]


def test_a_volume_that_stops_short_of_its_range_cannot_be_moved():
    # Wanted 12 dB; the control stays at 11.5, which is within the tolerance.
    bench = Bench(StuckMixer(11.5), left_db=-30.0)
    result = bench.run()
    assert "cannot be moved further" in only_problem(result)
    assert result.gain_db == 11.5 and len(bench.sets()) == 1


def test_a_volume_changed_during_a_window_fails():
    bench = Bench(StuckMixer(0.0, 6.0), left_db=-7.5)
    result = bench.run()
    assert "changed during" in only_problem(result)
    assert result.gain_db == 6.0 and bench.sets() == []


@pytest.mark.parametrize("reading", [math.nan, math.inf])
def test_a_volume_that_reads_as_no_number_fails(reading):
    bench = Bench(StuckMixer(0.0, 0.0, reading), left_db=-16.0)
    result = bench.run()
    assert "cannot be read" in only_problem(result)
    assert result.gain_db == 0.0


def test_audio_waiting_from_before_a_change_is_not_measured():
    bench = Bench(left_db=-16.0)
    loud = np.full((RATE, 2), FULL_SCALE - 1, dtype="<i2").tobytes()
    bench.stream.waiting = [loud]

    class QueuingMixer(FakeMixer):
        def set_db(self, identity: Identity, db: float) -> None:
            super().set_db(identity, db)
            bench.stream.waiting = [loud, loud]

    bench.mixer = bench.stream.mixer = QueuingMixer()
    result = bench.run()
    assert result.ok, result.problems
    assert len(bench.sets()) == 1 and bench.stream.waiting == []


def test_the_first_half_second_after_a_change_is_not_measured():
    bench = Bench(left_db=-16.0)
    tone = bench.stream.tone

    def settling(seconds: float) -> bytes:
        pcm = tone(seconds)
        if bench.stream.reads in (3, 4):  # the 0.5 s after the change
            return np.full_like(np.frombuffer(pcm, "<i2"), FULL_SCALE - 1).tobytes()
        return pcm

    bench.stream.tone = settling
    result = bench.run()
    assert result.ok and len(bench.sets()) == 1
    assert bench.stream.reads == 6  # measured, discarded, measured


@pytest.mark.parametrize(
    ("fault", "words"),
    [
        ("stall", "no audio"),
        ("trickle", "too slowly"),
        (StreamLost("it was unplugged"), "it was unplugged"),
        (SourceError("it broke"), "it broke"),
        (OSError("read failed"), "read failed"),
    ],
)
@pytest.mark.parametrize("at_read", [1, 4])
def test_a_failing_stream_gives_a_failed_result(fault, words, at_read):
    bench = Bench(left_db=-16.0)
    bench.stream.after[at_read] = fault
    result = bench.run()
    assert words in only_problem(result)
    assert len(bench.sets()) == (0 if at_read == 1 else 1)
    assert bench.clock() < LIMITS.stall_s + 5


def test_audio_that_never_stops_waiting_fails():
    bench = Bench(left_db=-16.0)
    bench.stream.fault = "endless"
    assert "kept arriving" in only_problem(bench.run())
    assert bench.sets() == [] and bench.stream.reads == 0
    assert bench.clock() < 2


def test_a_short_pause_in_the_audio_is_not_a_stall():
    bench = Bench(left_db=-7.5)
    bench.stream.after = {2: "stall", 20: None}
    assert bench.run().ok


@pytest.mark.parametrize(
    "error", [StreamLost("the mixer is gone"), SourceError("no"), OSError("no")]
)
def test_a_failing_mixer_gives_a_failed_result(error):
    bench = Bench(FakeMixer(error=error), left_db=-16.0)
    result = bench.run()
    assert str(error) in only_problem(result)
    # Nothing was read from the mixer or measured.
    assert (result.gain_db, result.peak_db) == (0.0, -120.0)
    assert bench.stream.reads == 0


@pytest.mark.parametrize(
    "options", [{"window_s": 0.0}, {"window_s": 0.2}, {"max_rounds": 0}]
)
def test_a_calibration_that_could_measure_nothing_is_refused(options):
    bench = Bench()
    with pytest.raises(ValueError):
        bench.run(**options)
    assert bench.mixer.calls == []


@pytest.mark.parametrize("level", [-16.0, -30.0])
def test_the_result_is_saved_whole_with_a_take(tmp_path, level):
    result = Bench(left_db=level).run()
    take_dir = create_take_dir(make_tape(tmp_path), 1)
    saved = dataclasses.asdict(result)
    save_take(take_dir, TakeRecord(1, "recorded", "recording", calibration=saved))
    loaded = load_take(take_dir).calibration
    assert loaded["gain_db"] == result.gain_db
    assert tuple(loaded["problems"]) == result.problems
    assert tuple(loaded["channel_rms_db"]) == result.channel_rms_db
    assert all(type(value) is float for value in result.channel_rms_db)
    assert type(result.gain_db) is float and type(result.peak_db) is float


def test_the_result_is_frozen():
    result = Bench(left_db=-7.5).run()
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.ok = False
