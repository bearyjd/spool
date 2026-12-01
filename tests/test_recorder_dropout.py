"""Lost audio: late audio must not alert, and real loss must.

A slow pass is time spent outside ``read``; the audio captured meanwhile then
arrives at once (``Late``). Time in which reads come back empty is a ``Stall``.
A caught-up backend may return one period at a time (``periods``).
"""

import pytest
from fakes import Audio, FakeClock, Late, Lost, Stall, harness, tone

from spool.limits import RATE, Limits

HALF = tone(-12, 0.5)


def kinds(notices):
    return [notice.kind for notice in notices]


def slow_passes(clock, delays, every=0.0):
    """A ``show`` that holds the loop up once for each audio time in ``delays``.

    Every other pass is held up for ``every``.
    """
    waiting = dict(delays)

    def show(seconds, peak):
        clock.advance(waiting.pop(seconds, every))

    return show


def periods(seconds, pass_s):
    """Caught-up reads that each return one 21 ms period as soon as it is there.

    A read waits only for what the pass before it, ``pass_s`` long, left of the
    period.
    """
    period = Late(tone(-12, 0.021), read_s=0.021 - pass_s)
    return [period] * round(seconds / 0.021)


@pytest.mark.parametrize("delay", [2.5, 8.0])
def test_audio_delayed_beyond_the_jitter_is_not_a_dropout(tmp_path, delay):
    script = [Audio(HALF), Stall(delay), Late(tone(-12, delay)), Audio(tone(-12, 2.0))]
    record, notices, _ = harness(tmp_path, script, limits=Limits())
    assert notices == [] and record.flags == ()
    assert record.segments[0].frames == round((2.5 + delay) * RATE)


def test_a_slow_pass_during_the_catching_up_is_not_a_dropout(tmp_path):
    clock = FakeClock()
    script = [Audio(HALF), Late(tone(-12, 4.0)), Audio(HALF)]
    # The second delay falls after the first late read, with most still waiting.
    show = slow_passes(clock, {0.5: 4.0, 0.75: 1.5})
    record, notices, _ = harness(
        tmp_path, script, clock=clock, show=show, limits=Limits()
    )
    assert notices == [] and record.flags == ()


@pytest.mark.parametrize(
    "backlog",
    [[], [Late(tone(-12, 0.25))], [Late(tone(-12, 0.25)), Lost()]],
    ids=["stop at once", "stop while catching up", "fault while catching up"],
)
def test_an_end_right_after_a_slow_pass_is_not_a_dropout(tmp_path, backlog):
    clock = FakeClock()
    show = slow_passes(clock, {0.5: 2.8})
    limits = Limits(reconnect_s=2.0)
    record, notices, _ = harness(
        tmp_path, [Audio(HALF), *backlog], clock=clock, show=show, limits=limits
    )
    assert "dropout" not in kinds(notices) and "possible_dropout" not in record.flags


@pytest.mark.parametrize("fault", [[], [Lost()]], ids=["stop", "fault"])
@pytest.mark.parametrize(
    ("every", "read_s"), [(0.001, 0.0), (0.0, 0.001)], ids=["pass", "read"]
)
def test_an_end_while_catching_up_takes_time_is_not_a_dropout(
    tmp_path, fault, every, read_s
):
    # Two reads of the waiting audio, neither of them instant.
    clock = FakeClock()
    show = slow_passes(clock, {0.5: 2.8}, every)
    script = [Audio(HALF), Late(tone(-12, 0.5), read_s), *fault]
    record, notices, _ = harness(
        tmp_path,
        script,
        clock=clock,
        show=show,
        limits=Limits(reconnect_s=2.0),
    )
    assert "dropout" not in kinds(notices) and "possible_dropout" not in record.flags


def test_a_backlog_read_between_busy_passes_is_not_a_dropout(tmp_path):
    clock = FakeClock()
    # 4 s are waiting after the long pass, and 0.15 s more after each later one:
    # longer than half a read, so only the read itself shows the audio was queued.
    show = slow_passes(clock, {0.5: 4.0}, every=0.15)
    script = [Audio(HALF), Late(tone(-12, 9.75)), Audio(tone(-12, 1.0))]
    record, notices, _ = harness(
        tmp_path, script, clock=clock, show=show, limits=Limits()
    )
    assert notices == [] and record.flags == ()


def test_a_loss_is_reported_when_busy_passes_shorten_the_reads(tmp_path):
    clock = FakeClock()
    show = slow_passes(clock, {}, every=0.1)
    # Caught up again, each read waits only for what the pass did not cover.
    script = [Audio(HALF), Stall(3.0), Late(tone(-12, 4.0), read_s=0.15)]
    record, notices, _ = harness(
        tmp_path, script, clock=clock, show=show, limits=Limits()
    )
    assert kinds(notices) == ["dropout"] and record.flags == ("possible_dropout",)


@pytest.mark.parametrize("fault", [[], [Lost()]], ids=["stop", "fault"])
@pytest.mark.parametrize("after_s", [0.2, 4.0])
@pytest.mark.parametrize("pass_s", [0.005, 0.015, 0.020])
def test_a_loss_is_reported_when_reads_return_each_period(
    tmp_path, pass_s, after_s, fault
):
    clock = FakeClock()
    show = slow_passes(clock, {}, every=pass_s)
    script = [Audio(HALF), Stall(3.0), *periods(after_s, pass_s), *fault]
    record, notices, _ = harness(
        tmp_path,
        script,
        clock=clock,
        show=show,
        limits=Limits(reconnect_s=2.0),
    )
    assert kinds(notices).count("dropout") == 1
    assert "possible_dropout" in record.flags


def test_late_audio_followed_by_period_reads_is_not_a_dropout(tmp_path):
    clock = FakeClock()
    # More than the jitter is still waiting after 1 s of the backlog is read.
    show = slow_passes(clock, {0.5: 5.0}, every=0.015)
    script = [Audio(HALF), Late(tone(-12, 5.0)), *periods(2.0, 0.015)]
    record, notices, _ = harness(
        tmp_path, script, clock=clock, show=show, limits=Limits()
    )
    assert notices == [] and record.flags == ()


def test_a_stop_as_delayed_audio_starts_to_arrive_is_not_a_dropout(tmp_path):
    # The empty reads came before the audio, so they say nothing about the rest.
    script = [Audio(HALF), Stall(2.5), Late(tone(-12, 0.25))]
    record, notices, _ = harness(tmp_path, script, limits=Limits())
    assert notices == [] and record.flags == ("no_programme",)


def test_late_audio_does_not_use_up_the_notice_for_a_later_loss(tmp_path):
    late = [Audio(HALF), Stall(2.5), Late(tone(-12, 2.5)), Audio(tone(-12, 1.0))]
    script = [*late, Stall(3.0), Audio(tone(-12, 2.0))]
    record, notices, _ = harness(tmp_path, script, limits=Limits())
    assert kinds(notices) == ["dropout"] and record.flags == ("possible_dropout",)
    assert notices[0].at_s == 4.25  # with the first audio after the real loss
    assert "3.0 s" in notices[0].message


def test_a_loss_is_reported_while_capture_goes_on(tmp_path):
    clock, at = FakeClock(), []
    script = [Audio(HALF), Stall(3.0), Audio(tone(-12, 4.0))]
    harness(
        tmp_path,
        script,
        clock=clock,
        notify=lambda notice: at.append(clock()),
        limits=Limits(),
    )
    # One second after the audio came back at 3.75 s, not at the end of capture.
    assert at == [pytest.approx(4.75)]


@pytest.mark.parametrize("fault", [[], [Lost()]], ids=["stop", "fault"])
def test_a_loss_shortly_before_the_end_is_reported(tmp_path, fault):
    script = [Audio(HALF), Stall(3.0), Audio(HALF), *fault]
    record, notices, _ = harness(tmp_path, script, limits=Limits(reconnect_s=2.0))
    assert kinds(notices).count("dropout") == 1
    assert "possible_dropout" in record.flags
