"""``spool record`` from the first check to the saved take."""

import errno
import logging
import os
import signal
from dataclasses import replace

import pytest
from fakes import PLAYER
from recording import (
    BACKEND_PROGRAM,
    CALIBRATION,
    PREFLIGHT,
    STOP_AT_READ,
    TAKE,
    Rig,
)
from takes import dead_take, snapshot

from spool import record_cmd
from spool import take as take_module
from spool.audio.base import PlayerBusy, StreamLost
from spool.awake import AwakeError
from spool.lock import RecordingLock, active_take

STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
REPLUGGED = replace(PLAYER, instance="1/9")
OTHER = replace(PLAYER, serial="SN0002")


class Unexpected(Exception):
    """A signal reached the test with nothing of Spool's to catch it."""


def _unexpected(signum, frame):
    raise Unexpected(signum)


@pytest.fixture(autouse=True)
def fallback_handlers():
    """A signal that Spool does not catch must fail the test, not end pytest."""
    before = {number: signal.signal(number, _unexpected) for number in STOP_SIGNALS}
    yield
    for number, handler in before.items():
        signal.signal(number, handler)


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


def signal_self(number):
    os.kill(os.getpid(), number)  # this test process, nothing else


def at_read(rig, stream, reads, action):
    """Do ``action`` at one read of one stream; the take is still stopped."""

    def on_read(number, count):
        if (number, count) == (stream, reads):
            action()
        rig.stop_in_take(number, count)

    rig.player.on_read = on_read


def test_happy_path_creates_complete_take(rig):
    assert rig.record() == 0

    record = rig.take()
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert record.gain_db == 0.0 and record.calibration["ok"] is True
    assert record.flags == () and record.segments[0].frames > 0
    assert (rig.tape / "takes" / "01" / "seg-001.wav").is_file()
    assert all(stream.closed for stream in rig.player.streams)
    assert rig.events == ["awake", "released"]
    said = rig.said()
    assert "take 01: complete (owner)" in said and "peak" in said
    assert "0:00:06" in said


def test_the_owner_is_not_asked_to_rewind(rig):
    rig.record()
    [loud] = rig.prompts  # calibration only: "press play" does not wait
    assert "loud passage" in loud and "whichever side" in loud
    assert "press play (Enter to confirm)" in rig.said()
    assert "no rewind" in rig.said()


def test_the_calibration_stream_is_closed_before_the_take(rig):
    closed = []

    def on_read(number, count):
        if (number, count) == (TAKE, 1):
            closed.extend(stream.closed for stream in rig.player.streams[:TAKE])
        rig.stop_in_take(number, count)

    rig.player.on_read = on_read
    rig.record()
    assert closed == [True, True]


def test_enter_confirms_play(rig):
    polled = []

    def watch_enter():
        return lambda: polled.append(True) or True

    assert rig.record(watch_enter=watch_enter) == 0
    assert polled


def test_calibration_sets_the_volume_the_take_uses(rig):
    rig.player.level_db = -12.0
    assert rig.record() == 0
    assert rig.take().gain_db == pytest.approx(4.5, abs=0.05)


def test_the_cap_follows_the_tape_length(rig, monkeypatch):
    caps = []
    run_take = record_cmd.run_take

    def spy(take_dir, record, identity, cap_s, deps, limits):
        caps.append(cap_s)
        return run_take(take_dir, record, identity, cap_s, deps, limits)

    monkeypatch.setattr(record_cmd, "run_take", spy)
    rig.record()
    assert caps == [105 * 60]


def test_interrupted_previous_take_is_warned(rig):
    folder = dead_take(rig.tape)
    (folder / ".reserve").write_bytes(b"x")
    assert rig.record() == 0
    assert "warning: tape 002 take 01 was interrupted" in rig.said()
    assert rig.take(1).stop_reason == "killed"
    assert not (folder / ".reserve").exists()
    assert rig.take(2).status == "complete"


def test_what_recovery_reports_is_printed(rig):
    folder = dead_take(rig.tape)
    (folder / "seg-001.wav").unlink()
    rig.record()
    assert "warning: tape 002 take 01: seg-001.wav is missing" in rig.said()


def test_busy_player_leaves_mixer_untouched(rig):
    rig.player.open_errors[PREFLIGHT] = PlayerBusy("held elsewhere")
    assert rig.record() == 1
    assert rig.mixer.calls == [] and rig.takes() == []
    assert "in use by another program" in rig.said()
    assert rig.events == ["awake", "released"] and rig.prompts == []


def test_player_busy_at_calibration_leaves_mixer_untouched(rig):
    rig.player.open_errors[CALIBRATION] = PlayerBusy("held elsewhere")
    assert rig.record() == 1
    assert rig.mixer.calls == [] and rig.takes() == []
    assert "the player is in use by another program: held elsewhere" in rig.said()


def test_another_player_at_calibration_is_refused(rig):
    other = type(PLAYER)("ffff:0002", "SN0002", "1/5")

    def swap(prompt):
        rig.player.identity = other

    rig.on_ask = swap
    assert rig.record() == 1
    assert rig.mixer.calls == [] and rig.takes() == []
    assert "not from the expected player" in rig.said()
    assert rig.player.streams[CALIBRATION].closed


def test_refuses_while_another_recording_holds_lock(rig):
    with RecordingLock.acquire(rig.library):
        assert rig.record() == 1
    assert "a recording or an import is using the library" in rig.said()
    assert rig.events == [] and rig.mixer.calls == [] and rig.takes() == []


def test_the_lock_is_held_while_recording_and_released_after(rig):
    held = []

    def look():
        held.append(active_take(rig.library))

    at_read(rig, TAKE, 2, look)
    rig.record()
    assert held == [("002", 1)]
    with RecordingLock.acquire(rig.library):
        pass


@pytest.mark.parametrize(
    "missing", [BACKEND_PROGRAM, "notify-send", "systemd-inhibit"]
)
def test_missing_tool_does_not_record(rig, missing):
    which = rig.which
    code = rig.record(which=lambda name: None if name == missing else which(name))
    assert code == 1
    assert f"the program {missing} was not found" in rig.said()
    assert rig.mixer.calls == [] and rig.takes() == [] and rig.prompts == []


def test_awake_failure_does_not_record(rig):
    def refuse():
        raise AwakeError("the sleep inhibitor ended at once")

    assert rig.record(keep_awake=refuse) == 1
    assert "sleep inhibitor ended at once" in rig.said()
    assert rig.player.streams == [] and rig.takes() == []


def test_every_program_is_checked_once(rig):
    rig.record()
    assert rig.looked_for == [
        BACKEND_PROGRAM,
        "notify-send",
        "canberra-gtk-play",
        "systemd-inhibit",
    ]
    assert rig.host_checks == []


def test_in_a_container_the_host_programs_are_checked(rig):
    assert rig.record(in_container=True) == 0
    assert rig.looked_for == [BACKEND_PROGRAM, "distrobox-host-exec"]
    assert [argv[-1] for argv in rig.host_checks] == [
        "notify-send",
        "canberra-gtk-play",
        "systemd-inhibit",
    ]


def test_too_little_disk_for_the_longest_take_is_refused(rig):
    needed = (900 + 105 * 60) * 192_000 + 2**30
    assert rig.record(free_bytes=lambda path: needed - 1) == 1
    assert "not enough disk space" in rig.said() and rig.takes() == []


def short_of_space_at(short):
    """``free_bytes`` with no room on the filesystem of the folder ``short``."""
    return lambda path: 0 if path.resolve() == short.resolve() else 2**40


def test_the_space_checked_is_that_of_a_linked_takes_folder(rig, tmp_path):
    elsewhere = tmp_path / "other-disk"
    elsewhere.mkdir()
    (rig.tape / "takes").rmdir()
    (rig.tape / "takes").symlink_to(elsewhere)
    assert rig.record(free_bytes=short_of_space_at(elsewhere)) == 1
    assert "not enough disk space" in rig.said() and list(elsewhere.iterdir()) == []
    assert rig.mixer.calls == []


def test_the_space_checked_is_that_of_a_linked_tape_without_takes(rig, tmp_path):
    elsewhere = tmp_path / "other-disk"
    (rig.tape / "takes").rmdir()
    rig.tape.rename(elsewhere)
    rig.tape.symlink_to(elsewhere)
    assert rig.record(free_bytes=short_of_space_at(elsewhere)) == 1
    assert "not enough disk space" in rig.said()
    assert not (elsewhere / "takes").exists()


def test_a_full_library_does_not_refuse_a_take_written_elsewhere(rig, tmp_path):
    elsewhere = tmp_path / "other-disk"
    elsewhere.mkdir()
    (rig.tape / "takes").rmdir()
    (rig.tape / "takes").symlink_to(elsewhere)
    assert rig.record(free_bytes=short_of_space_at(rig.library)) == 0
    assert rig.take().status == "complete"


@pytest.mark.parametrize("number", ["003", "2"])
def test_unknown_tape_is_refused(rig, number):
    assert rig.record(number) == 1
    assert "error:" in rig.said()
    assert rig.events == [] and not (rig.library / number).exists()


def test_a_folder_that_is_not_a_tape_is_left_alone(rig):
    (rig.library / "003").mkdir()
    before = snapshot(rig.library)
    assert rig.record("003") == 1
    assert "spool new 003" in rig.said()
    assert snapshot(rig.library) == before


def test_a_library_that_does_not_exist_is_not_created(tmp_path):
    rig = Rig(tmp_path)
    rig.library = tmp_path / "elsewhere"
    assert rig.record() == 1
    assert not rig.library.exists()


def test_a_damaged_card_is_refused(rig):
    (rig.tape / "card.toml").write_text("number = ")
    assert rig.record() == 1
    assert "card.toml" in rig.said() and rig.events == []


def test_a_card_that_is_a_fifo_is_refused_without_waiting(rig, deadline):
    (rig.tape / "card.toml").unlink()
    os.mkfifo(rig.tape / "card.toml")
    assert rig.record() == 1
    assert "card.toml is not a regular file" in rig.said() and rig.events == []


def test_an_earlier_record_that_is_a_fifo_is_not_waited_for(rig, deadline):
    (rig.tape / "takes" / "01").mkdir()
    os.mkfifo(rig.tape / "takes" / "01" / "take.json")
    assert rig.record() == 0
    assert "take.json is not a regular file" in rig.said()
    assert rig.take(2).status == "complete"


# Calibration and override


@pytest.mark.parametrize("answer", ["", "yes", "Override it"])
def test_failed_calibration_without_override_creates_no_take(rig, answer):
    rig.player.level_db = -40.0
    rig.answers = ["", answer]
    assert rig.record() == 1
    assert rig.takes() == [] and not (rig.tape / "logs").exists()
    assert "calibration failed" in rig.said()
    assert "cannot be moved further" in rig.said()
    assert "override" in rig.prompts[1]


def test_override_is_saved_and_flagged(rig):
    rig.player.level_db = -40.0
    rig.answers = ["", " override "]

    def turn(prompt):
        if "override" in prompt:
            rig.mixer.db = 3.0  # the volume now, not the calibration's

    rig.on_ask = turn
    assert rig.record() == 0
    record = rig.take()
    assert "calibration_override" in record.flags
    assert record.calibration["ok"] is False and record.calibration["problems"]
    assert record.calibration["gain_db"] == 12.0
    assert record.gain_db == 3.0


def at_override(rig, action):
    """Do ``action`` as the owner is asked to override; note the mixer calls made."""
    before: list[int] = []

    def act(prompt):
        if "override" in prompt:
            action()
            before.append(len(rig.mixer.calls))

    rig.player.level_db = -40.0
    rig.answers = ["", "override"]
    rig.on_ask = act
    return lambda: rig.mixer.calls[before[0] :]


def assert_nothing_recorded(rig, why):
    assert rig.record() == 1
    assert rig.takes() == [] and not (rig.tape / "logs").exists()
    said = rig.said()
    assert "error: the input volume cannot be read" in said
    assert why in said and "nothing was recorded" in said


@pytest.mark.parametrize(
    "error", [StreamLost("gone"), OSError("no mixer"), None], ids=["lost", "os", "nan"]
)
def test_override_with_an_unreadable_volume_records_nothing(rig, error):
    def break_mixer():
        rig.mixer.error = error
        rig.mixer.offset_db = float("nan") if error is None else 0.0

    calls = at_override(rig, break_mixer)
    assert_nothing_recorded(rig, "its volume still cannot be read")
    assert [call[0] for call in calls()] == ["get_db", "get_db"]


def plug_in(rig, identity):
    """Replace the attached player; the mixer refuses any instance but this one."""
    rig.mixer.player = rig.player
    rig.player.identity = identity


def test_override_goes_on_with_the_same_player_plugged_in_again(rig, monkeypatch):
    def replug():
        plug_in(rig, REPLUGGED)
        rig.mixer.db = 3.0

    calls = at_override(rig, replug)
    taken, run_take = [], record_cmd.run_take

    def spy(*args):
        taken.append(args[2])
        return run_take(*args)

    monkeypatch.setattr(record_cmd, "run_take", spy)
    assert rig.record() == 0
    record = rig.take()
    assert record.gain_db == 3.0 and "calibration_override" in record.flags
    assert taken == [REPLUGGED]
    assert calls()[:2] == [("get_db", PLAYER), ("get_db", REPLUGGED)]
    assert {call[1] for call in calls()[1:]} == {REPLUGGED}


def test_override_with_a_readable_volume_does_not_look_for_the_player_again(rig):
    def fail():
        raise AssertionError("the player was looked for again")

    calls = at_override(rig, lambda: setattr(rig.player, "find", fail))
    assert rig.record() == 0
    assert [call[0] for call in calls()[:2]] == ["get_db", "set_db"]


def test_override_never_touches_another_player(rig):
    calls = at_override(rig, lambda: plug_in(rig, OTHER))
    assert_nothing_recorded(rig, "a different player was found")
    assert calls() == [("get_db", PLAYER)]


def look_fails(rig, error):
    """The volume cannot be read, and looking for the player gives ``error``."""

    def find():
        if error is not None:
            raise error

    def lose():
        rig.mixer.error = StreamLost("gone")
        rig.player.find = find

    return at_override(rig, lose)


def test_override_records_nothing_if_the_player_is_absent(rig):
    calls = look_fails(rig, None)
    assert_nothing_recorded(rig, "the player was not found")
    assert [call[0] for call in calls()] == ["get_db"]


@pytest.mark.parametrize(
    "error", [StreamLost("no list"), OSError("no list")], ids=["lost", "os"]
)
def test_override_records_nothing_if_the_player_cannot_be_looked_for(rig, error):
    calls = look_fails(rig, error)
    assert_nothing_recorded(rig, "the player could not be looked for: no list")
    assert [call[0] for call in calls()] == ["get_db"]


def test_override_with_a_readable_volume_gives_no_volume_warning(rig):
    rig.player.level_db = -40.0
    rig.answers = ["", "override"]
    assert rig.record() == 0
    assert "neither set nor watched" not in rig.said()


def cancel_in_calibration(rig, action):
    """Quiet audio raises the volume; ``action`` comes after the first change."""
    rig.player.level_db = -90.0
    seen = []

    def at(number, count):
        if number == CALIBRATION and rig.mixer.db > 0 and not seen:
            seen.append(rig.mixer.db)
            action()

    rig.player.on_read = at
    return seen


@pytest.mark.parametrize("number", STOP_SIGNALS)
def test_signal_during_calibration_cancels_and_restores_the_volume(rig, number):
    rig.mixer.db = -2.0
    raised = cancel_in_calibration(rig, lambda: signal_self(number))
    assert rig.record() == 130
    assert raised == [12.0] and rig.mixer.db == -2.0
    assert rig.takes() == [] and "cancelled" in rig.said()
    assert rig.player.streams[CALIBRATION].closed
    assert rig.events == ["awake", "released"]


def test_unexpected_error_during_calibration_restores_the_volume(rig):
    def fail():
        raise RuntimeError("a bug")

    cancel_in_calibration(rig, fail)
    with pytest.raises(RuntimeError, match="a bug"):
        rig.record()
    assert rig.mixer.db == 0.0 and rig.player.streams[CALIBRATION].closed


def test_a_volume_that_cannot_be_restored_is_reported(rig):
    def fail():
        rig.mixer.error = OSError("no mixer")
        signal_self(signal.SIGINT)

    cancel_in_calibration(rig, fail)
    assert rig.record() == 130
    assert "could not be put back to 0.0 dB" in rig.said()


def test_an_unreadable_start_volume_does_not_stop_the_report(rig):
    rig.mixer.error = OSError("no mixer")
    assert rig.record() == 1  # calibration fails, and is declined
    assert "calibration could not finish" in rig.said()


# Cancelling before there is a take


@pytest.mark.parametrize("number", STOP_SIGNALS)
def test_ctrl_c_during_prompt_exits_130(rig, number):
    rig.on_ask = lambda prompt: signal_self(number)
    assert rig.record() == 130
    assert rig.takes() == [] and rig.mixer.calls == []
    assert rig.events == ["awake", "released"]
    assert signal.getsignal(signal.SIGINT) is _unexpected


def test_signal_during_the_override_prompt_exits_130(rig):
    rig.player.level_db = -40.0
    rig.answers = ["", "override"]

    def cancel(prompt):
        if "override" in prompt:
            signal_self(signal.SIGINT)

    rig.on_ask = cancel
    assert rig.record() == 130
    assert rig.takes() == []


def test_signal_during_preflight_cancels(rig):
    at_read(rig, PREFLIGHT, 1, lambda: signal_self(signal.SIGTERM))
    assert rig.record() == 130
    assert rig.takes() == [] and rig.prompts == []


def test_input_ending_at_a_prompt_is_refused(rig):
    def end(prompt):
        raise EOFError

    rig.on_ask = end
    assert rig.record() == 1
    assert "input ended" in rig.said() and rig.takes() == []


# The take


def test_second_run_adds_take_02_and_keeps_01(rig):
    assert rig.record() == 0
    first = snapshot(rig.tape / "takes" / "01")
    assert rig.record() == 0
    assert rig.takes() == ["01", "02"]
    assert snapshot(rig.tape / "takes" / "01") == first
    assert rig.take(2).number == 2


def test_a_link_to_nowhere_under_a_take_number_does_not_stop_recording(rig):
    (rig.tape / "takes" / "01").symlink_to("nowhere")
    assert rig.record() == 0
    assert rig.take(2).status == "complete"
    assert (rig.tape / "takes" / "01").is_symlink()


def test_log_is_written_inside_the_tape_folder(rig):
    def drop():
        raise StreamLost("unplugged")

    at_read(rig, TAKE, 8, drop)
    assert rig.record() == 0
    record = rig.take()
    log = (rig.tape / "logs" / "take-01.log").read_text().splitlines()
    kinds = [notice.kind for notice in record.notices]
    assert kinds[:2] == ["disconnected", "resumed"]
    assert len(log) == len(record.notices)
    for line, notice in zip(log, record.notices, strict=True):
        assert notice.kind in line and notice.message in line
    assert rig.alerts == list(record.notices)


def test_a_log_that_cannot_be_written_does_not_end_the_take(rig, caplog):
    (rig.tape / "logs" / "take-01.log").mkdir(parents=True)
    at_read(rig, TAKE, 8, lambda: (_ for _ in ()).throw(StreamLost("unplugged")))
    assert rig.record() == 0
    assert [n.kind for n in rig.alerts][:2] == ["disconnected", "resumed"]
    assert "take log" in caplog.text


def test_a_log_that_is_a_link_is_not_followed(rig):
    (rig.tape / "logs").mkdir()
    target = rig.library / "mine"
    target.write_text("mine")
    (rig.tape / "logs" / "take-01.log").symlink_to(target)
    at_read(rig, TAKE, 8, lambda: (_ for _ in ()).throw(StreamLost("unplugged")))
    assert rig.record() == 0
    assert target.read_text() == "mine"


def unplug_in_take(rig):
    def drop():
        raise StreamLost("unplugged")

    at_read(rig, TAKE, 8, drop)


def test_a_take_log_that_is_a_hard_link_is_left_alone(rig, caplog):
    master = rig.library / "seg-001.wav"
    master.write_bytes(b"a master")
    (rig.tape / "logs").mkdir()
    os.link(master, rig.tape / "logs" / "take-01.log")
    unplug_in_take(rig)
    assert rig.record() == 0
    assert master.read_bytes() == b"a master"
    assert "take log" in caplog.text


@pytest.mark.parametrize("read", [False, True], ids=["unread", "read"])
@pytest.mark.parametrize("name", ["002/logs/take-01.log", "spool.log"])
def test_a_log_that_is_a_fifo_is_neither_waited_for_nor_written(
    rig, deadline, name, read
):
    (rig.tape / "logs").mkdir()
    os.mkfifo(rig.library / name)
    reader = os.open(rig.library / name, os.O_RDONLY | os.O_NONBLOCK) if read else None

    def unplug():
        logging.getLogger("spool.test").warning("something odd")
        raise StreamLost("unplugged")

    at_read(rig, TAKE, 8, unplug)
    try:
        assert rig.record() == 0
        assert [n.kind for n in rig.alerts][:2] == ["disconnected", "resumed"]
        if reader is not None:
            assert os.read(reader, 1024) == b""  # nothing was ever written
    finally:
        if reader is not None:
            os.close(reader)


@pytest.mark.parametrize("make", [os.link, None], ids=["hard link", "fifo"])
def test_a_lock_file_that_is_not_spools_own_refuses_to_record(rig, deadline, make):
    master = rig.library / "seg-001.wav"
    master.write_bytes(b"a master")
    lock_file = rig.library / ".record.lock"
    if make is None:
        os.mkfifo(lock_file)
    else:
        make(master, lock_file)
    assert rig.record() == 1
    assert ".record.lock" in rig.said() and rig.takes() == []
    assert master.read_bytes() == b"a master"


def test_an_alert_goes_out_before_the_terminal_is_waited_for(rig, monkeypatch):
    order = []
    monkeypatch.setattr(
        record_cmd.Terminal, "end_progress", lambda self: order.append("terminal")
    )
    unplug_in_take(rig)
    assert rig.record(alerter=lambda notice: order.append("alert")) == 0
    assert order[:2] == ["alert", "terminal"]


def test_logs_that_cannot_be_made_refuse_before_the_take(rig):
    (rig.tape / "logs").write_text("mine")
    assert rig.record() == 1
    assert rig.takes() == []


def test_logging_goes_to_a_file_in_the_library(rig, capfd):
    def warn():
        logging.getLogger("spool.test").warning("something odd")

    at_read(rig, TAKE, 2, warn)
    handlers = list(logging.getLogger().handlers)
    (rig.library / "spool.log").write_text("earlier\n")
    rig.record()
    log = (rig.library / "spool.log").read_text()
    assert log.startswith("earlier\n") and "something odd" in log
    assert logging.getLogger().handlers == handlers and logging.raiseExceptions
    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize("link", [os.symlink, os.link], ids=["symbolic", "hard"])
def test_a_program_log_that_is_a_link_is_left_alone(rig, capfd, link):
    master = rig.library / "seg-001.wav"
    master.write_bytes(b"a master")
    link(master, rig.library / "spool.log")

    def warn():
        logging.getLogger("spool.test").warning("something odd")

    at_read(rig, TAKE, 2, warn)
    assert rig.record() == 0
    assert master.read_bytes() == b"a master"
    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize(
    ("number", "status", "reason", "code"),
    [
        (signal.SIGINT, "complete", "owner", 0),
        (signal.SIGTERM, "interrupted", "terminated", 2),
        (signal.SIGHUP, "interrupted", "terminated", 2),
    ],
)
def test_signal_finalises_take(rig, number, status, reason, code):
    def twice():
        signal_self(number)
        signal_self(signal.SIGINT)  # a second one must not cut finishing short

    rig.player.on_read = lambda stream, count: (
        twice() if (stream, count) == (TAKE, STOP_AT_READ) else None
    )
    assert rig.record(alerter=lambda notice: signal_self(number)) == code
    record = rig.take()
    assert (record.status, record.stop_reason) == (status, reason)
    assert record.segments[0].frames > 0
    assert signal.getsignal(number) is _unexpected


def test_a_take_stopped_before_any_audio_is_interrupted(rig):
    at_read(rig, TAKE, 1, lambda: None)
    run_take = record_cmd.run_take

    def stopped_first(*args):
        signal_self(signal.SIGINT)
        return run_take(*args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(record_cmd, "run_take", stopped_first)
        assert rig.record() == 2
    assert rig.take().status == "interrupted"


def test_a_closed_terminal_does_not_change_how_the_take_ends(rig):
    def gone(text):
        raise OSError(errno.EIO, "the terminal is gone")

    at_read(rig, TAKE, 1, lambda: setattr(rig.out, "write", gone))
    assert rig.record() == 0
    assert rig.take().status == "complete"


def failing_saves(monkeypatch):
    """Every save of a take that has ended fails."""
    write_json = take_module.write_json

    def refuse(path, data, *args):
        if data.get("status") not in (None, "recording"):
            raise OSError(errno.EIO, "the disk failed")
        write_json(path, data, *args)

    monkeypatch.setattr(take_module, "write_json", refuse)


def test_a_take_that_cannot_be_saved_will_be_recovered(rig, monkeypatch):
    failing_saves(monkeypatch)
    assert rig.record() == 2
    said = rig.said()
    assert "could not be saved" in said and "spool status" in said
    assert rig.take().status == "recording"
    assert rig.events == ["awake", "released"]


def saves_that_land_once_then_fail(monkeypatch, then=lambda path: None):
    """The first final record is written but reported as failed; later ones are not.

    ``then`` is done to the record's file at each later attempt.
    """
    write_json = take_module.write_json
    landed = []

    def failing(path, data, *args):
        if data.get("status") in (None, "recording"):
            write_json(path, data, *args)
            return
        if not landed:
            landed.append(True)
            write_json(path, data, *args)
        else:
            then(path)
        raise OSError(errno.EIO, "the disk failed")

    monkeypatch.setattr(take_module, "write_json", failing)


def test_a_take_left_complete_on_disk_is_not_said_to_be_unfinished(rig, monkeypatch):
    saves_that_land_once_then_fail(monkeypatch)
    assert rig.record() == 2
    said = rig.said()
    assert rig.take().status == "complete"
    assert "take 01 could not be saved" in said
    assert "the record on disk reads complete and could not be updated" in said
    assert "not finished" not in said and "recover" not in said
    assert "spool status" in said and str(rig.tape / "takes" / "01") in said


def test_an_unsaved_take_with_an_unreadable_record_points_to_status(
    rig, monkeypatch
):
    saves_that_land_once_then_fail(monkeypatch, lambda path: path.write_text("{"))
    assert rig.record() == 2
    said = rig.said()
    assert "take 01 could not be saved and its record cannot be read" in said
    assert "not finished" not in said and "recover" not in said
    assert "spool status" in said and str(rig.tape / "takes" / "01") in said


def test_a_take_left_recording_is_said_to_be_recoverable(rig, monkeypatch):
    def unfinished(take_dir, record, *args):
        return record

    monkeypatch.setattr(record_cmd, "run_take", unfinished)
    assert rig.record() == 2
    assert "spool status" in rig.said()


def test_flags_are_in_the_summary(rig):
    at_read(rig, TAKE, 8, lambda: (_ for _ in ()).throw(StreamLost("unplugged")))
    rig.record()
    assert "flags: gap" in rig.said()


@pytest.mark.parametrize("number", STOP_SIGNALS)
def test_a_failure_after_a_stop_was_asked_for_is_a_cancel(rig, number):
    def lose():
        signal_self(number)
        raise StreamLost("the capture process was signalled too")

    at_read(rig, PREFLIGHT, 1, lose)
    assert rig.record() == 130
    assert "cancelled" in rig.said() and "error:" not in rig.said()
    assert rig.takes() == []


def test_signal_as_calibration_ends_cancels_and_restores(rig, monkeypatch):
    calibrate = record_cmd.calibrate

    def then_signal(*args, **options):
        result = calibrate(*args, **options)
        signal_self(signal.SIGINT)
        return result

    monkeypatch.setattr(record_cmd, "calibrate", then_signal)
    rig.player.level_db = -12.0  # so calibration changes the volume
    assert rig.record() == 130
    assert rig.mixer.db == 0.0 and rig.takes() == []


def test_signal_just_before_the_take_is_made_cancels(rig, monkeypatch):
    close_stream = record_cmd.close_stream

    def close_then_signal(stream):
        close_stream(stream)
        signal_self(signal.SIGINT)

    monkeypatch.setattr(record_cmd, "close_stream", close_then_signal)
    assert rig.record() == 130
    assert rig.takes() == [] and not (rig.tape / "logs").exists()


def test_the_stream_given_to_calibration_passes_everything_on(rig):
    inner = rig.player.open(rig.player.identity)
    stream = record_cmd._Cancellable(inner, lambda: None)
    assert stream.current_identity() == stream.identity == inner.identity
    assert stream.overruns() == 0 and stream.read(0.25)
    stream.close()
    assert inner.closed
