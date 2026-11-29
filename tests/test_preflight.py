"""Preflight names everything that stops a take, and never touches the volume."""

from pathlib import Path

import pytest
from fakes import PLAYER, Audio, FakeClock, FakePlayer, Lost, Stall, tone

from spool.audio.base import PlayerBusy, SourceError
from spool.limits import Limits
from spool.preflight import PreflightError, preflight

CAP_S = 60.0
# (900 s startup + the cap) of audio at 192000 bytes a second, and 1 GiB.
NEEDED = (900 + 60) * 192_000 + 2**30
LIBRARY = Path("/library")


def found(name: str) -> str:
    return f"/usr/bin/{name}"


def run(player=None, *, free=NEEDED, required=(), which=found, clock=None, **options):
    clock = clock or FakeClock()
    player = player or FakePlayer([Audio(tone(-20, 0.5))], clock)
    free_bytes = free if callable(free) else lambda path: free
    return preflight(
        player,
        free_bytes,
        LIBRARY,
        options.get("cap_s", CAP_S),
        required,
        options.get("limits", Limits()),
        clock,
        which,
    )


def problems(*args, **kwargs) -> tuple[str, ...]:
    with pytest.raises(PreflightError) as caught:
        run(*args, **kwargs)
    return caught.value.problems


def test_preflight_returns_the_player_and_closes_its_stream():
    clock = FakeClock()
    player = FakePlayer([Audio(tone(-20, 0.5))], clock)

    assert run(player, clock=clock) == PLAYER

    assert player.log == [("open",), ("read", 0.25)]
    assert player.streams[0].closed


def test_preflight_waits_for_audio_that_starts_late():
    clock = FakeClock()
    player = FakePlayer([Stall(9.0), Audio(tone(-20, 0.5))], clock)

    assert run(player, clock=clock) == PLAYER


def test_preflight_names_every_missing_tool():
    present = {"cat": "/usr/bin/cat"}

    said = problems(required=("recorder", "cat", "mixer"), which=present.get)

    assert said == (
        "the program recorder was not found",
        "the program mixer was not found",
    )


def test_preflight_reports_all_problems_together():
    clock = FakeClock()
    player = FakePlayer([], clock)
    player.absent_until = 100.0

    with pytest.raises(PreflightError) as caught:
        run(player, clock=clock, required=("recorder",), which={}.get, free=0)

    said = caught.value.problems
    assert len(said) == 3
    assert "recorder" in said[0]
    assert "player" in said[1]
    assert "disk space" in said[2]
    assert str(caught.value) == "; ".join(said)


def test_preflight_missing_player():
    clock = FakeClock()
    player = FakePlayer([], clock)
    player.absent_until = 100.0

    said = problems(player, clock=clock)

    assert said == ("the player was not found, or more than one matches",)
    assert player.log == []  # never opened


def test_preflight_busy_player():
    player = FakePlayer([], FakeClock(), open_error=PlayerBusy("held by pid 7"))

    said = problems(player)

    assert said == ("the player is in use by another program: held by pid 7",)


@pytest.mark.parametrize("error", [SourceError("wrong format"), OSError("no tool")])
def test_preflight_player_that_cannot_be_opened(error):
    player = FakePlayer([], FakeClock(), open_error=error)

    assert problems(player) == (f"the player could not be read: {error}",)


def test_preflight_player_that_cannot_be_looked_for():
    class Unsearchable(FakePlayer):
        def find(self):
            raise OSError("no such tool")

    said = problems(Unsearchable([], FakeClock()))

    assert said == ("the player could not be read: no such tool",)


def test_preflight_player_with_no_frames():
    clock = FakeClock()
    player = FakePlayer([], clock)

    said = problems(player, clock=clock)

    assert said == ("the player delivered no audio within 10 s",)
    assert clock() == pytest.approx(Limits().stall_s)
    assert player.streams[0].closed


def test_preflight_stream_lost_while_listening():
    clock = FakeClock()
    player = FakePlayer([Lost()], clock)

    said = problems(player, clock=clock)

    assert said == ("the player could not be read: the fake stream was lost",)
    assert player.streams[0].closed


def test_preflight_survives_a_stream_that_will_not_close(caplog):
    clock = FakeClock()
    player = FakePlayer([Audio(tone(-20, 0.5))], clock, close_error=OSError("stuck"))

    assert run(player, clock=clock) == PLAYER
    assert "did not close cleanly" in caplog.text


def test_preflight_needs_longest_take_plus_margin():
    assert run(free=NEEDED) == PLAYER

    (said,) = problems(free=NEEDED - 1)

    assert said.startswith("not enough disk space in /library: ")
    assert "1200 MiB needed, 1199 MiB free" in said


def test_preflight_disk_need_follows_the_cap_and_limits():
    limits = Limits(startup_s=10.0, disk_margin_bytes=1000)
    needed = (10 + 5) * 192_000 + 1000

    assert run(free=needed, cap_s=5.0, limits=limits) == PLAYER
    assert problems(free=needed - 1, cap_s=5.0, limits=limits)


def test_preflight_asks_about_the_library_disk():
    asked = []

    def free_bytes(path):
        asked.append(path)
        return NEEDED

    run(free=free_bytes)

    assert asked == [LIBRARY]


def test_preflight_free_space_that_cannot_be_checked():
    def free_bytes(path):
        raise PermissionError("denied")

    assert problems(free=free_bytes) == (
        "the free space in /library could not be checked: denied",
    )
