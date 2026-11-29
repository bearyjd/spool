"""Player identity and the errors of an audio source."""

from dataclasses import replace

import pytest
from fakes import PLAYER, Absent, Audio, FakeClock, FakePlayer, Overrun, tone

from spool.audio.base import PlayerBusy, SourceError, StreamLost


def test_same_player_ignores_the_instance():
    assert PLAYER.same_player(replace(PLAYER, instance="2/7"))


@pytest.mark.parametrize("change", [{"serial": "other"}, {"usb_id": "ffff:0002"}])
def test_same_player_needs_usb_id_and_serial(change):
    assert not PLAYER.same_player(replace(PLAYER, **change))


def test_stream_lost_is_a_disconnect_unless_said_otherwise():
    assert StreamLost("gone").kind == "disconnect"
    assert StreamLost("slow", kind="stall").kind == "stall"
    assert issubclass(StreamLost, SourceError)
    assert issubclass(PlayerBusy, SourceError)


def test_stream_lost_refuses_an_unknown_kind():
    with pytest.raises(ValueError, match="kind"):
        StreamLost("gone", kind="moved")


def test_fake_player_counts_overruns_and_goes_absent():
    clock = FakeClock()
    audio = tone(-12, 0.25)
    player = FakePlayer([Overrun(), Audio(audio), Absent(2.0)], clock)
    stream = player.open(PLAYER)
    assert stream.read(0.25) == audio and stream.overruns() == 1
    with pytest.raises(StreamLost):
        stream.read(0.25)
    assert player.find() is None
    with pytest.raises(StreamLost):
        player.open(PLAYER)
    clock.advance(2.0)
    assert player.find() == PLAYER
