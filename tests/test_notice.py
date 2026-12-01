import dataclasses

import pytest

from spool.notice import KINDS, Notice


def test_kinds_are_the_agreed_ones():
    assert KINDS == (
        "clipping", "channel_lost", "zeros", "silence", "repeat", "no_frames",
        "disconnected", "moved", "resumed", "gain_changed", "overrun", "dropout",
        "disk_low", "disk_full", "startup_timeout", "cap_reached", "interrupted",
    )  # fmt: skip


def test_notice_is_frozen():
    notice = Notice("clipping", 1.5, "peaks at full scale")
    with pytest.raises(dataclasses.FrozenInstanceError):
        notice.kind = "zeros"


def test_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="clippping"):
        Notice("clippping", 0.0, "misspelt")
