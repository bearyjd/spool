"""Capturing the player: the interfaces in ``base``, and the backend behind them."""

from spool.audio.base import Mixer, Player, SourceError
from spool.settings import Settings


def make_backend(settings: Settings) -> tuple[Player, Mixer, tuple[str, ...]]:
    """The player, its volume control and the programs capturing it needs.

    Raises SourceError: there is no capture backend yet.
    """
    raise SourceError("no capture backend yet")
