"""Safety guard: no test may start a program that touches audio or the desktop.

``subprocess.Popen.__init__`` is patched, so subclasses, names imported earlier
and ``run``/``check_output`` are all covered. Stand-ins inside the test's temp
folder may run, and so may ffmpeg when it names no device format.
"""

import inspect
import itertools
import os
import shlex
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path

import pytest

FFMPEG = "ffmpeg"
BLOCKED_PROGRAMS = frozenset(
    {
        "arecord", "aplay", "amixer", "parec", "pactl", "paplay", "pw-record",
        "pw-play", "canberra-gtk-play", "notify-send", "systemd-inhibit",
        "distrobox-host-exec", FFMPEG, "ffplay",
    }
)
DEVICE_FORMATS = frozenset({"alsa", "pulse", "oss", "jack", "sndio", "openal"})


def _words(args: object) -> list[str]:
    if isinstance(args, str | bytes | os.PathLike):
        return [os.fsdecode(args)]
    return [os.fsdecode(arg) for arg in args]


def _shell_words(command: list[str]) -> list[str]:
    lexer = shlex.shlex(" ".join(command), posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    return list(lexer)


def _resolve(program: str, cwd: object, env: Mapping | None) -> Path | None:
    """The file that would run, or None if the search path does not hold it."""
    base = Path.cwd() if cwd is None else Path(os.fsdecode(cwd)).absolute()
    if os.sep in program:
        return (base / program).resolve()
    search = os.pathsep.join(str(base / entry) for entry in os.get_exec_path(env))
    found = shutil.which(program, path=search)
    return None if found is None else Path(found).resolve()


def _names_device(words: list[str]) -> bool:
    return any(
        flag == "-f" and value in DEVICE_FORMATS
        for flag, value in itertools.pairwise(words)
    )


def _check(call: Mapping, allowed: Path) -> None:
    """Fail the test if this ``Popen`` call would start a blocked program."""
    words = _words(call["args"])
    executable = call.get("executable")
    if call.get("shell"):
        words = _shell_words(words)
        programs = words
    else:
        programs = words[:1] if executable is None else []
    if executable is not None:
        programs = [*programs, os.fsdecode(executable)]
    for program in programs:
        resolved = _resolve(program, call.get("cwd"), call.get("env"))
        names = {Path(program).name} | ({resolved.name} if resolved else set())
        hits = names & BLOCKED_PROGRAMS
        if not hits or (resolved and resolved.is_relative_to(allowed)):
            continue
        if hits == {FFMPEG} and not _names_device(words):
            continue
        pytest.fail(f"blocked: a test tried to start {program!r} ({words})")


@pytest.fixture(autouse=True)
def forbid_real_programs(monkeypatch, tmp_path):
    original = subprocess.Popen.__init__
    signature = inspect.signature(original)
    allowed = tmp_path.resolve()

    def guarded(self, *args, **kwargs):
        _check(signature.bind(self, *args, **kwargs).arguments, allowed)
        original(self, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "__init__", guarded)
