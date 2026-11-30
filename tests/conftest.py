"""Safety guard: no test may start a program that touches audio or the desktop.

``subprocess.Popen.__init__`` is patched, so subclasses, names imported earlier
and ``run``/``check_output`` are all covered. Stand-ins inside the test's temp
folder may run, and so may ffmpeg when it names no device format. Every word given
to a shell or another wrapper counts as a program it might run. The calls that
start a program without ``Popen`` are refused altogether.

Isolation: every test gets an empty ``HOME`` and none of the owner's settings, and
no test or child process may have its default library under the real home.
"""

import inspect
import itertools
import os
import pwd
import shlex
import shutil
import signal
import subprocess
import threading
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import pytest

from spool.settings import DEFAULT_LIBRARY, LIBRARY_VARIABLE

DEADLINE_S = 10
# Taken from the environment by settings.py, or likely to be (XDG).
SETTINGS_VARIABLES = (LIBRARY_VARIABLE, "XDG_CONFIG_HOME")
FFMPEG = "ffmpeg"
BLOCKED_PROGRAMS = frozenset(
    {
        "arecord", "aplay", "amixer", "parec", "pactl", "paplay", "pw-record",
        "pw-play", "canberra-gtk-play", "notify-send", "systemd-inhibit",
        "distrobox-host-exec", FFMPEG, "ffplay", "pacat", "pw-cat", "pw-cli",
        "wpctl", "parecord", "pw-loopback", "speaker-test", "sox", "play", "rec",
        "mpv", "gst-launch-1.0", "dbus-send", "gdbus", "busctl", "systemctl",
        "loginctl",
    }
)
DEVICE_FORMATS = frozenset(
    {
        "alsa", "pulse", "oss", "jack", "sndio", "openal", "sdl", "sdl2",
        "pipewire", "v4l2", "x11grab", "fbdev",
    }
)
# Programs that run a command they are given.
WRAPPERS = frozenset(
    {
        "sh", "bash", "env", "nice", "setsid", "timeout", "stdbuf",
        "distrobox-host-exec",
    }
)


def _real_homes() -> frozenset[Path]:
    """The owner's home as the tests start, by every name it goes by."""
    homes = (Path.home(), Path(pwd.getpwuid(os.getuid()).pw_dir))
    return frozenset(path for home in homes for path in (home, home.resolve()))


REAL_HOMES = _real_homes()


def _in_real_home(path: Path) -> bool:
    return any(path.is_relative_to(home) for home in REAL_HOMES)


def _follow(path: Path) -> Path:
    """Where ``path`` leads, looking no further once that is in a real home."""
    if not _in_real_home(path) and path.is_symlink():
        path = path.parent / path.readlink()
    return path if _in_real_home(path) else path.resolve()


def _refuse_real_library(env: Mapping) -> None:
    """Fail the test if ``env`` puts the default library under a real home.

    Each step down from ``HOME`` is compared by name before the filesystem is
    asked where it leads, so the owner's library is not looked at.
    """
    home = env.get("HOME")
    if home is not None:  # without it, "~" is the password database's home
        reached = Path(os.fsdecode(home)).absolute()
        for part in ("", *Path(DEFAULT_LIBRARY).parts[1:]):  # the parts below "~"
            reached = _follow(reached / part)
            if _in_real_home(reached):
                break
        else:
            return
    pytest.fail(f"blocked: HOME={home!r} puts the library under the real home")


def _words(args: object) -> list[str]:
    if isinstance(args, str | bytes | os.PathLike):
        return [os.fsdecode(args)]
    return [os.fsdecode(arg) for arg in args]


def _split(text: str) -> list[str]:
    lexer = shlex.shlex(text, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""  # else a "#" inside a word hides all that follows
    try:
        return list(lexer)
    except ValueError:  # an unmatched quote: still look at every part
        return text.split()


def _all_words(words: list[str]) -> Iterator[str]:
    """Every word, with command strings inside words split however deep."""
    for word in words:
        parts = _split(word)
        if parts == [word]:
            yield word
        else:
            yield from _all_words(parts)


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


def _names(program: str, resolved: Path | None) -> set[str]:
    return {Path(program).name} | ({resolved.name} if resolved else set())


def _check(call: Mapping, allowed: Path) -> None:
    """Fail the test if this ``Popen`` call would start a blocked program."""
    words = _words(call["args"])
    executable = call.get("executable")
    cwd, env = call.get("cwd"), call.get("env")
    programs = words[:1] if executable is None else [os.fsdecode(executable)]
    wraps = any(
        _names(program, _resolve(program, cwd, env)) & WRAPPERS
        for program in [*words[:1], *programs]
    )
    if call.get("shell") or wraps:
        words = list(_all_words(words))
        programs = [*programs, *words]
    for program in programs:
        resolved = _resolve(program, cwd, env)
        hits = _names(program, resolved) & BLOCKED_PROGRAMS
        if not hits or (resolved and resolved.is_relative_to(allowed)):
            continue
        if hits == {FFMPEG} and not _names_device(words):
            continue
        pytest.fail(f"blocked: a test tried to start {program!r} ({words})")


def _refuse(name: str, original: Callable, checked: threading.local) -> Callable:
    """``os.name``, failing the test unless a checked ``Popen`` is calling it."""

    def refused(*args, **kwargs):
        # subprocess itself may use posix_spawn for a call that has passed.
        if name.startswith("posix_spawn") and getattr(checked, "popen", False):
            return original(*args, **kwargs)
        pytest.fail(f"blocked: a test tried to call os.{name} with {args}")

    return refused


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path_factory):
    """Give each test, and the processes it starts, an empty home of its own."""
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
    for name in SETTINGS_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    _refuse_real_library(os.environ)


@pytest.fixture(autouse=True)
def forbid_real_programs(monkeypatch, tmp_path):
    original = subprocess.Popen.__init__
    signature = inspect.signature(original)
    allowed = tmp_path.resolve()
    checked = threading.local()

    def guarded(self, *args, **kwargs):
        call = signature.bind(self, *args, **kwargs).arguments
        _check(call, allowed)
        env = call.get("env")
        _refuse_real_library(os.environ if env is None else env)
        checked.popen = True
        try:
            original(self, *args, **kwargs)
        finally:
            checked.popen = False

    monkeypatch.setattr(subprocess.Popen, "__init__", guarded)
    for name in dir(os):
        if name == "system" or name.startswith(("exec", "posix_spawn")):
            refused = _refuse(name, getattr(os, name), checked)
            monkeypatch.setattr(os, name, refused)


@pytest.fixture
def deadline():
    """Fail, rather than hang, a test that blocks for good (on a FIFO, say)."""

    def expired(number, frame):
        pytest.fail(f"still blocked after {DEADLINE_S} s")

    previous = signal.signal(signal.SIGALRM, expired)
    # Again every second after that: clean-up may block on the same thing.
    signal.setitimer(signal.ITIMER_REAL, DEADLINE_S, 1)
    yield
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, previous)
