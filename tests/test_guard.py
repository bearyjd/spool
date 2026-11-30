"""The guard in conftest.py: no test may start a real audio or desktop program.

Blocked cases only name programs that do not exist, or harmless stand-ins, so a
broken guard still cannot start a real one.
"""

import contextlib
import os
import subprocess
from pathlib import Path
from subprocess import Popen

import pytest
from synth import programme, write_wav

NOWHERE = "/nonexistent-spool-guard"
DEVICE_TOOLS = (
    "arecord", "aplay", "amixer", "parec", "pactl", "paplay", "pw-record", "pw-play",
    "canberra-gtk-play", "notify-send", "systemd-inhibit", "distrobox-host-exec",
    "ffmpeg", "ffplay", "pacat", "pw-cat", "pw-cli", "wpctl", "parecord",
    "pw-loopback", "speaker-test", "sox", "play", "rec", "mpv", "gst-launch-1.0",
    "dbus-send", "gdbus", "busctl", "systemctl", "loginctl",
)
DEVICE_FORMATS = (
    "alsa", "pulse", "oss", "jack", "sndio", "openal", "sdl", "sdl2", "pipewire",
    "v4l2", "x11grab", "fbdev",
)
# What each wrapper is given before the command it runs.
WRAPPERS = {
    "sh": ("-c",),
    "bash": ("-lc",),
    "env": ("-i", "NAME=value"),
    "nice": ("-n", "5"),
    "setsid": ("-w",),
    "timeout": ("-k", "1", "5"),
    "stdbuf": ("-oL",),
    "distrobox-host-exec": ("--",),
}
EXEC_CALLS = {
    "execl": lambda path: os.execl(path, path),
    "execle": lambda path: os.execle(path, path, {}),
    "execlp": lambda path: os.execlp(path, path),
    "execlpe": lambda path: os.execlpe(path, path, {}),
    "execv": lambda path: os.execv(path, [path]),
    "execve": lambda path: os.execve(path, [path], {}),
    "execvp": lambda path: os.execvp(path, [path]),
    "execvpe": lambda path: os.execvpe(path, [path], {}),
    "posix_spawn": lambda path: os.posix_spawn(path, [path], {}),
    "posix_spawnp": lambda path: os.posix_spawnp(path, [path], {}),
    "system": lambda path: os.system(path),
}


def stand_in(path: Path) -> Path:
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(0o755)
    return path


@pytest.fixture
def outside(tmp_path_factory):
    """A folder that is not this test's temp folder."""
    return tmp_path_factory.mktemp("outside")


def blocked():
    return pytest.raises(pytest.fail.Exception, match="blocked")


@pytest.mark.parametrize("name", [tool for tool in DEVICE_TOOLS if tool != "ffmpeg"])
def test_device_tool_is_blocked(name):
    with blocked():
        subprocess.run([f"{NOWHERE}/{name}"], check=False)


def test_bare_name_that_is_not_installed_is_blocked(tmp_path):
    with blocked():
        subprocess.run(["arecord"], env={"PATH": str(tmp_path)}, check=False)


def test_program_found_on_the_child_path_is_blocked(outside):
    stand_in(outside / "pactl")
    with blocked():
        subprocess.run(["pactl", "info"], env={"PATH": str(outside)}, check=False)


def test_relative_program_is_resolved_against_cwd(outside):
    stand_in(outside / "aplay")
    with blocked():
        subprocess.run(["./aplay"], cwd=outside, check=False)


def test_executable_argument_is_checked():
    with blocked():
        subprocess.run(["harmless"], executable=f"{NOWHERE}/arecord", check=False)


def test_shell_command_is_checked():
    with blocked():
        subprocess.run(f"true; {NOWHERE}/arecord -d 1", shell=True, check=False)


def test_name_imported_before_the_patch_is_blocked():
    with blocked():
        Popen([f"{NOWHERE}/parec"])


def test_subclass_is_blocked():
    class Recorded(subprocess.Popen):
        pass

    with blocked():
        Recorded([f"{NOWHERE}/parec"])


def test_link_in_the_test_folder_to_a_program_outside_is_blocked(tmp_path, outside):
    link = tmp_path / "arecord"
    link.symlink_to(stand_in(outside / "arecord"))
    with blocked():
        subprocess.run([str(link)], check=False)


def test_innocent_name_linking_to_a_device_tool_is_blocked(outside):
    link = outside / "recorder"
    link.symlink_to(stand_in(outside / "arecord"))
    with blocked():
        subprocess.run([str(link)], check=False)


def test_guard_cannot_be_swallowed_by_a_broad_handler():
    with blocked(), contextlib.suppress(Exception):
        subprocess.run([f"{NOWHERE}/notify-send"], check=False)


@pytest.mark.parametrize("device", DEVICE_FORMATS)
def test_ffmpeg_reading_a_device_is_blocked(device):
    with blocked():
        subprocess.run(
            [f"{NOWHERE}/ffmpeg", "-f", device, "-i", "default", "-f", "null", "-"],
            check=False,
        )


def test_ffmpeg_writing_a_device_is_blocked():
    with blocked():
        subprocess.run(
            [f"{NOWHERE}/ffmpeg", "-i", "in.wav", "-f", "alsa", "default"], check=False
        )


def test_shell_ffmpeg_reading_a_device_is_blocked():
    with blocked():
        subprocess.run(f"{NOWHERE}/ffmpeg -f pulse -i default out.wav", shell=True, check=False)


def test_ffmpeg_reading_a_file_is_let_through(tmp_path):
    source = write_wav(tmp_path / "in.wav", [programme(1)])
    done = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-loglevel", "error",
            "-f", "wav", "-i", str(source), "-f", "null", "-",
        ],
        check=False,
    )
    assert done.returncode == 0


def test_stand_in_inside_the_test_folder_is_let_through(tmp_path):
    fake = stand_in(tmp_path / "arecord")
    assert subprocess.run([str(fake)], check=False).returncode == 0


def test_other_programs_are_let_through():
    assert subprocess.run(["true"], check=False).returncode == 0


@pytest.mark.parametrize("wrapper", WRAPPERS)
def test_a_command_run_through_a_wrapper_is_checked(tmp_path, wrapper):
    run = stand_in(tmp_path / wrapper)  # it ignores what it is given
    with blocked():
        subprocess.run(
            [str(run), *WRAPPERS[wrapper], f"{NOWHERE}/pactl", "info"], check=False
        )


@pytest.mark.parametrize(
    "command",
    [
        f"true; {NOWHERE}/arecord -d 1",
        f"sh -c '{NOWHERE}/arecord -d 1'",
        f"exec {NOWHERE}/arecord",
    ],
)
def test_a_wrapped_command_string_is_checked(command):
    with blocked():
        subprocess.run([f"{NOWHERE}/sh", "-c", command], check=False)


def test_a_command_string_inside_a_shell_command_is_checked():
    with blocked():
        subprocess.run(
            f"{NOWHERE}/env {NOWHERE}/sh -c 'true && {NOWHERE}/wpctl status'",
            shell=True,
            check=False,
        )


def test_ffmpeg_reading_a_device_through_a_wrapper_is_blocked():
    with blocked():
        subprocess.run(
            [f"{NOWHERE}/sh", "-c", f"{NOWHERE}/ffmpeg -f pulse -i default o.wav"],
            check=False,
        )


def test_a_wrapped_stand_in_inside_the_test_folder_is_let_through(tmp_path):
    shell = stand_in(tmp_path / "sh")
    fake = stand_in(tmp_path / "arecord")
    done = subprocess.run([str(shell), "-c", str(fake)], check=False)
    assert done.returncode == 0


def test_a_hash_inside_a_word_does_not_hide_the_rest_of_a_command():
    with blocked():
        subprocess.run(f"true a#b; {NOWHERE}/arecord -d 1", shell=True, check=False)


@pytest.mark.parametrize("name", EXEC_CALLS)
def test_starting_a_program_without_popen_is_blocked(name):
    # Only a path that does not exist: a broken guard must not replace pytest.
    with blocked():
        EXEC_CALLS[name](f"{NOWHERE}/arecord")


def test_a_checked_popen_may_still_spawn(tmp_path):
    # close_fds=False and a full path: subprocess uses os.posix_spawn for this.
    fake = stand_in(tmp_path / "arecord")
    done = subprocess.run([str(fake)], close_fds=False, check=False)
    assert done.returncode == 0


def test_the_spawn_permission_ends_with_the_popen_call(tmp_path):
    subprocess.run([str(stand_in(tmp_path / "arecord"))], check=False)
    with blocked():
        os.posix_spawn(f"{NOWHERE}/arecord", ["arecord"], {})
