"""Every test runs with its own empty home, so none can reach the owner's tapes.

Children only run ``true`` or print where they would look, and the guard tests
treat a made-up folder as the real home, so a broken guard touches nothing real.
"""

import os
import pwd
import subprocess
import sys
from pathlib import Path

import conftest
import pytest

from spool.settings import CONFIG_FILE, load_settings

SOURCE = Path(__file__).parents[1] / "src"
NOWHERE = "/nonexistent-spool-isolation"
VARIABLES = ("SPOOL_LIBRARY", "XDG_CONFIG_HOME")
SHOW = """
import os
from pathlib import Path
from spool.settings import CONFIG_FILE, load_settings

config = Path(CONFIG_FILE).expanduser()
print(config)
print(load_settings(os.environ, config).library)
"""


@pytest.fixture(scope="module")
def owners_shell():
    """Settings as a shell might hold them, in place before each test's fixtures."""
    with pytest.MonkeyPatch.context() as patch:
        for name in VARIABLES:
            patch.setenv(name, f"{NOWHERE}/{name}")
        yield


@pytest.fixture
def temporary(tmp_path_factory) -> Path:
    return tmp_path_factory.getbasetemp().resolve()


@pytest.fixture
def owner(tmp_path, monkeypatch) -> Path:
    """A made-up folder that the guard takes for the real home."""
    home = tmp_path.resolve() / "owner"
    (home / "Music" / "tapes").mkdir(parents=True)
    monkeypatch.setattr(conftest, "REAL_HOMES", frozenset({home}))
    return home


def blocked():
    return pytest.raises(pytest.fail.Exception, match="blocked: .*real home")


def start(env: dict[str, str] | None = None) -> None:
    subprocess.run(["true"], env=env, check=False)


def test_the_library_and_config_are_in_a_temporary_folder(owners_shell, temporary):
    # First, so that nothing is opened if the home is not a temporary one.
    assert Path.home().resolve().is_relative_to(temporary)
    assert list(Path.home().iterdir()) == []
    assert not set(VARIABLES) & os.environ.keys()

    config = Path(CONFIG_FILE).expanduser()
    library = load_settings(os.environ, config).library

    assert config.resolve().is_relative_to(temporary)
    assert library.resolve().is_relative_to(temporary)


def test_a_child_process_finds_them_there_too(owners_shell, temporary, monkeypatch):
    assert Path.home().resolve().is_relative_to(temporary)  # a child inherits it
    monkeypatch.setenv("PYTHONPATH", str(SOURCE))

    done = subprocess.run(
        [sys.executable, "-c", SHOW], capture_output=True, text=True, check=False
    )

    assert done.returncode == 0, done.stderr
    found = [Path(line).resolve() for line in done.stdout.splitlines()]
    assert len(found) == 2
    assert all(path.is_relative_to(temporary) for path in found), found


def test_the_password_database_home_counts_as_real():
    assert Path(pwd.getpwuid(os.getuid()).pw_dir) in conftest.REAL_HOMES


@pytest.mark.parametrize("below", ["", "elsewhere"])
def test_a_child_given_a_home_inside_the_real_one_is_refused(owner, below):
    with blocked():
        start({"HOME": str(owner / below)})


def test_a_child_given_no_home_is_refused():
    # Without HOME, "~" is looked up in the password database.
    with blocked():
        start({"PATH": os.environ["PATH"]})


def test_a_child_inheriting_the_real_home_is_refused(owner, monkeypatch):
    monkeypatch.setenv("HOME", str(owner))
    with blocked():
        start()


@pytest.mark.parametrize("link", ["", "Music", "Music/tapes"])
def test_a_link_into_the_real_home_is_refused(owner, tmp_path, link):
    home = tmp_path / "linked"
    (home / link).parent.mkdir(parents=True, exist_ok=True)
    (home / link).symlink_to(owner / link)
    with blocked():
        start({"HOME": str(home)})


@pytest.mark.parametrize("link", [None, "", "Music", "Music/tapes"])
def test_refusing_never_looks_inside_the_real_home(owner, tmp_path, monkeypatch, link):
    home = owner
    if link is not None:
        home = tmp_path / "linked"
        (home / link).parent.mkdir(parents=True, exist_ok=True)
        (home / link).symlink_to(owner / link)
    looked = []
    for name in ("resolve", "is_symlink", "readlink"):
        original = getattr(Path, name)

        def spy(path, *args, original=original, **kwargs):
            looked.append(path)
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, name, spy)

    with blocked():
        conftest._refuse_real_library({"HOME": str(home)})

    assert not [path for path in looked if path.is_relative_to(owner)]


def test_a_child_given_a_temporary_home_is_let_through(owner, tmp_path):
    start({"HOME": str(tmp_path), "PATH": os.environ["PATH"]})
