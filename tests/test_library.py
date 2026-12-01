from pathlib import Path

import pytest

from spool.library import LibraryError, is_spool_tape, safe_path, tape_dir


def checkout(folder: Path, name: str = "spool", git_is_file: bool = False) -> Path:
    folder.mkdir(parents=True)
    if git_is_file:
        (folder / ".git").write_text("gitdir: elsewhere\n")
    else:
        (folder / ".git").mkdir()
    (folder / "pyproject.toml").write_text(f'[project]\nname = "{name}"\n')
    return folder


def test_refuses_library_inside_checkout_even_via_symlink(tmp_path):
    repo = checkout(tmp_path / "repo")
    link = tmp_path / "tapes"
    link.symlink_to(repo / "library")
    for path in (repo, repo / "library", link, link / "001"):
        with pytest.raises(LibraryError, match="source checkout"):
            safe_path(path)


def test_refuses_a_worktree_checkout(tmp_path):
    repo = checkout(tmp_path / "worktree", git_is_file=True)
    with pytest.raises(LibraryError):
        safe_path(repo / "tapes")


def test_refuses_the_running_checkout():
    with pytest.raises(LibraryError):
        safe_path(Path(__file__).parent / "tapes")


@pytest.mark.parametrize(
    "pyproject",
    ['[project]\nname = "other"\n', "project = 1\n", "[tool.x]\n", "not toml ["],
)
def test_allows_other_projects(tmp_path, pyproject):
    repo = checkout(tmp_path / "repo")
    (repo / "pyproject.toml").write_text(pyproject)
    assert safe_path(repo / "tapes") == (repo / "tapes").resolve()


def test_allows_spool_pyproject_without_git(tmp_path):
    repo = checkout(tmp_path / "repo")
    (repo / ".git").rmdir()
    assert safe_path(repo) == repo.resolve()


def test_allows_git_without_pyproject(tmp_path):
    repo = checkout(tmp_path / "repo")
    (repo / "pyproject.toml").unlink()
    assert safe_path(repo) == repo.resolve()


def test_refuses_when_pyproject_cannot_be_read(tmp_path):
    repo = checkout(tmp_path / "repo")
    (repo / "pyproject.toml").unlink()
    (repo / "pyproject.toml").mkdir()
    with pytest.raises(LibraryError, match="cannot check"):
        safe_path(repo / "tapes")


def test_returns_the_resolved_path(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    assert safe_path(tmp_path / "link" / "x") == (tmp_path / "real").resolve() / "x"


def test_symlink_loop_never_yields_a_checkout_path(tmp_path):
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    try:
        resolved = safe_path(loop / "tapes")
    except LibraryError:
        return
    with pytest.raises(OSError):
        resolved.mkdir(parents=True)


def test_tape_dir(tmp_path):
    assert tape_dir(tmp_path, "002") == tmp_path.resolve() / "002"


@pytest.mark.parametrize(
    "bad", ["2", "0021", "00a", "", "..", "002/", "002\n", "٠٠٢"]
)
def test_tape_dir_rejects_bad_numbers(tmp_path, bad):
    with pytest.raises(LibraryError, match="three digits"):
        tape_dir(tmp_path, bad)


def test_tape_folder_symlinked_into_checkout_is_refused(tmp_path):
    repo = checkout(tmp_path / "repo")
    library = tmp_path / "tapes"
    library.mkdir()
    (library / "002").symlink_to(repo)
    with pytest.raises(LibraryError):
        tape_dir(library, "002")


def test_library_in_checkout_is_refused_even_if_tape_points_out(tmp_path):
    repo = checkout(tmp_path / "repo")
    (tmp_path / "outside").mkdir()
    (repo / "tapes").mkdir()
    (repo / "tapes" / "002").symlink_to(tmp_path / "outside")
    with pytest.raises(LibraryError):
        tape_dir(repo / "tapes", "002")


def test_is_spool_tape(tmp_path):
    assert not is_spool_tape(tmp_path)
    (tmp_path / "state").mkdir()
    assert not is_spool_tape(tmp_path)
    (tmp_path / "state").rmdir()
    (tmp_path / "state").write_text("{}")
    assert is_spool_tape(tmp_path)
