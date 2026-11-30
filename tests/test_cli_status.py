import pytest
from takes import damage, dead_take, make_tape, nest_calibration

from spool.cli import main
from spool.take import RECORD_FILE, create_take_dir, load_take


@pytest.fixture
def library(tmp_path, monkeypatch):
    """A temp library; HOME is moved so no real configuration is read."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SPOOL_LIBRARY", str(tmp_path / "tapes"))
    return tmp_path / "tapes"


def test_status_recovers_warns_then_shows_the_table(library, capsys):
    folder = dead_take(make_tape(library))

    assert main(["status"]) == 0

    out, err = capsys.readouterr()
    assert "warning: tape 002 take 01 was interrupted" in err
    assert "take 01  interrupted (killed)" in out
    assert load_take(folder).status == "interrupted"


def test_status_warns_about_a_take_only_when_newly_recovered(library, capsys):
    dead_take(make_tape(library))
    main(["status"])
    capsys.readouterr()

    assert main(["status"]) == 0

    out, err = capsys.readouterr()
    assert err == ""
    assert "interrupted (killed)" in out


def test_status_says_why_a_take_could_not_be_recovered(library, capsys):
    folder = create_take_dir(make_tape(library), 1)
    (folder / RECORD_FILE).write_text("{half")

    assert main(["status"]) == 0

    out, err = capsys.readouterr()
    assert err.startswith("warning: tape 002 take 01")
    assert "cannot read the record" in out


@pytest.mark.parametrize("damaged", ["nested", "surrogate"])
def test_status_prints_the_table_despite_a_damaged_record(library, capsys, damaged):
    folder = dead_take(make_tape(library))
    if damaged == "nested":
        nest_calibration(folder, 100_000)
    else:
        damage(folder, notices=[{"kind": "zeros", "at_s": 0, "message": "\udce9"}])

    assert main(["status"]) == 0

    out, err = capsys.readouterr()
    assert "002  needs attention" in out
    assert "error:" not in err


def test_status_of_a_missing_library(library, capsys):
    assert main(["status"]) == 0
    assert "No tapes" in capsys.readouterr().out
    assert not library.exists()


def test_status_reports_a_library_that_is_a_file(library, capsys):
    library.write_text("not a folder")
    assert main(["status"]) == 1
    assert capsys.readouterr().err.startswith("error: ")
