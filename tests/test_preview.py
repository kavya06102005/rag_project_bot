"""Tests for the chunk preview command."""

import pytest

from src.chunking.preview import main


def test_preview_prints_chunks(capsys: pytest.CaptureFixture[str]) -> None:
    main(["data/sample/sample.txt", "--strategy", "sentence"])
    output = capsys.readouterr().out
    assert "sample.txt::sentence::0000" in output
    assert "Riverside College" in output


def test_preview_reports_missing_file(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["missing.txt"])
    assert "File not found" in capsys.readouterr().err
