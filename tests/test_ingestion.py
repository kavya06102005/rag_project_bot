"""Tests for cleaning, heading detection and file loading."""

from pathlib import Path

import docx
import pytest
from fpdf import FPDF

from src.ingestion import DocumentLoadError, load_directory, load_document
from src.ingestion.cleaning import clean_text
from src.ingestion.headings import detect_headings


def write_pdf(path: Path, pages: list[str]) -> Path:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 8, text)
    pdf.output(str(path))
    return path


def test_clean_text_normalises_but_keeps_paragraphs() -> None:
    raw = "\ufeffThe\u00a0 ﬁrst\tline \r\nnext\r\n\r\n\r\n\r\nNew\x00 para\u00ad.  "
    assert clean_text(raw) == "The first line\nnext\n\nNew para."


def test_detect_headings_finds_common_styles() -> None:
    text = "# Guide\n\n1. Scope\nBody text.\n2.1 Details\nMore.\n\nCHAPTER TWO\n\nChapter 3"
    found = [(h.level, text[h.start_char : h.end_char]) for h in detect_headings(text)]
    assert found == [
        (1, "# Guide"),
        (1, "1. Scope"),
        (2, "2.1 Details"),
        (1, "CHAPTER TWO"),
        (1, "Chapter 3"),
    ]


def test_detect_headings_ignores_body_text() -> None:
    assert detect_headings("We counted\n12 Monkeys in the zoo\n\n3. Wash your hands.") == ()


def test_pdf_records_pages_and_skips_blank_ones(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "a.pdf", ["Cats sleep.", "", "Engines run."])
    document = load_document(path)
    assert document.doc_id == "a.pdf"
    assert document.text == "Cats sleep.\nEngines run."
    assert document.page_at(0) == 1
    assert document.page_at(document.text.index("Engines")) == 3
    assert document.page_at(len(document.text) - 1) == 3


def test_pdf_without_text_mentions_ocr(tmp_path: Path) -> None:
    with pytest.raises(DocumentLoadError, match="OCR"):
        load_document(write_pdf(tmp_path / "scan.pdf", [""]))


def test_docx_keeps_order_headings_and_tables(tmp_path: Path) -> None:
    source = docx.Document()
    source.add_heading("Guide", level=0)
    source.add_heading("Fees", level=2)
    source.add_paragraph("See the table.")
    table = source.add_table(rows=2, cols=2)
    for cell, value in zip(table._cells, ["Item", "Cost", "Late fine", "5"], strict=True):
        cell.text = value
    source.add_paragraph("The end.")
    path = tmp_path / "a.docx"
    source.save(str(path))

    document = load_document(path)
    assert document.text == (
        "Guide\n\nFees\n\nSee the table.\n\nItem | Cost\nLate fine | 5\n\nThe end."
    )
    found = [(h.level, document.text[h.start_char : h.end_char]) for h in document.headings]
    assert found == [(1, "Guide"), (2, "Fees")]
    assert document.page_at(0) is None


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_txt_encodings(tmp_path: Path, encoding: str) -> None:
    path = tmp_path / "a.TXT"
    path.write_bytes("Café costs €5".encode(encoding))
    assert load_document(path).text == "Café costs €5"


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("bad.pdf", b"not a pdf", "could not read"),
        ("bad.docx", b"not a docx", "could not read"),
        ("empty.txt", b"  \n ", "no text"),
        ("data.csv", b"a,b", "unsupported"),
    ],
)
def test_bad_files_give_clear_errors(
    tmp_path: Path, name: str, content: bytes, message: str
) -> None:
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(DocumentLoadError, match=message):
        load_document(path)


def test_missing_file() -> None:
    with pytest.raises(DocumentLoadError, match="not found"):
        load_document("missing.txt")


def test_load_directory_rejects_duplicate_names(tmp_path: Path) -> None:
    (tmp_path / "b.txt").write_text("B")
    (tmp_path / "a.txt").write_text("A")
    (tmp_path / "notes.csv").write_text("ignored")
    assert [d.doc_id for d in load_directory(tmp_path)] == ["a.txt", "b.txt"]
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.txt").write_text("Other")
    with pytest.raises(DocumentLoadError, match="Duplicate filename"):
        load_directory(tmp_path)
