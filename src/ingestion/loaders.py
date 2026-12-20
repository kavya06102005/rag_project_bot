"""Loaders that convert PDF, DOCX and TXT files into Document objects."""

import re
from collections.abc import Callable
from pathlib import Path

import docx
from docx.table import Table
from pypdf import PdfReader

from src.ingestion.cleaning import clean_text
from src.ingestion.headings import detect_headings
from src.models import Document, Heading, PageSpan

_DOCX_HEADING_STYLE = re.compile(r"Heading (\d)")


class DocumentLoadError(Exception):
    """Raised when a file cannot be turned into usable text."""


def _load_txt(path: Path) -> Document:
    """Load plain text, trying UTF-8 first and then Windows-1252."""
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        decoded = raw.decode("utf-16")
    else:
        try:
            decoded = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            decoded = raw.decode("cp1252")
    text = clean_text(decoded)
    return Document(path.name, text, headings=detect_headings(text))


def _load_pdf(path: Path) -> Document:
    """Load a PDF, recording which characters came from which page."""
    parts: list[str] = []
    pages: list[PageSpan] = []
    offset = 0
    for number, page in enumerate(PdfReader(path).pages, start=1):
        page_text = clean_text(page.extract_text())
        if not page_text:
            continue
        # A single newline joins pages, so sentences can continue across them.
        end = offset + len(page_text) + 1
        parts.append(page_text)
        pages.append(PageSpan(number, offset, end))
        offset = end
    if not parts:
        raise DocumentLoadError(
            f"{path.name}: no text found. It may be a scanned PDF, which needs OCR first."
        )
    text = "\n".join(parts)
    pages[-1] = PageSpan(pages[-1].page, pages[-1].start_char, len(text))
    return Document(path.name, text, tuple(pages), detect_headings(text))


def _table_text(table: Table) -> str:
    """Flatten a table to one line per row, counting merged cells once."""
    rows: list[str] = []
    for row in table.rows:
        cells = {id(cell._tc): clean_text(cell.text).replace("\n", " ") for cell in row.cells}
        rows.append(" | ".join(cells.values()))
    return "\n".join(rows)


def _docx_heading_level(style_name: str | None) -> int | None:
    """Map a Word style name to a heading level."""
    if style_name == "Title":
        return 1
    match = _DOCX_HEADING_STYLE.match(style_name or "")
    return int(match.group(1)) if match else None


def _load_docx(path: Path) -> Document:
    """Load a Word file, using its real heading styles. It has no page numbers."""
    parts: list[str] = []
    headings: list[Heading] = []
    offset = 0
    for block in docx.Document(str(path)).iter_inner_content():
        if isinstance(block, Table):
            block_text, level = clean_text(_table_text(block)), None
        else:
            block_text = clean_text(block.text)
            level = _docx_heading_level(block.style.name if block.style else None)
        if not block_text:
            continue
        if level is not None:
            headings.append(Heading(level, offset, offset + len(block_text)))
        parts.append(block_text)
        offset += len(block_text) + 2
    return Document(path.name, "\n\n".join(parts), headings=tuple(headings))


_LOADERS: dict[str, Callable[[Path], Document]] = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_txt,
}


SUPPORTED_EXTENSIONS = frozenset(_LOADERS)


def load_document(path: str | Path) -> Document:
    """Load one file, choosing the loader by extension.

    Raises:
        DocumentLoadError: If the file is missing, unsupported, unreadable or empty.
    """
    path = Path(path)
    if not path.is_file():
        raise DocumentLoadError(f"File not found: {path}")
    loader = _LOADERS.get(path.suffix.lower())
    if loader is None:
        supported = ", ".join(sorted(_LOADERS))
        raise DocumentLoadError(f"{path.name}: unsupported file type. Supported: {supported}")
    try:
        document = loader(path)
    except DocumentLoadError:
        raise
    except Exception as error:  # Parsers raise many unrelated types on damaged files.
        raise DocumentLoadError(f"{path.name}: could not read file ({error})") from error
    if not document.text:
        raise DocumentLoadError(f"{path.name}: the file contains no text")
    return document


def load_directory(directory: str | Path) -> list[Document]:
    """Load every supported file under a directory, in path order.

    Raises:
        DocumentLoadError: If the directory is missing, a file fails to load, or
            two files share a name (names are used as document IDs).
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise DocumentLoadError(f"Directory not found: {directory}")
    paths = sorted(p for p in directory.rglob("*") if p.suffix.lower() in _LOADERS and p.is_file())
    seen: dict[str, Path] = {}
    for path in paths:
        if path.name in seen:
            raise DocumentLoadError(f"Duplicate filename: {seen[path.name]} and {path}")
        seen[path.name] = path
    return [load_document(path) for path in paths]
