"""Rules that every chunking strategy must follow."""

import pytest

from src.chunking import STRATEGIES, BaseChunker, get_chunker
from src.ingestion import load_document
from src.ingestion.headings import detect_headings
from src.models import Document, PageSpan
from tests.conftest import fake_embed

SAMPLE = load_document("data/sample/sample.txt").text
TEXTS = {
    "sample": SAMPLE,
    "tiny": "Hi",
    "no_spaces": "x" * 3000,
    "one_long_sentence": "word " * 900,
    "unicode": "नमस्ते दुनिया। यह एक परीक्षण है। 😀 Café costs €5! " * 60,
    "heading_only": "# Title",
}


def make_document(text: str) -> Document:
    return Document("doc.txt", text, headings=detect_headings(text))


@pytest.mark.parametrize("text", TEXTS.values(), ids=TEXTS.keys())
def test_chunks_are_exact_slices_within_limits(chunker: BaseChunker, text: str) -> None:
    chunks = chunker.chunk(make_document(text))
    assert chunks
    for chunk in chunks:
        assert chunk.text == text[chunk.start_char : chunk.end_char]
        assert chunk.text.strip() == chunk.text != ""
        assert len(chunk.text) <= 1000


@pytest.mark.parametrize("text", TEXTS.values(), ids=TEXTS.keys())
def test_no_text_is_lost(chunker: BaseChunker, text: str) -> None:
    covered: set[int] = set()
    for chunk in chunker.chunk(make_document(text)):
        covered.update(range(chunk.start_char, chunk.end_char))
    assert [i for i, char in enumerate(text) if not char.isspace() and i not in covered] == []


def test_ids_are_unique_and_repeatable(chunker: BaseChunker) -> None:
    document = make_document(SAMPLE)
    chunks = chunker.chunk(document)
    assert chunks == chunker.chunk(document)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert chunks[0].chunk_id == f"doc.txt::{chunker.name}::0000"


@pytest.mark.parametrize("text", ["", "  \n\n "])
def test_blank_text_gives_no_chunks(chunker: BaseChunker, text: str) -> None:
    assert chunker.chunk(Document("doc.txt", text)) == []


def test_chunk_page_is_where_it_starts(chunker: BaseChunker) -> None:
    text = "a" * 700 + "\n" + "b" * 2000
    document = Document("doc.pdf", text, (PageSpan(1, 0, 701), PageSpan(2, 701, len(text))))
    for chunk in chunker.chunk(document):
        assert chunk.page == (1 if chunk.start_char < 701 else 2)


def test_registry_names_match_strategies() -> None:
    assert [get_chunker(name, fake_embed).name for name in STRATEGIES] == list(STRATEGIES)


def test_registry_rejects_bad_requests() -> None:
    with pytest.raises(ValueError, match="Unknown strategy"):
        get_chunker("magic")
    with pytest.raises(ValueError, match="embedding function"):
        get_chunker("semantic")
