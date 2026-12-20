"""Behaviour specific to each chunking strategy."""

import numpy as np
import pytest

from src.chunking.fixed import FixedSizeChunker
from src.chunking.recursive import RecursiveChunker
from src.chunking.semantic import SemanticChunker, adjacent_similarities
from src.chunking.sentence import SentenceChunker
from src.chunking.sentences import split_sentences
from src.ingestion.headings import detect_headings
from src.models import Document
from tests.conftest import fake_embed


def document(text: str) -> Document:
    return Document("doc.txt", text, headings=detect_headings(text))


def sentences(text: str) -> list[str]:
    return [text[start:end].strip() for start, end in split_sentences(text)]


def test_fixed_cuts_at_exact_size() -> None:
    chunks = FixedSizeChunker(4).chunk(document("abcdefghij"))
    assert [chunk.text for chunk in chunks] == ["abcd", "efgh", "ij"]


def test_overlap_is_exact_and_has_no_redundant_tail() -> None:
    chunks = FixedSizeChunker(800, 150).chunk(document("x" * 1450))
    assert [(c.start_char, c.end_char) for c in chunks] == [(0, 800), (650, 1450)]


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (10, 10), (10, -1)])
def test_fixed_rejects_invalid_settings(size: int, overlap: int) -> None:
    with pytest.raises(ValueError, match="must be"):
        FixedSizeChunker(size, overlap)


def test_recursive_never_mixes_sections() -> None:
    text = "# Title\n\n## Cats\n\nCats sleep.\n\n## Engines\n\nEngines run."
    chunks = RecursiveChunker(500).chunk(document(text))
    assert [c.text for c in chunks] == [
        "# Title\n\n## Cats\n\nCats sleep.",
        "## Engines\n\nEngines run.",
    ]


def test_recursive_prefers_paragraph_breaks() -> None:
    first, second = "First one. " * 5, "Second one. " * 5
    chunks = RecursiveChunker(70).chunk(document(f"{first.strip()}\n\n{second.strip()}"))
    assert [c.text for c in chunks] == [first.strip(), second.strip()]


def test_recursive_keeps_heading_with_long_paragraph() -> None:
    chunks = RecursiveChunker(60).chunk(document("# Cats\n\n" + "Cats sleep a lot. " * 8))
    assert chunks[0].text.startswith("# Cats\n\nCats sleep")


def test_sentence_groups_k_sentences() -> None:
    chunks = SentenceChunker(2).chunk(document("One. Two. Three. Four. Five."))
    assert [c.text for c in chunks] == ["One. Two.", "Three. Four.", "Five."]


def test_sentence_respects_size_cap_before_k() -> None:
    chunks = SentenceChunker(5, max_chunk_size=12).chunk(document("Aaaa a. Bbbb b. Cccc c."))
    assert [c.text for c in chunks] == ["Aaaa a.", "Bbbb b.", "Cccc c."]


def test_semantic_splits_where_topic_changes() -> None:
    text = "A cat naps. The cat purrs. An engine hums. The engine stops."
    chunks = SemanticChunker(fake_embed, 0.5, min_chunk_size=0).chunk(document(text))
    assert [c.text for c in chunks] == [
        "A cat naps. The cat purrs.",
        "An engine hums. The engine stops.",
    ]


def test_semantic_minimum_size_prevents_fragments() -> None:
    text = "A cat naps. An engine hums. The cat purrs."
    chunks = SemanticChunker(fake_embed, 0.5, min_chunk_size=20).chunk(document(text))
    assert [c.text for c in chunks] == ["A cat naps. An engine hums.", "The cat purrs."]


def test_adjacent_similarities_handles_zero_vectors() -> None:
    similarities = adjacent_similarities([[1, 0], [2, 0], [0, 3], [0, 0]])
    np.testing.assert_allclose(similarities, [1, 0, 0])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Dr. Rao left. She ran!", ["Dr. Rao left.", "She ran!"]),
        ("Pi is 3.14 today. Yes.", ["Pi is 3.14 today.", "Yes."]),
        ("Use tools, e.g. Python. Go.", ["Use tools, e.g. Python.", "Go."]),
        ("Open at 8 a.m. on Monday. Ok.", ["Open at 8 a.m. on Monday.", "Ok."]),
        ("See Fig. 2 now. Say no. Then go.", ["See Fig. 2 now.", "Say no.", "Then go."]),
        ("J. Smith wrote it.", ["J. Smith wrote it."]),
        ("It ended in 2020. Then?", ["It ended in 2020.", "Then?"]),
        ("1. Install it.\n2. Run it.", ["1. Install it.", "2. Run it."]),
        ('He said "Stop." Then left.', ['He said "Stop."', "Then left."]),
        ("No full stop\n\nNew paragraph", ["No full stop", "New paragraph"]),
        ("पहला वाक्य। दूसरा वाक्य।", ["पहला वाक्य।", "दूसरा वाक्य।"]),
    ],
)
def test_sentence_splitter(text: str, expected: list[str]) -> None:
    assert sentences(text) == expected
