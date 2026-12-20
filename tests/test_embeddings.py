"""Tests against the real MiniLM model. Run with: pytest -m model"""

from pathlib import Path

import numpy as np
import pytest

from src.chunking import STRATEGIES
from src.embeddings import Embedder
from src.ingestion import load_document
from src.vectorstore import ChunkStore
from src.vectorstore.index import index_documents

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def embedder() -> Embedder:
    return Embedder()


def test_vectors_are_unit_length_and_meaningful(embedder: Embedder) -> None:
    cat, kitten, tax = embedder.embed(["A cat sleeps", "A kitten naps", "Pay income tax"])
    assert cat.shape == (384,)
    assert np.linalg.norm(cat) == pytest.approx(1, abs=1e-4)
    assert cat @ kitten > cat @ tax


def test_count_truncated(embedder: Embedder) -> None:
    assert embedder.count_truncated(["short", "word " * 400]) == 1
    assert embedder.count_truncated([]) == 0


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_real_search_finds_the_answer(embedder: Embedder, tmp_path: Path, strategy: str) -> None:
    store = ChunkStore(strategy, tmp_path)
    index_documents([load_document("data/sample/sample.txt")], strategy, embedder, store)
    results = store.search(embedder.embed(["What is the fine for a late book?"])[0], k=1)
    assert "5 rupees per day" in results[0].chunk.text
