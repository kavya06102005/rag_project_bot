"""Tests for storing, searching and indexing chunks, using a fake embedder."""

from pathlib import Path

import pytest

from src.chunking import STRATEGIES
from src.models import Chunk, Document, PageSpan
from src.vectorstore import ChunkStore, index
from src.vectorstore.index import index_documents
from tests.conftest import FakeEmbedder

EMBEDDER = FakeEmbedder()


def make_chunk(text: str, number: int = 0, doc_id: str = "a.txt", page: int | None = None) -> Chunk:
    return Chunk(f"{doc_id}::fixed::{number:04d}", doc_id, text, 0, len(text), "fixed", page)


def put(store: ChunkStore, doc_id: str, *chunks: Chunk) -> None:
    store.replace_document(doc_id, chunks, EMBEDDER.embed([c.text for c in chunks]))


def test_search_returns_best_match_with_all_fields(tmp_path: Path) -> None:
    store = ChunkStore("fixed", tmp_path)
    cat, engine = make_chunk("cat", 0, page=3), make_chunk("engine", 1)
    put(store, "a.txt", engine, cat)
    results = store.search(EMBEDDER.embed(["my cat"])[0], k=10)
    assert [r.chunk for r in results] == [cat, engine]
    assert results[0].score == pytest.approx(1, abs=1e-5)
    assert results[0].score > results[1].score


def test_replacing_a_document_removes_only_its_old_chunks(tmp_path: Path) -> None:
    store = ChunkStore("fixed", tmp_path)
    other = make_chunk("engine", doc_id="b.txt")
    put(store, "a.txt", make_chunk("cat", 0), make_chunk("cat cat", 1))
    put(store, "b.txt", other)
    updated = make_chunk("new cat", 0)
    put(store, "a.txt", updated)
    results = store.search(EMBEDDER.embed(["cat"])[0], k=5)
    assert [r.chunk for r in results] == [updated, other]


def test_data_persists_and_strategies_are_separate(tmp_path: Path) -> None:
    put(ChunkStore("fixed", tmp_path), "a.txt", make_chunk("cat"))
    assert ChunkStore("fixed", tmp_path).count() == 1
    other = ChunkStore("sentence", tmp_path)
    assert other.count() == 0
    assert other.search(EMBEDDER.embed(["cat"])[0], k=1) == []


def test_reset_empties_the_collection(tmp_path: Path) -> None:
    store = ChunkStore("fixed", tmp_path)
    put(store, "a.txt", make_chunk("cat"))
    store.reset()
    assert store.count() == 0


def test_invalid_input_is_rejected_without_losing_data(tmp_path: Path) -> None:
    store = ChunkStore("fixed", tmp_path)
    put(store, "a.txt", make_chunk("cat"))
    with pytest.raises(ValueError, match="1 chunks but 2 embeddings"):
        store.replace_document("a.txt", [make_chunk("cat")], EMBEDDER.embed(["a", "b"]))
    with pytest.raises(ValueError, match="must belong"):
        put(store, "a.txt", make_chunk("cat", doc_id="b.txt"))
    with pytest.raises(ValueError, match="k must be"):
        store.search(EMBEDDER.embed(["cat"])[0], k=0)
    assert store.count() == 1


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_index_documents_keeps_offsets_and_is_repeatable(tmp_path: Path, strategy: str) -> None:
    text = "The cat sleeps. " * 70 + "The engine runs. " * 70
    document = Document("a.pdf", text, (PageSpan(1, 0, len(text)),))
    store = ChunkStore(strategy, tmp_path)
    report = index_documents([document], strategy, EMBEDDER, store)
    assert index_documents([document], strategy, EMBEDDER, store).chunk_count == report.chunk_count
    results = store.search(EMBEDDER.embed(["engine"])[0], k=100)
    assert store.count() == len(results) == report.chunk_count > 1
    assert "engine" in results[0].chunk.text
    for result in results:
        chunk = result.chunk
        assert chunk.text == text[chunk.start_char : chunk.end_char]
        assert (chunk.strategy, chunk.page) == (strategy, 1)


def test_index_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(index, "Embedder", FakeEmbedder)
    index.main(["data/sample/sample.txt", "--db", str(tmp_path), "--reset"])
    output = capsys.readouterr().out
    for strategy in STRATEGIES:
        assert strategy in output
        assert ChunkStore(strategy, tmp_path).count() > 0
