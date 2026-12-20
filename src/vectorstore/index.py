"""Chunk, embed and store documents.

Usage: python -m src.vectorstore.index data/docs --strategy all --reset
"""

import argparse
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from src.chunking import STRATEGIES, get_chunker
from src.config import CHROMA_DIR
from src.embeddings import Embedder
from src.ingestion import DocumentLoadError, load_directory, load_document
from src.models import Document
from src.vectorstore.store import ChunkStore


@dataclass(frozen=True)
class IndexReport:
    """Statistics from indexing a set of documents with one strategy.

    ``seconds`` covers chunking, embedding and storing. ``truncated`` counts
    chunks whose endings the embedding model could not read.
    """

    strategy: str
    chunk_count: int
    average_length: float
    truncated: int
    seconds: float


def index_documents(
    documents: Sequence[Document], strategy: str, embedder: Embedder, store: ChunkStore
) -> IndexReport:
    """Index documents with one strategy, replacing their earlier versions."""
    chunker = get_chunker(strategy, embedder.embed)
    embedder.embed(["warm up"])  # Keep model loading out of the timing.
    texts: list[str] = []
    started = time.perf_counter()
    for document in documents:
        chunks = chunker.chunk(document)
        document_texts = [chunk.text for chunk in chunks]
        store.replace_document(document.doc_id, chunks, embedder.embed(document_texts))
        texts.extend(document_texts)
    seconds = time.perf_counter() - started
    return IndexReport(
        strategy=strategy,
        chunk_count=len(texts),
        average_length=sum(map(len, texts)) / len(texts) if texts else 0.0,
        truncated=embedder.count_truncated(texts),
        seconds=seconds,
    )


def main(argv: list[str] | None = None) -> None:
    """Run the command-line indexer."""
    parser = argparse.ArgumentParser(description="Index documents for each chunking strategy")
    parser.add_argument("path", type=Path, help="a document or a folder of documents")
    parser.add_argument("--strategy", choices=["all", *STRATEGIES], default="all")
    parser.add_argument("--reset", action="store_true", help="empty the chosen collections first")
    parser.add_argument("--db", type=Path, default=CHROMA_DIR, help="ChromaDB folder")
    args = parser.parse_args(argv)

    try:
        documents = load_directory(args.path) if args.path.is_dir() else [load_document(args.path)]
    except DocumentLoadError as error:
        parser.error(str(error))
    if not documents:
        parser.error(f"No PDF, DOCX or TXT files in {args.path}")

    embedder = Embedder()
    print(f"Indexing {len(documents)} document(s) into {args.db}")
    print(f"{'strategy':<15}{'chunks':>8}{'avg chars':>11}{'truncated':>11}{'seconds':>9}")
    for strategy in STRATEGIES if args.strategy == "all" else [args.strategy]:
        store = ChunkStore(strategy, args.db)
        if args.reset:
            store.reset()
        report = index_documents(documents, strategy, embedder, store)
        print(
            f"{report.strategy:<15}{report.chunk_count:>8}{report.average_length:>11.0f}"
            f"{report.truncated:>11}{report.seconds:>9.2f}"
        )


if __name__ == "__main__":
    main()
