"""ChromaDB storage with one collection per chunking strategy."""

from collections.abc import Sequence
from pathlib import Path

import chromadb
import numpy as np
import numpy.typing as npt
from chromadb.config import Settings
from chromadb.errors import NotFoundError

from src.config import CHROMA_DIR
from src.models import Chunk, RetrievedChunk


class ChunkStore:
    """The stored chunks of a single strategy."""

    def __init__(self, strategy: str, path: str | Path = CHROMA_DIR) -> None:
        """Open the strategy's collection, creating it if needed."""
        self.strategy = strategy
        self._collection_name = f"chunks_{strategy}"
        self._client = chromadb.PersistentClient(
            path=str(path), settings=Settings(anonymized_telemetry=False)
        )
        self._open()

    def _open(self) -> None:
        self._collection = self._client.get_or_create_collection(
            self._collection_name,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,  # We always supply our own vectors.
        )

    def reset(self) -> None:
        """Delete every chunk of this strategy."""
        try:
            self._client.delete_collection(self._collection_name)
        except NotFoundError:
            pass
        self._open()

    def count(self) -> int:
        """Return the number of stored chunks."""
        return self._collection.count()

    def replace_document(
        self, doc_id: str, chunks: Sequence[Chunk], embeddings: npt.NDArray[np.float32]
    ) -> None:
        """Store a document's chunks, removing any from an earlier version.

        Raises:
            ValueError: If the chunks do not belong here or do not match the embeddings.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(f"Got {len(chunks)} chunks but {len(embeddings)} embeddings")
        if any(c.doc_id != doc_id or c.strategy != self.strategy for c in chunks):
            raise ValueError(f"All chunks must belong to {doc_id!r} and {self.strategy!r}")

        self._collection.delete(where={"doc_id": doc_id})
        batch_size = self._client.get_max_batch_size()
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            self._collection.add(
                ids=[chunk.chunk_id for chunk in batch],
                documents=[chunk.text for chunk in batch],
                embeddings=embeddings[start : start + batch_size],
                metadatas=[_to_metadata(chunk) for chunk in batch],
            )

    def search(self, embedding: npt.NDArray[np.float32], k: int) -> list[RetrievedChunk]:
        """Return up to k chunks, most similar first."""
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        available = self.count()
        if available == 0:
            return []
        result = self._collection.query(query_embeddings=[embedding], n_results=min(k, available))
        rows = zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
            strict=True,
        )
        return [
            RetrievedChunk(
                chunk=Chunk(
                    chunk_id=chunk_id,
                    doc_id=metadata["doc_id"],
                    text=text,
                    start_char=metadata["start_char"],
                    end_char=metadata["end_char"],
                    strategy=self.strategy,
                    page=metadata.get("page"),
                ),
                score=1 - distance,
            )
            for chunk_id, text, metadata, distance in rows
        ]


def _to_metadata(chunk: Chunk) -> dict[str, str | int]:
    """Convert chunk fields to metadata; Chroma cannot store None, so omit it."""
    metadata: dict[str, str | int] = {
        "doc_id": chunk.doc_id,
        "start_char": chunk.start_char,
        "end_char": chunk.end_char,
    }
    if chunk.page is not None:
        metadata["page"] = chunk.page
    return metadata
