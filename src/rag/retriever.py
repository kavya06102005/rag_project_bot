"""Find the chunks most relevant to a question."""

from src.config import DEFAULT_TOP_K
from src.embeddings import Embedder
from src.models import RetrievedChunk
from src.vectorstore import ChunkStore


class Retriever:
    """Semantic search over one strategy's chunks."""

    def __init__(self, embedder: Embedder, store: ChunkStore) -> None:
        """Use the same embedder that indexed the store."""
        self._embedder = embedder
        self._store = store

    def retrieve(self, question: str, k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
        """Return up to k chunks, most similar first.

        Raises:
            ValueError: If the question is blank or k is below 1.
        """
        question = question.strip()
        if not question:
            raise ValueError("The question is empty")
        return self._store.search(self._embedder.embed([question])[0], k)
