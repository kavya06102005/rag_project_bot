"""Strategy 4: groups of whole sentences."""

from src.chunking.base import BaseChunker, require_positive
from src.chunking.sentences import split_sentences
from src.chunking.spans import Span, hard_split
from src.config import DEFAULT_CHUNKING
from src.models import Document


class SentenceChunker(BaseChunker):
    """Group up to K consecutive sentences, within a maximum size."""

    def __init__(
        self,
        sentences_per_chunk: int = DEFAULT_CHUNKING.sentences_per_chunk,
        max_chunk_size: int = DEFAULT_CHUNKING.max_chunk_size,
    ) -> None:
        """Configure K and the maximum chunk size in characters."""
        require_positive(sentences_per_chunk=sentences_per_chunk, max_chunk_size=max_chunk_size)
        self.sentences_per_chunk = sentences_per_chunk
        self.max_chunk_size = max_chunk_size

    @property
    def name(self) -> str:
        """Strategy name."""
        return "sentence"

    def split(self, document: Document) -> list[Span]:
        """Group sentences, starting a new chunk when either limit is reached."""
        groups: list[Span] = []
        count = 0
        for start, end in split_sentences(document.text):
            fits = groups and end - groups[-1][0] <= self.max_chunk_size
            if fits and count < self.sentences_per_chunk:
                groups[-1] = (groups[-1][0], end)
                count += 1
            else:
                groups.append((start, end))
                count = 1
        return [
            piece
            for group in groups
            for piece in hard_split(document.text, group, self.max_chunk_size)
        ]
