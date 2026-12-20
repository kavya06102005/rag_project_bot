"""Strategies 1 and 2: fixed-size windows, without and with overlap."""

from src.chunking.base import BaseChunker, require_positive
from src.chunking.spans import Span
from src.config import DEFAULT_CHUNKING
from src.models import Document


class FixedSizeChunker(BaseChunker):
    """Cut every ``chunk_size`` characters, ignoring words and sentences.

    This is the simple baseline. With ``overlap`` above zero, each chunk repeats
    the end of the previous one, so a fact sitting on a cut is less likely to be
    split in half.
    """

    def __init__(self, chunk_size: int = DEFAULT_CHUNKING.chunk_size, overlap: int = 0) -> None:
        """Configure the window size and overlap, in characters."""
        require_positive(chunk_size=chunk_size)
        if not 0 <= overlap < chunk_size:
            raise ValueError(f"overlap must be between 0 and {chunk_size - 1}, got {overlap}")
        self.chunk_size = chunk_size
        self.overlap = overlap

    @property
    def name(self) -> str:
        """Strategy name; overlap makes it a separate strategy."""
        return "fixed_overlap" if self.overlap else "fixed"

    def split(self, document: Document) -> list[Span]:
        """Slide a window over the text."""
        length = len(document.text)
        spans: list[Span] = []
        start = 0
        while start < length:
            end = min(start + self.chunk_size, length)
            spans.append((start, end))
            if end == length:
                break  # Another window would only repeat the overlap.
            start = end - self.overlap
        return spans
