"""Common interface for all chunking strategies."""

from abc import ABC, abstractmethod

from src.chunking.spans import Span, trim_span
from src.models import Chunk, Document


class BaseChunker(ABC):
    """Base class for chunkers.

    A strategy only decides where to cut, by returning character spans. This
    class builds the chunks, so every strategy gets identical offset, ID and
    page handling.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique strategy name, stored on each chunk."""

    @abstractmethod
    def split(self, document: Document) -> list[Span]:
        """Return the (start, end) ranges of the chunks, in order."""

    def chunk(self, document: Document) -> list[Chunk]:
        """Split a document into chunks, dropping whitespace-only ones."""
        spans = (trim_span(document.text, span) for span in self.split(document))
        return [
            Chunk(
                chunk_id=f"{document.doc_id}::{self.name}::{index:04d}",
                doc_id=document.doc_id,
                text=document.text[start:end],
                start_char=start,
                end_char=end,
                strategy=self.name,
                page=document.page_at(start),
            )
            for index, (start, end) in enumerate(span for span in spans if span[0] < span[1])
        ]


def require_positive(**values: int) -> None:
    """Raise ValueError if any named setting is below 1."""
    for name, value in values.items():
        if value < 1:
            raise ValueError(f"{name} must be at least 1, got {value}")
