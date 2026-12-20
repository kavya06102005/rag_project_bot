"""Core data types shared by every stage of the pipeline.

All offsets are half-open character ranges into ``Document.text``.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PageSpan:
    """The character range covered by one page (numbered from 1)."""

    page: int
    start_char: int
    end_char: int


@dataclass(frozen=True)
class Heading:
    """The character range of a heading; level 1 is the most important."""

    level: int
    start_char: int
    end_char: int


@dataclass(frozen=True)
class Document:
    """A loaded document as one cleaned string plus its structure.

    Attributes:
        doc_id: Unique, readable identifier (the filename).
        text: Cleaned text that every chunk offset refers to.
        pages: Page ranges in order; empty when the format has no pages.
        headings: Heading ranges in order.
    """

    doc_id: str
    text: str
    pages: tuple[PageSpan, ...] = ()
    headings: tuple[Heading, ...] = ()

    def page_at(self, offset: int) -> int | None:
        """Return the page containing ``offset``, or None if unknown."""
        for span in self.pages:
            if span.start_char <= offset < span.end_char:
                return span.page
        return None


@dataclass(frozen=True)
class Chunk:
    """A slice of a document.

    Invariant: ``chunk.text == document.text[chunk.start_char:chunk.end_char]``.
    ``page`` is the page on which the chunk starts.
    """

    chunk_id: str
    doc_id: str
    text: str
    start_char: int
    end_char: int
    strategy: str
    page: int | None


@dataclass(frozen=True)
class RetrievedChunk:
    """A search result; ``score`` is cosine similarity (higher is better)."""

    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Citation:
    """An exact passage supporting part of an answer.

    ``number`` is the [n] marker in the answer text: the retrieval rank of the
    source chunk. The offsets refer to the original document, not the chunk.
    """

    number: int
    chunk: Chunk
    start_char: int
    end_char: int

    @property
    def quote(self) -> str:
        """The cited text."""
        offset = self.chunk.start_char
        return self.chunk.text[self.start_char - offset : self.end_char - offset]


@dataclass(frozen=True)
class Answer:
    """A generated answer with its evidence and token usage."""

    question: str
    text: str
    citations: tuple[Citation, ...]
    sources: tuple[RetrievedChunk, ...]
    model: str
    input_tokens: int
    output_tokens: int

    @property
    def is_supported(self) -> bool:
        """Whether the answer cites any source."""
        return bool(self.citations)
