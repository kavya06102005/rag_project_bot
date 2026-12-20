"""Strategy 3: structure-aware splitting."""

import re

from src.chunking.base import BaseChunker, require_positive
from src.chunking.sentences import split_sentences
from src.chunking.spans import Span, hard_split, merge_spans
from src.config import DEFAULT_CHUNKING
from src.models import Document

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


class RecursiveChunker(BaseChunker):
    """Split on headings, then paragraphs, then sentences.

    Each finer level is used only when a piece is still too large. Small
    neighbouring pieces are then joined, but never across a heading, so a chunk
    stays within one section.
    """

    def __init__(self, chunk_size: int = DEFAULT_CHUNKING.chunk_size) -> None:
        """Configure the maximum chunk size, in characters."""
        require_positive(chunk_size=chunk_size)
        self.chunk_size = chunk_size

    @property
    def name(self) -> str:
        """Strategy name."""
        return "recursive"

    def split(self, document: Document) -> list[Span]:
        """Split each section separately."""
        spans: list[Span] = []
        for section in self._sections(document):
            spans.extend(merge_spans(self._split_section(document, section), self.chunk_size))
        return spans

    def _sections(self, document: Document) -> list[Span]:
        """Cut before each heading, keeping a heading with no body with the next."""
        text = document.text
        starts = [0]
        previous_end = 0
        for heading in document.headings:
            if text[previous_end : heading.start_char].strip():
                starts.append(heading.start_char)
            previous_end = heading.end_char
        return list(zip(starts, [*starts[1:], len(text)], strict=True))

    def _split_section(self, document: Document, section: Span) -> list[Span]:
        """Break a section into pieces that each fit in chunk_size."""
        if section[1] - section[0] <= self.chunk_size:
            return [section]
        pieces: list[Span] = []
        for paragraph in self._paragraphs(document, section):
            if paragraph[1] - paragraph[0] <= self.chunk_size:
                pieces.append(paragraph)
                continue
            for sentence in split_sentences(document.text, *paragraph):
                pieces.extend(hard_split(document.text, sentence, self.chunk_size))
        return pieces

    def _paragraphs(self, document: Document, section: Span) -> list[Span]:
        """Split at blank lines, keeping each heading with the text below it."""
        heading_ends = {heading.end_char for heading in document.headings}
        cuts = [
            match.end()
            for match in _PARAGRAPH_BREAK.finditer(document.text, *section)
            if match.start() not in heading_ends
        ]
        return list(zip([section[0], *cuts], [*cuts, section[1]], strict=True))
