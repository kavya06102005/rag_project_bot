"""A small rule-based sentence splitter that preserves character offsets."""

import re

from src.chunking.spans import Span

# A paragraph break, or sentence punctuation (plus closing quotes) and a space.
_BOUNDARY = re.compile(r"\n\s*\n|[.!?।]+[\"'”’)\]]*\s+")
_LAST_WORD = re.compile(r"[\w.]+$")
_ABBREVIATIONS = frozenset("dr mr mrs ms prof st vs e.g i.e cf al approx dept".split())
_BEFORE_NUMBER = frozenset("no fig eq sec ch vol pp p".split())


def _is_false_boundary(text: str, match: re.Match[str]) -> bool:
    """Return True if this punctuation does not really end a sentence."""
    if match.group().startswith("\n") or match.end() == len(text):
        return False
    following = text[match.end()]
    if following.islower():
        return True
    if not match.group().startswith(".") or match.group().startswith(".."):
        return False
    # 20 characters is longer than any abbreviation we look for.
    window = text[max(0, match.start() - 20) : match.start()]
    last_word = _LAST_WORD.search(window)
    if last_word is None:
        return False
    word = last_word.group()
    is_initial = len(word) == 1 and word.isupper()
    word_start = match.start() - len(word)
    starts_line = word_start == 0 or text[word_start - 1] == "\n"
    is_list_number = word.isdigit() and starts_line
    is_reference = word.lower() in _BEFORE_NUMBER and following.isdigit()
    return is_initial or is_list_number or is_reference or word.lower() in _ABBREVIATIONS


def split_sentences(text: str, start: int = 0, end: int | None = None) -> list[Span]:
    """Split ``text[start:end]`` into sentence spans.

    Spans are contiguous: each keeps its trailing whitespace, so together they
    cover the whole range and no text is lost.
    """
    end = len(text) if end is None else end
    spans: list[Span] = []
    sentence_start = start
    for match in _BOUNDARY.finditer(text, start, end):
        if not _is_false_boundary(text, match):
            spans.append((sentence_start, match.end()))
            sentence_start = match.end()
    if sentence_start < end:
        spans.append((sentence_start, end))
    return spans
