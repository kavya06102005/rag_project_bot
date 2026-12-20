"""Helpers for working with (start, end) character ranges."""

from collections.abc import Iterable

Span = tuple[int, int]


def trim_span(text: str, span: Span) -> Span:
    """Shrink a span so that it neither starts nor ends with whitespace."""
    start, end = span
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def hard_split(text: str, span: Span, max_size: int) -> list[Span]:
    """Cut an oversized span into pieces, preferring to cut between words."""
    start, end = span
    pieces: list[Span] = []
    while end - start > max_size:
        cut = start + max_size
        # Only look back halfway, so one early space cannot create a tiny piece.
        for position in range(cut - 1, start + max_size // 2, -1):
            if text[position].isspace():
                cut = position + 1
                break
        pieces.append((start, cut))
        start = cut
    pieces.append((start, end))
    return pieces


def merge_spans(spans: Iterable[Span], max_size: int) -> list[Span]:
    """Greedily join neighbouring spans while the result fits in max_size."""
    merged: list[Span] = []
    for start, end in spans:
        if merged and end - merged[-1][0] <= max_size:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged
