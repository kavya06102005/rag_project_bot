"""Rule-based heading detection for formats that do not label headings."""

import re

from src.models import Heading

_MAX_HEADING_LENGTH = 80
_MARKDOWN = re.compile(r"(#{1,6})\s+\S")
_NUMBERED = re.compile(r"(\d{1,2}(?:\.\d{1,2})*)\.?\s+[A-Z]")
_NAMED = re.compile(r"(?:Chapter|Section|Appendix)\s+(?:\d+|[A-Z])\b", re.IGNORECASE)


def _heading_level(line: str) -> int | None:
    """Return the heading level of a line, or None for body text."""
    if markdown := _MARKDOWN.match(line):
        return len(markdown.group(1))
    if len(line) > _MAX_HEADING_LENGTH or line.endswith((".", ",", ";", ":", "?", "!")):
        return None
    if numbered := _NUMBERED.match(line):
        return numbered.group(1).count(".") + 1
    is_all_caps = line.isupper() and sum(char.isalpha() for char in line) >= 4
    if _NAMED.match(line) or is_all_caps:
        return 1
    return None


def detect_headings(text: str) -> tuple[Heading, ...]:
    """Find likely headings: markdown, numbered, "Chapter N" and ALL CAPS lines.

    A heading must also follow a blank line, a finished sentence or another
    heading. This rejects wrapped body lines that merely start with a number.
    """
    headings: list[Heading] = []
    offset = 0
    can_start_heading = True
    for line in text.split("\n"):
        level = _heading_level(line) if can_start_heading else None
        if level is not None:
            headings.append(Heading(level, offset, offset + len(line)))
        can_start_heading = level is not None or not line or line.endswith((".", "!", "?", ":"))
        offset += len(line) + 1
    return tuple(headings)
