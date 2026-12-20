"""Load the eval set and locate each evidence passage in its document.

Ground truth is a character range, not a chunk ID, because every strategy
produces different chunks.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from src.chunking.spans import Span
from src.models import Document

REQUIRED_FIELDS = ("question", "expected_answer", "doc_id", "evidence_text")


class EvalDataError(Exception):
    """Raised when the eval set is malformed or does not match the documents."""


@dataclass(frozen=True)
class EvalExample:
    """One labelled question. Extra fields in the file, such as notes, are ignored."""

    id: str
    question: str
    expected_answer: str
    doc_id: str
    evidence_text: str


def load_eval_set(path: str | Path) -> list[EvalExample]:
    """Read a JSONL eval set, reporting every problem at once.

    Raises:
        EvalDataError: If the file is missing, empty or has invalid rows.
    """
    path = Path(path)
    if not path.is_file():
        raise EvalDataError(f"Eval set not found: {path}")
    examples: list[EvalExample] = []
    problems: list[str] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            problems.append(f"line {number}: invalid JSON ({error.msg})")
            continue
        if not isinstance(row, dict):
            problems.append(f"line {number}: expected a JSON object")
            continue
        missing = [
            f for f in REQUIRED_FIELDS if not isinstance(row.get(f), str) or not row[f].strip()
        ]
        if missing:
            problems.append(f"line {number}: missing or empty {', '.join(missing)}")
            continue
        example_id = str(row.get("id") or f"q{number:03d}")
        examples.append(EvalExample(example_id, *(row[f].strip() for f in REQUIRED_FIELDS)))
    duplicates = sorted({e.id for e in examples if [x.id for x in examples].count(e.id) > 1})
    if duplicates:
        problems.append(f"duplicate ids: {', '.join(duplicates)}")
    if problems:
        raise EvalDataError(f"Problems in {path}:\n  " + "\n  ".join(problems))
    if not examples:
        raise EvalDataError(f"{path} has no questions")
    return examples


def locate_evidence(text: str, evidence: str) -> list[Span]:
    """Find every place the evidence occurs, allowing whitespace to differ.

    Line breaks in a PDF rarely match a copied passage exactly, so any run of
    whitespace in the evidence matches any run of whitespace in the text.
    """
    pattern = r"\s+".join(re.escape(token) for token in evidence.split())
    if not pattern:
        return []
    return [match.span() for match in re.finditer(pattern, text)]


def resolve_evidence(
    examples: Sequence[EvalExample], documents: Sequence[Document]
) -> dict[str, list[Span]]:
    """Map each example ID to its evidence span(s).

    Raises:
        EvalDataError: Listing every example whose document or evidence is not found.
    """
    by_id = {document.doc_id: document for document in documents}
    spans: dict[str, list[Span]] = {}
    problems: list[str] = []
    for example in examples:
        document = by_id.get(example.doc_id)
        if document is None:
            problems.append(f"{example.id}: document {example.doc_id!r} is not loaded")
            continue
        found = locate_evidence(document.text, example.evidence_text)
        if not found:
            preview = example.evidence_text[:60]
            problems.append(f"{example.id}: evidence not found in {example.doc_id}: {preview!r}")
            continue
        spans[example.id] = found
    if problems:
        raise EvalDataError(
            "Evidence must be copied exactly from the document:\n  " + "\n  ".join(problems)
        )
    return spans
