"""Retrieval metrics based on character overlap with the evidence."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from src.chunking.spans import Span
from src.models import Chunk


def overlaps(chunk: Chunk, doc_id: str, spans: Sequence[Span]) -> bool:
    """Whether a chunk shares at least one character with any evidence span."""
    return chunk.doc_id == doc_id and any(
        chunk.start_char < end and start < chunk.end_char for start, end in spans
    )


def first_hit_rank(chunks: Sequence[Chunk], doc_id: str, spans: Sequence[Span]) -> int | None:
    """Rank (from 1) of the first chunk that overlaps the evidence, or None."""
    for rank, chunk in enumerate(chunks, start=1):
        if overlaps(chunk, doc_id, spans):
            return rank
    return None


def evidence_coverage(chunks: Sequence[Chunk], doc_id: str, spans: Sequence[Span]) -> float:
    """Fraction of the evidence contained in the chunks together.

    A hit only needs one shared character, so this is the stricter measure. If
    the evidence occurs more than once, the best-covered copy counts.
    """
    best = 0.0
    for start, end in spans:
        covered: set[int] = set()
        for chunk in chunks:
            if chunk.doc_id == doc_id:
                covered.update(range(max(start, chunk.start_char), min(end, chunk.end_char)))
        best = max(best, len(covered) / (end - start))
    return best


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion.

    It shows how much a hit rate could change with a different set of questions.
    Unlike the simple ±2 standard errors, it stays within 0-1 for small samples.
    """
    if total == 0:
        return (0.0, 1.0)
    rate = successes / total
    denominator = 1 + z**2 / total
    centre = (rate + z**2 / (2 * total)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / total + z**2 / (4 * total**2)) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


@dataclass(frozen=True)
class QuestionResult:
    """How one question fared with one strategy."""

    example_id: str
    rank: int | None
    coverage: float
    context_chars: int


@dataclass(frozen=True)
class StrategyScores:
    """Aggregated retrieval metrics for one strategy at top-k."""

    strategy: str
    k: int
    questions: tuple[QuestionResult, ...]

    def hits(self, cutoff: int) -> int:
        """Number of questions with a hit in the top ``cutoff`` chunks."""
        return sum(q.rank is not None and q.rank <= cutoff for q in self.questions)

    def hit_rate(self, cutoff: int) -> float:
        """Share of questions with a hit in the top ``cutoff`` chunks."""
        return self.hits(cutoff) / len(self.questions)

    def hit_interval(self, cutoff: int) -> tuple[float, float]:
        """95% confidence interval for ``hit_rate(cutoff)``."""
        return wilson_interval(self.hits(cutoff), len(self.questions))

    @property
    def mrr(self) -> float:
        """Mean reciprocal rank: 1 for a hit at rank 1, 0.5 at rank 2, 0 for a miss."""
        return sum(1 / q.rank for q in self.questions if q.rank) / len(self.questions)

    @property
    def coverage(self) -> float:
        """Average share of the evidence found in the top-k chunks."""
        return sum(q.coverage for q in self.questions) / len(self.questions)

    @property
    def context_chars(self) -> float:
        """Average characters retrieved per question: what the LLM must read."""
        return sum(q.context_chars for q in self.questions) / len(self.questions)
