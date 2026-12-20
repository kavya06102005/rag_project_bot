"""Index the documents with each strategy and score retrieval on the eval set.

Usage: python -m src.eval.run --k 5
"""

import argparse
import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from src.chunking import STRATEGIES
from src.chunking.spans import Span
from src.config import (
    DEFAULT_CHUNKING,
    DOCS_DIR,
    EMBEDDING_MODEL,
    EVAL_CHROMA_DIR,
    EVAL_SET,
    RESULTS_DIR,
)
from src.embeddings import Embedder
from src.eval.chart import save_chart
from src.eval.dataset import EvalDataError, EvalExample, load_eval_set, resolve_evidence
from src.eval.metrics import QuestionResult, StrategyScores, evidence_coverage, first_hit_rank
from src.ingestion import DocumentLoadError, load_directory
from src.models import Document
from src.vectorstore import ChunkStore
from src.vectorstore.index import IndexReport, index_documents

MIN_RECOMMENDED_QUESTIONS = 20


def evaluate_strategy(
    strategy: str,
    documents: Sequence[Document],
    examples: Sequence[EvalExample],
    evidence: dict[str, list[Span]],
    embedder: Embedder,
    db: Path,
    k: int,
) -> tuple[StrategyScores, IndexReport]:
    """Rebuild one strategy's index from scratch, then score every question."""
    store = ChunkStore(strategy, db)
    store.reset()
    report = index_documents(documents, strategy, embedder, store)
    question_vectors = embedder.embed([example.question for example in examples])
    results = []
    for example, vector in zip(examples, question_vectors, strict=True):
        chunks = [result.chunk for result in store.search(vector, k)]
        spans = evidence[example.id]
        results.append(
            QuestionResult(
                example_id=example.id,
                rank=first_hit_rank(chunks, example.doc_id, spans),
                coverage=evidence_coverage(chunks, example.doc_id, spans),
                context_chars=sum(len(chunk.text) for chunk in chunks),
            )
        )
    return StrategyScores(strategy, k, tuple(results)), report


def cutoffs_for(k: int) -> list[int]:
    """The ranks to report: 1, 3 and k, as far as k allows."""
    return sorted({cutoff for cutoff in (1, 3, k) if cutoff <= k})


def format_table(
    scores: Sequence[StrategyScores], reports: Sequence[IndexReport], cutoffs: Sequence[int]
) -> str:
    """Build the terminal results table."""
    headers = [
        "strategy",
        *(f"Hit@{c}" for c in cutoffs),
        "95% CI",
        "MRR",
        "coverage",
        "ctx chars",
        "chunks",
        "avg len",
        "index s",
    ]
    top = cutoffs[-1]
    rows = []
    for score, report in zip(scores, reports, strict=True):
        low, high = score.hit_interval(top)
        rows.append(
            [
                score.strategy,
                *(f"{score.hit_rate(c):.0%}" for c in cutoffs),
                f"{low:.0%}-{high:.0%}",
                f"{score.mrr:.3f}",
                f"{score.coverage:.0%}",
                f"{score.context_chars:.0f}",
                str(report.chunk_count),
                f"{report.average_length:.0f}",
                f"{report.seconds:.2f}",
            ]
        )
    widths = [max(len(row[i]) for row in [headers, *rows]) for i in range(len(headers))]
    lines = [
        "  ".join(
            cell.rjust(w) if i else cell.ljust(w)
            for i, (cell, w) in enumerate(zip(row, widths, strict=True))
        )
        for row in [headers, *rows]
    ]
    lines.insert(1, "-" * len(lines[0]))
    return "\n".join(lines)


def summary_line(scores: Sequence[StrategyScores], k: int) -> str:
    """Name the winner, and warn when the gap may be noise."""
    ranked = sorted(scores, key=lambda s: (s.hit_rate(k), s.mrr), reverse=True)
    best = ranked[0]
    tied = [s.strategy for s in ranked if (s.hit_rate(k), s.mrr) == (best.hit_rate(k), best.mrr)]
    if len(tied) > 1:
        return (
            f"Tie: {' and '.join(tied)}, both {best.hit_rate(k):.0%} Hit@{k} (MRR {best.mrr:.3f})."
        )
    line = f"Best: {best.strategy} with {best.hit_rate(k):.0%} Hit@{k} (MRR {best.mrr:.3f})"
    if len(ranked) > 1:
        runner_up = ranked[1]
        line += f", vs {runner_up.strategy} {runner_up.hit_rate(k):.0%}"
        if best.hit_interval(k)[0] <= runner_up.hit_rate(k):
            line += ". The gap is within the 95% interval, so it may be noise"
    return line + "."


def build_record(
    scores: Sequence[StrategyScores],
    reports: Sequence[IndexReport],
    examples: Sequence[EvalExample],
    eval_path: Path,
    k: int,
) -> dict[str, object]:
    """Collect settings, metrics and per-question ranks for the JSON results file."""
    cutoffs = cutoffs_for(k)
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "k": k,
        "eval_set": str(eval_path),
        "eval_set_sha256": hashlib.sha256(eval_path.read_bytes()).hexdigest(),
        "question_count": len(examples),
        "embedding_model": EMBEDDING_MODEL,
        "chunking_config": asdict(DEFAULT_CHUNKING),
        "strategies": [
            {
                "strategy": score.strategy,
                **{f"hit@{c}": score.hit_rate(c) for c in cutoffs},
                f"hit@{k}_ci95": score.hit_interval(k),
                "mrr": score.mrr,
                "evidence_coverage": score.coverage,
                "avg_context_chars": score.context_chars,
                "index": asdict(report),
                "questions": [asdict(q) for q in score.questions],
            }
            for score, report in zip(scores, reports, strict=True)
        ],
    }


@dataclass(frozen=True)
class EvalRun:
    """Everything one evaluation produced."""

    examples: list[EvalExample]
    document_count: int
    scores: list[StrategyScores]
    reports: list[IndexReport]
    record: dict[str, object]
    json_path: Path
    chart_path: Path

    @property
    def missed_by_all(self) -> list[str]:
        """IDs of questions that no strategy retrieved: often a sign of a bad question."""
        return [
            example.id
            for i, example in enumerate(self.examples)
            if all(score.questions[i].rank is None for score in self.scores)
        ]


def _new_stem(out: Path) -> Path:
    """A timestamped path that does not overwrite an earlier run."""
    base = datetime.now().strftime("%Y%m%d-%H%M%S")
    stem, number = out / base, 2
    while stem.with_suffix(".json").exists():
        stem, number = out / f"{base}-{number}", number + 1
    return stem


def run_evaluation(
    eval_path: Path,
    docs_dir: Path,
    strategies: Sequence[str],
    k: int,
    embedder: Embedder,
    db: Path,
    out: Path,
    progress: Callable[[str], None] = lambda _: None,
) -> EvalRun:
    """Evaluate the strategies and save the JSON results and chart.

    Raises:
        ValueError: If k is below 1, a strategy is unknown or there are no documents.
        EvalDataError: If the eval set is invalid or does not match the documents.
        DocumentLoadError: If a document cannot be loaded.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    unknown = sorted(set(strategies) - set(STRATEGIES)) or ([] if strategies else ["(none)"])
    if unknown:
        raise ValueError(f"Unknown strategies: {', '.join(unknown)}")
    examples = load_eval_set(eval_path)
    documents = load_directory(docs_dir)
    if not documents:
        raise ValueError(f"No PDF, DOCX or TXT files in {docs_dir}")
    evidence = resolve_evidence(examples, documents)

    scores, reports = [], []
    for strategy in strategies:
        progress(f"Evaluating {strategy}...")
        score, report = evaluate_strategy(strategy, documents, examples, evidence, embedder, db, k)
        scores.append(score)
        reports.append(report)

    out.mkdir(parents=True, exist_ok=True)
    stem = _new_stem(out)
    record = build_record(scores, reports, examples, eval_path, k)
    json_path, chart_path = stem.with_suffix(".json"), stem.with_suffix(".png")
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    title = f"Retrieval by chunking strategy ({len(examples)} questions, top {k})"
    save_chart(scores, cutoffs_for(k), title, chart_path)
    return EvalRun(examples, len(documents), scores, reports, record, json_path, chart_path)


def main(argv: list[str] | None = None) -> None:
    """Run the full evaluation from the command line."""
    parser = argparse.ArgumentParser(description="Compare chunking strategies on the eval set")
    parser.add_argument("--k", type=int, default=5, help="chunks retrieved per question")
    parser.add_argument("--eval", type=Path, default=EVAL_SET, help="eval set (JSONL)")
    parser.add_argument("--docs", type=Path, default=DOCS_DIR, help="documents folder")
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    parser.add_argument("--out", type=Path, default=RESULTS_DIR, help="results folder")
    parser.add_argument("--db", type=Path, default=EVAL_CHROMA_DIR, help="scratch ChromaDB folder")
    args = parser.parse_args(argv)

    try:
        result = run_evaluation(
            args.eval,
            args.docs,
            args.strategies,
            args.k,
            Embedder(),
            args.db,
            args.out,
            progress=lambda message: print(message, flush=True),
        )
    except (ValueError, EvalDataError, DocumentLoadError) as error:
        parser.error(str(error))

    print()
    print(f"{len(result.examples)} questions, {result.document_count} documents, k={args.k}")
    if len(result.examples) < MIN_RECOMMENDED_QUESTIONS:
        print(
            f"Warning: with fewer than {MIN_RECOMMENDED_QUESTIONS} questions, "
            "differences between strategies are mostly noise."
        )
    print(format_table(result.scores, result.reports, cutoffs_for(args.k)))
    print()
    print(summary_line(result.scores, args.k))
    if result.missed_by_all:
        print(
            f"Missed by every strategy (check these questions): {', '.join(result.missed_by_all)}"
        )
    print(f"Saved {result.json_path} and {result.chart_path}")


if __name__ == "__main__":
    main()
