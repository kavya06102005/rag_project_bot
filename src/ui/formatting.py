"""Pure formatting helpers for the UI, kept separate so they are easy to test."""

import re
from typing import Any

_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|>~<$])")


def escape_markdown(text: str) -> str:
    """Show document text literally instead of letting Markdown format it."""
    return _MARKDOWN_SPECIAL.sub(r"\\\1", text)


def location(doc_id: str, page: int | None, start: int, end: int) -> str:
    """A readable place in a document, such as "guide.pdf, page 3, characters 10-80"."""
    page_text = f", page {page}" if page is not None else ""
    return f"{doc_id}{page_text}, characters {start}-{end}"


def results_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn a results record into table rows, one per strategy."""
    k = record["k"]
    cutoffs = sorted({c for c in (1, 3, k) if c <= k})
    rows = []
    for strategy in record["strategies"]:
        low, high = strategy[f"hit@{k}_ci95"]
        index = strategy["index"]
        rows.append(
            {
                "strategy": strategy["strategy"],
                **{f"Hit@{c}": f"{strategy[f'hit@{c}']:.0%}" for c in cutoffs},
                "95% CI": f"{low:.0%}-{high:.0%}",
                "MRR": round(strategy["mrr"], 3),
                "coverage": f"{strategy['evidence_coverage']:.0%}",
                "context chars": round(strategy["avg_context_chars"]),
                "chunks": index["chunk_count"],
                "avg chunk length": round(index["average_length"]),
                "index seconds": round(index["seconds"], 2),
            }
        )
    return rows


def missed_by_all(record: dict[str, Any]) -> list[str]:
    """IDs of questions that no strategy retrieved."""
    per_strategy = [s["questions"] for s in record["strategies"]]
    if not per_strategy:
        return []
    return [
        question["example_id"]
        for i, question in enumerate(per_strategy[0])
        if all(questions[i]["rank"] is None for questions in per_strategy)
    ]
