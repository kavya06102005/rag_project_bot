"""Tests for the eval set, metrics, runner and question drafter."""

import json
import random
from pathlib import Path
from typing import Any

import httpx2
import pytest
from anthropic import Anthropic, DefaultHttpxClient

from src.chunking import STRATEGIES
from src.eval import draft_questions, run
from src.eval.dataset import EvalDataError, load_eval_set, locate_evidence, resolve_evidence
from src.eval.draft_questions import QuestionDrafter, draft_candidates, sample_passages
from src.eval.metrics import (
    QuestionResult,
    StrategyScores,
    evidence_coverage,
    first_hit_rank,
    wilson_interval,
)
from src.ingestion import load_document
from src.models import Chunk, Document
from tests.conftest import FakeEmbedder

SAMPLE_EVAL = Path("data/sample/eval_set.jsonl")
ROW = {"question": "Q?", "expected_answer": "A", "doc_id": "a.txt", "evidence_text": "cats nap"}


def chunk(start: int, end: int, doc_id: str = "a.txt") -> Chunk:
    return Chunk(f"{doc_id}::x::{start}", doc_id, "x" * (end - start), start, end, "x", None)


def write_jsonl(path: Path, *rows: object) -> Path:
    path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows))
    return path


def test_load_eval_set_defaults_ids_and_ignores_extra_fields(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "e.jsonl", ROW, "", {**ROW, "id": "x", "notes": "checked"})
    assert [e.id for e in load_eval_set(path)] == ["q001", "x"]


def test_load_eval_set_reports_every_problem(tmp_path: Path) -> None:
    path = write_jsonl(
        tmp_path / "e.jsonl",
        "{bad json",
        {**ROW, "question": " "},
        "[1]",
        {**ROW, "id": "d"},
        {**ROW, "id": "d"},
    )
    with pytest.raises(EvalDataError) as error:
        load_eval_set(path)
    for expected in (
        "line 1: invalid JSON",
        "line 2: missing or empty question",
        "line 3: expected a JSON object",
        "duplicate ids: d",
    ):
        assert expected in str(error.value)


@pytest.mark.parametrize("content", [None, ""])
def test_load_eval_set_missing_or_empty(tmp_path: Path, content: str | None) -> None:
    path = tmp_path / "e.jsonl"
    if content is not None:
        path.write_text(content)
    with pytest.raises(EvalDataError, match="not found|no questions"):
        load_eval_set(path)


def test_locate_evidence_ignores_whitespace_differences() -> None:
    text = "Cats nap a lot.\nDogs  bark.\nCats nap a lot."
    assert locate_evidence(text, "Dogs bark.") == [(16, 27)]
    assert locate_evidence(text, "nap a\n lot") == [(5, 14), (33, 42)]
    assert locate_evidence(text, "Cats (nap)") == []
    assert locate_evidence(text, "  ") == []


def test_resolve_evidence_lists_all_failures(tmp_path: Path) -> None:
    path = write_jsonl(
        tmp_path / "e.jsonl",
        {**ROW, "id": "ok"},
        {**ROW, "id": "typo", "evidence_text": "cats napped"},
        {**ROW, "id": "nodoc", "doc_id": "b.txt"},
    )
    documents = [Document("a.txt", "My cats nap daily.")]
    examples = load_eval_set(path)
    with pytest.raises(EvalDataError, match=r"(?s)typo: evidence not found.*nodoc: document"):
        resolve_evidence(examples, documents)
    assert resolve_evidence(examples[:1], documents) == {"ok": [(3, 11)]}


def test_sample_eval_set_matches_sample_document() -> None:
    examples = load_eval_set(SAMPLE_EVAL)
    spans = resolve_evidence(examples, [load_document("data/sample/sample.txt")])
    assert len(spans) == len(examples) == 10


def test_hit_rank_needs_same_document_and_overlap() -> None:
    chunks = [chunk(0, 10, "b.txt"), chunk(0, 10), chunk(10, 20), chunk(18, 30)]
    assert first_hit_rank(chunks, "a.txt", [(20, 25)]) == 4  # touching at 20 is not overlap
    assert first_hit_rank(chunks, "a.txt", [(50, 60), (5, 6)]) == 2
    assert first_hit_rank(chunks, "a.txt", [(40, 50)]) is None


def test_evidence_coverage_counts_union_and_best_copy() -> None:
    chunks = [chunk(0, 15), chunk(10, 20), chunk(0, 100, "b.txt")]
    assert evidence_coverage(chunks, "a.txt", [(10, 30)]) == 0.5
    assert evidence_coverage(chunks, "a.txt", [(50, 60), (12, 18)]) == 1.0
    assert evidence_coverage([], "a.txt", [(0, 5)]) == 0.0


def test_wilson_interval() -> None:
    low, high = wilson_interval(8, 10)
    assert low == pytest.approx(0.490, abs=1e-3)
    assert high == pytest.approx(0.943, abs=1e-3)
    assert wilson_interval(10, 10)[1] == 1.0
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_strategy_scores() -> None:
    questions = tuple(
        QuestionResult(str(i), rank, coverage, 100)
        for i, (rank, coverage) in enumerate([(1, 1.0), (2, 0.5), (5, 0.25), (None, 0.0)])
    )
    scores = StrategyScores("fixed", 5, questions)
    assert [scores.hit_rate(c) for c in (1, 3, 5)] == [0.25, 0.5, 0.75]
    assert scores.mrr == pytest.approx((1 + 0.5 + 0.2) / 4)
    assert scores.coverage == pytest.approx(0.4375)
    assert scores.context_chars == 100


@pytest.mark.parametrize(("k", "expected"), [(1, [1]), (2, [1, 2]), (3, [1, 3]), (10, [1, 3, 10])])
def test_cutoffs(k: int, expected: list[int]) -> None:
    assert run.cutoffs_for(k) == expected


def make_scores(name: str, hits: int, total: int = 10) -> StrategyScores:
    ranks = [1] * hits + [None] * (total - hits)
    return StrategyScores(name, 5, tuple(QuestionResult("q", r, 0, 0) for r in ranks))


def test_summary_warns_about_noise() -> None:
    assert "may be noise" in run.summary_line([make_scores("a", 7), make_scores("b", 8)], 5)
    clear = run.summary_line([make_scores("a", 10, 50), make_scores("b", 50, 50)], 5)
    assert clear == "Best: b with 100% Hit@5 (MRR 1.000), vs a 20%."
    tie = run.summary_line([make_scores("a", 8), make_scores("b", 8)], 5)
    assert tie.startswith("Tie: a and b, both 80% Hit@5")


def test_run_command_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(run, "Embedder", FakeEmbedder)
    out = tmp_path / "results"
    run.main(
        ["--k", "3", "--eval", str(SAMPLE_EVAL), "--docs", "data/sample"]
        + ["--out", str(out), "--db", str(tmp_path / "db")]
    )
    output = capsys.readouterr().out
    assert "Warning: with fewer than 20 questions" in output
    assert "Hit@1  Hit@3" in output
    assert "Best:" in output

    (record_path,) = out.glob("*.json")
    record = json.loads(record_path.read_text())
    assert [s["strategy"] for s in record["strategies"]] == list(STRATEGIES)
    assert record["question_count"] == 10
    assert {"hit@1", "hit@3", "mrr", "index"} <= record["strategies"][0].keys()
    assert len(record["strategies"][0]["questions"]) == 10
    assert record_path.with_suffix(".png").stat().st_size > 10_000


def test_run_command_reports_bad_eval_set(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_jsonl(tmp_path / "e.jsonl", {**ROW, "doc_id": "sample.txt"})
    with pytest.raises(SystemExit):
        run.main(["--eval", str(path), "--docs", "data/sample"])
    assert "evidence not found" in capsys.readouterr().err


def test_sample_passages_are_spread_and_whole_sentences() -> None:
    document = load_document("data/sample/sample.txt")
    passages = sample_passages(document, 3, random.Random(0))
    assert len(passages) == 3
    assert all(a[1] <= b[0] for a, b in zip(passages, passages[1:], strict=False))
    for start, end in passages:
        assert 0 < end - start <= 1200
        assert document.text[end - 1] in ".!?" or end == len(document.text)
    assert passages == sample_passages(document, 3, random.Random(0))
    assert sample_passages(Document("e.txt", ""), 3, random.Random(0)) == []


def drafter_replying(*drafts: dict[str, Any]) -> QuestionDrafter:
    replies = iter(drafts)

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        assert body["output_config"]["format"]["type"] == "json_schema"
        message = {
            "id": "msg",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": json.dumps(next(replies))}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 20},
        }
        return httpx2.Response(200, json=message)

    http_client = DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    return QuestionDrafter(Anthropic(api_key="test", max_retries=0, http_client=http_client))


def test_draft_candidates_keeps_only_verifiable_evidence() -> None:
    text = "Cats nap a lot. " * 40 + "Dogs bark loudly. " * 40
    document = Document("pets.txt", text.strip())
    good = {
        "question": "How much do cats nap?",
        "expected_answer": "A lot",
        "evidence_text": "Cats nap a lot.",
    }
    invented = {**good, "evidence_text": "Cats nap all day."}
    empty = {"question": "", "expected_answer": "", "evidence_text": ""}
    drafter = drafter_replying(good, invented, empty)
    candidates, rejected = draft_candidates([document], drafter, 3, seed=1)
    assert [(c.id, c.doc_id, c.evidence_text) for c in candidates] == [
        ("pets-01", "pets.txt", "Cats nap a lot.")
    ]
    assert rejected == 2
    assert (drafter.input_tokens, drafter.output_tokens) == (300, 60)


def test_draft_command_refuses_to_overwrite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "c.jsonl"
    out.write_text("keep me")
    with pytest.raises(SystemExit):
        draft_questions.main(["--docs", "data/sample", "--out", str(out)])
    assert "--overwrite" in capsys.readouterr().err
    assert out.read_text() == "keep me"
