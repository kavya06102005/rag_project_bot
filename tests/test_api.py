"""Tests for the HTTP API, using the fake embedder and a mocked Claude API (no cost)."""

import shutil
import typing
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from src.api.app import Settings, create_app
from src.api.schemas import Strategy
from src.chunking import STRATEGIES
from src.rag import AnswerGenerator
from src.vectorstore import ChunkStore
from tests.conftest import FakeEmbedder
from tests.test_rag import cite, message, replying, text

SAMPLE = Path("data/sample/sample.txt")


def unused_generator() -> AnswerGenerator:
    raise AssertionError("Claude must not be called in this test")


def make_client(
    tmp_path: Path,
    generator_factory: Callable[[], AnswerGenerator] = unused_generator,
    max_upload_bytes: int = 1024 * 1024,
) -> TestClient:
    settings = Settings(
        docs_dir=tmp_path / "docs",
        chroma_dir=tmp_path / "db",
        eval_set=tmp_path / "eval_set.jsonl",
        eval_db=tmp_path / "eval_db",
        results_dir=tmp_path / "results",
        max_upload_bytes=max_upload_bytes,
    )
    app = create_app(settings, FakeEmbedder(), generator_factory)  # type: ignore[arg-type]
    return TestClient(app)


def upload(client: TestClient, name: str, content: bytes) -> httpx.Response:
    return client.post("/upload", files={"file": (name, content)})


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return make_client(tmp_path)


def test_health_and_strategies(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/strategies").json() == list(STRATEGIES)
    assert typing.get_args(Strategy) == STRATEGIES


def test_upload_indexes_every_strategy_and_replaces(client: TestClient, tmp_path: Path) -> None:
    response = upload(client, "sample.txt", SAMPLE.read_bytes())
    assert response.status_code == 200
    body = response.json()
    assert body["doc_id"] == "sample.txt"
    assert body["pages"] is None
    assert body["replaced"] is False
    assert set(body["chunks"]) == set(STRATEGIES)
    assert all(count > 0 for count in body["chunks"].values())
    assert client.get("/documents").json() == [
        {"doc_id": "sample.txt", "size_bytes": SAMPLE.stat().st_size}
    ]

    again = upload(client, "sample.txt", SAMPLE.read_bytes()).json()
    assert again["replaced"] is True
    assert ChunkStore("fixed", tmp_path / "db").count() == body["chunks"]["fixed"]


@pytest.mark.parametrize(
    ("name", "content", "status", "message"),
    [
        ("notes.csv", b"a,b", 415, "Unsupported file type"),
        (".txt", b"hidden", 422, "needs a name"),
        ("bad.pdf", b"not a pdf", 422, "could not read"),
        ("empty.txt", b"   ", 422, "no text"),
    ],
)
def test_upload_rejects_bad_files_without_saving(
    client: TestClient, name: str, content: bytes, status: int, message: str
) -> None:
    response = upload(client, name, content)
    assert response.status_code == status
    assert message in response.json()["detail"]
    assert client.get("/documents").json() == []


def test_upload_strips_folders_from_the_name(client: TestClient, tmp_path: Path) -> None:
    assert upload(client, "../../evil.txt", b"Hello there.").json()["doc_id"] == "evil.txt"
    assert (tmp_path / "docs" / "evil.txt").is_file()


def test_upload_size_limit(tmp_path: Path) -> None:
    response = upload(make_client(tmp_path, max_upload_bytes=10), "big.txt", b"x" * 11)
    assert response.status_code == 413


def test_upload_rejects_name_used_in_subfolder(client: TestClient, tmp_path: Path) -> None:
    (tmp_path / "docs" / "old").mkdir(parents=True)
    (tmp_path / "docs" / "old" / "a.txt").write_text("Old.")
    assert upload(client, "a.txt", b"New.").status_code == 409


def test_ask_retrieve_only(client: TestClient) -> None:
    upload(client, "sample.txt", SAMPLE.read_bytes())
    response = client.post(
        "/ask",
        json={"question": "late fine", "strategy": "sentence", "k": 2, "retrieve_only": True},
    )
    assert response.status_code == 200
    body = response.json()
    assert [s["number"] for s in body["sources"]] == [1, 2]
    assert body["sources"][0]["chunk_id"].startswith("sample.txt::sentence::")
    assert body["answer"] is None


def test_ask_returns_cited_answer(tmp_path: Path) -> None:
    generator = replying(message(text("Five rupees a day", cite(0, 0, 11)), text(".")))
    client = make_client(tmp_path, lambda: generator)
    upload(client, "sample.txt", SAMPLE.read_bytes())
    body = client.post("/ask", json={"question": "What is the late fine?", "k": 3}).json()
    assert body["answer"] == "Five rupees a day [1]."
    assert body["supported"] is True
    first = body["sources"][0]
    (citation,) = body["citations"]
    assert citation["number"] == 1
    assert citation["start_char"] == first["start_char"]
    assert citation["quote"] == first["text"][:11]
    assert (body["input_tokens"], body["output_tokens"]) == (50, 9)


def test_ask_reports_api_failure(tmp_path: Path) -> None:
    error = {"type": "error", "error": {"type": "api_error", "message": "overloaded"}}
    client = make_client(tmp_path, lambda: replying(error, 500))
    upload(client, "sample.txt", SAMPLE.read_bytes())
    response = client.post("/ask", json={"question": "Late fine?"})
    assert response.status_code == 502
    assert "500" in response.json()["detail"]


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"question": "Anything?"}, 409),
        ({"question": "   "}, 422),
        ({"question": ""}, 422),
        ({"question": "Q?", "strategy": "magic"}, 422),
        ({"question": "Q?", "k": 0}, 422),
        ({"question": "Q?", "k": 21}, 422),
    ],
)
def test_ask_validation(client: TestClient, body: dict[str, object], status: int) -> None:
    assert client.post("/ask", json=body).status_code == status


def test_eval_run_and_results(client: TestClient, tmp_path: Path) -> None:
    shutil.copy("data/sample/eval_set.jsonl", tmp_path / "eval_set.jsonl")
    upload(client, "sample.txt", SAMPLE.read_bytes())
    response = client.post("/eval", json={"k": 3, "strategies": ["fixed", "recursive", "fixed"]})
    assert response.status_code == 200
    body = response.json()
    run_id = body["run_id"]
    assert body["summary"]
    assert [s["strategy"] for s in body["results"]["strategies"]] == ["fixed", "recursive"]

    (listed,) = client.get("/eval/results").json()
    assert (listed["run_id"], listed["k"], listed["question_count"]) == (run_id, 3, 10)
    assert client.get(f"/eval/results/{run_id}").json()["k"] == 3
    chart = client.get(f"/eval/results/{run_id}/chart")
    assert chart.headers["content-type"] == "image/png"
    assert chart.content.startswith(b"\x89PNG")


@pytest.mark.parametrize("run_id", ["20260101-000000", "..%2Fsecret", "latest"])
def test_eval_result_not_found(client: TestClient, run_id: str) -> None:
    assert client.get(f"/eval/results/{run_id}").status_code == 404


def test_eval_explains_missing_inputs(client: TestClient) -> None:
    response = client.post("/eval", json={})
    assert response.status_code == 422
    assert "Eval set not found" in response.json()["detail"]
    assert client.post("/eval", json={"strategies": []}).status_code == 422
