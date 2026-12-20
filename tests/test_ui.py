"""Tests for the Streamlit UI and its API client.

The UI runs against the real FastAPI app (in process), with the fake embedder and
no Claude client, so nothing is downloaded or billed.
"""

import shutil
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from src.api.app import Settings, create_app
from src.ui.api_client import ApiClient, ApiError
from src.ui.formatting import escape_markdown, location, missed_by_all, results_rows
from tests.conftest import FakeEmbedder
from tests.test_api import unused_generator

SAMPLE = Path("data/sample/sample.txt")
APP_PATH = Path(__file__).resolve().parent.parent / "app_ui.py"


@pytest.fixture
def api(tmp_path: Path) -> ApiClient:
    shutil.copy("data/sample/eval_set.jsonl", tmp_path / "eval_set.jsonl")
    settings = Settings(
        docs_dir=tmp_path / "docs",
        chroma_dir=tmp_path / "db",
        eval_set=tmp_path / "eval_set.jsonl",
        eval_db=tmp_path / "eval_db",
        results_dir=tmp_path / "results",
    )
    app = create_app(settings, FakeEmbedder(), unused_generator)  # type: ignore[arg-type]
    return ApiClient("http://testserver", TestClient(app))


def start_app(client: ApiClient) -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.session_state["api_client"] = client
    return app.run()


def test_formatting_helpers() -> None:
    assert escape_markdown("*a* [1] #x") == r"\*a\* \[1\] \#x"
    assert location("a.pdf", 3, 10, 80) == "a.pdf, page 3, characters 10-80"
    assert location("a.txt", None, 0, 5) == "a.txt, characters 0-5"


def test_client_round_trip_and_results_rows(api: ApiClient) -> None:
    assert api.health()
    assert api.upload("sample.txt", SAMPLE.read_bytes())["doc_id"] == "sample.txt"
    assert api.ask("late fine", "fixed", 2, retrieve_only=True)["sources"]
    run = api.run_eval(3, ["fixed", "semantic"])
    record = api.eval_result(run["run_id"])
    rows = results_rows(record)
    assert [row["strategy"] for row in rows] == ["fixed", "semantic"]
    assert {"Hit@1", "Hit@3", "95% CI", "MRR", "coverage", "chunks"} <= rows[0].keys()
    assert "Hit@5" not in rows[0]
    assert missed_by_all(record) == run["missed_by_all"]
    assert api.eval_chart(run["run_id"]).startswith(b"\x89PNG")


def test_missed_by_all() -> None:
    def strategy(*ranks: int | None) -> dict[str, object]:
        return {"questions": [{"example_id": f"q{i}", "rank": r} for i, r in enumerate(ranks)]}

    record = {"strategies": [strategy(1, None, None), strategy(None, 2, None)]}
    assert missed_by_all(record) == ["q2"]
    assert missed_by_all({"strategies": []}) == []


def test_client_errors_are_readable(api: ApiClient) -> None:
    with pytest.raises(ApiError, match="Nothing is indexed") as error:
        api.ask("Anything?", "fixed", 5, retrieve_only=True)
    assert error.value.status_code == 409
    with pytest.raises(ApiError, match="greater than or equal to 1"):
        api.ask("Q?", "fixed", 0, retrieve_only=True)

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    offline = ApiClient("http://nowhere", httpx.Client(transport=httpx.MockTransport(refuse)))
    with pytest.raises(ApiError, match="Cannot reach the API at http://nowhere"):
        offline.health()


def test_ui_shows_error_when_api_is_down() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    offline = ApiClient("http://nowhere", httpx.Client(transport=httpx.MockTransport(refuse)))
    app = start_app(offline)
    assert not app.exception
    assert "Cannot reach the API" in app.error[0].value


def test_ui_ask_retrieve_only(api: ApiClient) -> None:
    api.upload("sample.txt", SAMPLE.read_bytes())
    app = start_app(api)
    assert not app.exception
    assert app.title[0].value == "Document Q&A with RAG"
    assert app.sidebar.selectbox[0].value == "recursive"
    assert [tab.label for tab in app.tabs] == ["Ask", "Documents", "Evaluation"]

    app.text_input[0].input("What is the fine for a late book?")
    assert app.checkbox[0].value is False  # paid answers are opt-in
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    labels = [expander.label for expander in app.expander]
    assert labels[0].startswith("[1] score")
    assert "sample.txt, characters" in labels[0]
    assert len(labels) == 5


def test_ui_empty_question_and_empty_state(api: ApiClient) -> None:
    app = start_app(api)
    app.button[0].click().run()
    assert app.error[0].value == "Enter a question."
    infos = [info.value for info in app.info]
    assert "No documents yet. Upload some above." in infos
    assert "No evaluation runs yet." in infos


def test_ui_evaluation_tab(api: ApiClient) -> None:
    api.upload("sample.txt", SAMPLE.read_bytes())
    app = start_app(api)
    run_button = next(b for b in app.button if b.label == "Run evaluation (free)")
    run_button.click().run()
    assert not app.exception
    assert app.success[0].value.startswith(("Best:", "Tie:"))
    assert "Saved runs" in [box.label for box in app.selectbox]
    assert len(app.dataframe) == 2  # documents table and results table
