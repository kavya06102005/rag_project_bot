"""Tests for retrieval and answer generation.

The real Anthropic SDK runs over a mock transport, so requests are built and
responses parsed exactly as in production, without network access or cost.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest
from anthropic import Anthropic, DefaultHttpxClient

from src.models import Chunk, RetrievedChunk
from src.rag import AnswerGenerator, GenerationError, Retriever, ask
from src.vectorstore import ChunkStore
from tests.conftest import FakeEmbedder

FIRST = Chunk("a.pdf::fixed::0", "a.pdf", "Cats sleep. Cats purr.", 100, 122, "fixed", 4)
SECOND = Chunk("b.txt::fixed::0", "b.txt", "Engines hum.", 0, 12, "fixed", None)
SOURCES = [RetrievedChunk(FIRST, 0.9), RetrievedChunk(SECOND, 0.5)]


def cite(document: int, start: int, end: int) -> dict[str, Any]:
    return {
        "type": "char_location",
        "cited_text": SOURCES[document].chunk.text[start:end],
        "document_index": document,
        "document_title": None,
        "file_id": None,
        "start_char_index": start,
        "end_char_index": end,
    }


def text(value: str, *citations: dict[str, Any]) -> dict[str, Any]:
    return {"type": "text", "text": value, "citations": list(citations) or None}


def message(*content: dict[str, Any], stop_reason: str = "end_turn") -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": list(content),
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 50, "output_tokens": 9},
    }


def make_generator(handler: Callable[[httpx2.Request], httpx2.Response]) -> AnswerGenerator:
    http_client = DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    return AnswerGenerator(Anthropic(api_key="test", max_retries=0, http_client=http_client))


def replying(body: dict[str, Any], status: int = 200) -> AnswerGenerator:
    return make_generator(lambda _: httpx2.Response(status, json=body))


def test_request_sends_each_chunk_as_a_citable_document() -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json=message(text("ok")))

    make_generator(handler).generate("Do cats sleep?", SOURCES)
    content = requests[0]["messages"][0]["content"]
    assert [block["type"] for block in content] == ["document", "document", "text"]
    assert content[0]["source"]["data"] == FIRST.text
    assert all(block["citations"] == {"enabled": True} for block in content[:2])
    assert content[2]["text"] == "Do cats sleep?"


def test_citations_become_markers_and_document_offsets() -> None:
    body = message(
        {"type": "thinking", "thinking": "", "signature": "s"},
        text("Summary: "),
        text("engines hum and cats purr", cite(1, 0, 12), cite(0, 12, 22)),
        text(". "),
        text("Cats sleep. ", cite(0, 0, 12), cite(0, 0, 12)),
    )
    answer = replying(body).generate("What?", SOURCES)
    assert answer.text == "Summary: engines hum and cats purr [1] [2]. Cats sleep. [1]"
    found = [(c.number, c.start_char, c.end_char, c.quote) for c in answer.citations]
    assert found == [
        (2, 0, 12, "Engines hum."),
        (1, 112, 122, "Cats purr."),
        (1, 100, 112, "Cats sleep. "),
    ]
    assert answer.is_supported
    assert (answer.input_tokens, answer.output_tokens) == (50, 9)


def test_answer_without_citations_is_flagged() -> None:
    answer = replying(message(text("I could not find the answer."))).generate("What?", SOURCES)
    assert not answer.is_supported
    assert "unsupported" in ask.format_answer(answer)


@pytest.mark.parametrize(
    ("stop_reason", "error"), [("refusal", "declined"), ("max_tokens", "cut off")]
)
def test_incomplete_answers_raise(stop_reason: str, error: str) -> None:
    with pytest.raises(GenerationError, match=error):
        replying(message(text("Par"), stop_reason=stop_reason)).generate("What?", SOURCES)


@pytest.mark.parametrize(
    ("status", "error"),
    [(400, "400.*low credit"), (401, "key is invalid"), (429, "rate limit"), (500, "500")],
)
def test_api_errors_are_readable(status: int, error: str) -> None:
    body = {"type": "error", "error": {"type": "some_error", "message": "low credit"}}
    with pytest.raises(GenerationError, match=error):
        replying(body, status).generate("What?", SOURCES)


def test_connection_error_is_readable() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("offline", request=request)

    with pytest.raises(GenerationError, match="Could not reach"):
        make_generator(handler).generate("What?", SOURCES)


def test_missing_credentials_are_explained(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    client = Anthropic(
        http_client=DefaultHttpxClient(
            transport=httpx2.MockTransport(lambda _: httpx2.Response(500))
        )
    )
    with pytest.raises(GenerationError, match="No Claude API credentials"):
        AnswerGenerator(client).generate("What?", SOURCES)


def test_generate_requires_sources() -> None:
    with pytest.raises(ValueError, match="At least one source"):
        replying(message()).generate("What?", [])


def fill_store(path: Path) -> ChunkStore:
    store = ChunkStore("fixed", path)
    for chunk in (FIRST, SECOND):
        store.replace_document(chunk.doc_id, [chunk], FakeEmbedder().embed([chunk.text]))
    return store


def test_retriever_ranks_and_validates(tmp_path: Path) -> None:
    retriever = Retriever(FakeEmbedder(), fill_store(tmp_path))
    assert [r.chunk for r in retriever.retrieve(" engine? ", k=1)] == [SECOND]
    with pytest.raises(ValueError, match="question is empty"):
        retriever.retrieve("  ")


def test_ask_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fill_store(tmp_path)
    generator = replying(message(text("Cats sleep", cite(0, 0, 12)), text(".")))
    monkeypatch.setattr(ask, "Embedder", FakeEmbedder)
    monkeypatch.setattr(ask, "AnswerGenerator", lambda: generator)
    monkeypatch.setattr(ask, "load_credentials", lambda: None)
    options = ["--strategy", "fixed", "--db", str(tmp_path)]

    ask.main(["Do cats sleep?", *options])
    output = capsys.readouterr().out
    assert "Cats sleep [1]." in output
    assert '[1] a.pdf, page 4, characters 100-112\n      "Cats sleep."' in output

    ask.main(["engine", "--retrieve-only", *options])
    assert capsys.readouterr().out.startswith("[1] score 1.00 | b.txt")


def test_ask_explains_an_empty_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(ask, "Embedder", FakeEmbedder)
    with pytest.raises(SystemExit):
        ask.main(["Anything?", "--db", str(tmp_path)])
    assert "Nothing is indexed yet" in capsys.readouterr().err
