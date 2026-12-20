"""Request and response bodies for the API."""

from typing import Literal

from pydantic import BaseModel, Field

from src.config import DEFAULT_STRATEGY, DEFAULT_TOP_K

Strategy = Literal["fixed", "fixed_overlap", "recursive", "sentence", "semantic"]
MAX_K = 20


class DocumentInfo(BaseModel):
    """A document in the documents folder."""

    doc_id: str
    size_bytes: int


class UploadResponse(BaseModel):
    """The result of uploading and indexing a document."""

    doc_id: str
    characters: int
    pages: int | None = Field(description="None for formats without pages (DOCX, TXT)")
    replaced: bool = Field(description="Whether a document with this name already existed")
    chunks: dict[str, int] = Field(description="Chunk count for each strategy")


class AskRequest(BaseModel):
    """A question about the indexed documents."""

    question: str = Field(min_length=1, max_length=2000)
    strategy: Strategy = DEFAULT_STRATEGY
    k: int = Field(default=DEFAULT_TOP_K, ge=1, le=MAX_K)
    retrieve_only: bool = Field(default=False, description="Skip Claude; no API cost")


class SourceOut(BaseModel):
    """A retrieved chunk; ``number`` matches the [n] markers in the answer."""

    number: int
    chunk_id: str
    doc_id: str
    page: int | None
    start_char: int
    end_char: int
    score: float
    text: str


class CitationOut(BaseModel):
    """An exact passage supporting the answer; offsets are in the original document."""

    number: int
    doc_id: str
    page: int | None
    start_char: int
    end_char: int
    quote: str


class AskResponse(BaseModel):
    """Retrieved sources and, unless ``retrieve_only`` was set, Claude's answer."""

    question: str
    strategy: Strategy
    sources: list[SourceOut]
    answer: str | None = None
    supported: bool | None = Field(default=None, description="Whether the answer cites a source")
    citations: list[CitationOut] = []
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class EvalRequest(BaseModel):
    """Settings for an evaluation run."""

    k: int = Field(default=5, ge=1, le=MAX_K)
    strategies: list[Strategy] = Field(
        default=["fixed", "fixed_overlap", "recursive", "sentence", "semantic"], min_length=1
    )


class EvalRunInfo(BaseModel):
    """A saved evaluation run."""

    run_id: str
    timestamp: str
    k: int
    question_count: int


class EvalResponse(BaseModel):
    """A finished evaluation run."""

    run_id: str
    summary: str
    missed_by_all: list[str]
    results: dict[str, object] = Field(description="Same content as results/<run_id>.json")
