"""FastAPI application.

Run with: uvicorn src.api.app:app --reload
Interactive docs: http://127.0.0.1:8000/docs
"""

import json
import re
import shutil
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse

from src.api.schemas import (
    AskRequest,
    AskResponse,
    CitationOut,
    DocumentInfo,
    EvalRequest,
    EvalResponse,
    EvalRunInfo,
    SourceOut,
    Strategy,
    UploadResponse,
)
from src.chunking import STRATEGIES
from src.config import (
    CHROMA_DIR,
    DOCS_DIR,
    EVAL_CHROMA_DIR,
    EVAL_SET,
    MAX_UPLOAD_MB,
    RESULTS_DIR,
)
from src.embeddings import Embedder
from src.eval.dataset import EvalDataError
from src.eval.run import run_evaluation, summary_line
from src.ingestion import DocumentLoadError, load_document
from src.ingestion.loaders import SUPPORTED_EXTENSIONS
from src.rag import AnswerGenerator, GenerationError, Retriever
from src.rag.ask import load_credentials
from src.vectorstore import ChunkStore
from src.vectorstore.index import index_documents

_RUN_ID = re.compile(r"\d{8}-\d{6}(-\d+)?")
_COPY_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class Settings:
    """Folders and limits; tests point these at temporary folders."""

    docs_dir: Path = DOCS_DIR
    chroma_dir: Path = CHROMA_DIR
    eval_set: Path = EVAL_SET
    eval_db: Path = EVAL_CHROMA_DIR
    results_dir: Path = RESULTS_DIR
    max_upload_bytes: int = MAX_UPLOAD_MB * 1024 * 1024


def _default_generator() -> AnswerGenerator:
    load_credentials()
    return AnswerGenerator()


def create_app(
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    generator_factory: Callable[[], AnswerGenerator] = _default_generator,
) -> FastAPI:
    """Build the app. Dependencies are parameters so tests can replace them."""
    settings = settings or Settings()
    embedder = embedder or Embedder()  # The model loads on first use, not here.
    eval_lock = threading.Lock()
    app = FastAPI(
        title="Document Q&A with RAG",
        description="Upload documents, ask cited questions, and compare chunking strategies.",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        """Check that the server is running."""
        return {"status": "ok"}

    @app.get("/strategies")
    def strategies() -> list[str]:
        """List the chunking strategies."""
        return list(STRATEGIES)

    @app.get("/documents")
    def documents() -> list[DocumentInfo]:
        """List the documents in the documents folder."""
        if not settings.docs_dir.is_dir():
            return []
        return [
            DocumentInfo(doc_id=path.name, size_bytes=path.stat().st_size)
            for path in sorted(settings.docs_dir.rglob("*"))
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]

    @app.post("/upload")
    def upload(file: UploadFile) -> UploadResponse:
        """Save a PDF, DOCX or TXT file and index it with every strategy.

        Uploading a file with an existing name replaces that document.
        """
        doc_id = Path(file.filename or "").name
        if not doc_id or doc_id.startswith("."):
            raise HTTPException(422, "The file needs a name")
        if Path(doc_id).suffix.lower() not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise HTTPException(415, f"Unsupported file type. Supported: {supported}")
        destination = settings.docs_dir / doc_id
        elsewhere = [p for p in settings.docs_dir.rglob(doc_id) if p != destination]
        if elsewhere:
            raise HTTPException(409, f"A document named {doc_id} already exists in a subfolder")

        with tempfile.TemporaryDirectory() as folder:
            temporary = Path(folder) / doc_id
            _save_upload(file, temporary, settings.max_upload_bytes)
            try:
                document = load_document(temporary)
            except DocumentLoadError as error:
                raise HTTPException(422, str(error)) from error
            replaced = destination.exists()
            settings.docs_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(temporary, destination)

        chunks = {
            strategy: index_documents(
                [document], strategy, embedder, ChunkStore(strategy, settings.chroma_dir)
            ).chunk_count
            for strategy in STRATEGIES
        }
        return UploadResponse(
            doc_id=doc_id,
            characters=len(document.text),
            pages=len(document.pages) or None,
            replaced=replaced,
            chunks=chunks,
        )

    @app.post("/ask")
    def ask(request: AskRequest) -> AskResponse:
        """Retrieve the top-k chunks and, unless retrieve_only is set, answer with Claude."""
        question = request.question.strip()
        if not question:
            raise HTTPException(422, "The question is empty")
        store = ChunkStore(request.strategy, settings.chroma_dir)
        sources = Retriever(embedder, store).retrieve(question, request.k)
        if not sources:
            raise HTTPException(409, "Nothing is indexed yet. Upload a document first")
        response = AskResponse(
            question=question,
            strategy=request.strategy,
            sources=[
                SourceOut(
                    number=number,
                    chunk_id=source.chunk.chunk_id,
                    doc_id=source.chunk.doc_id,
                    page=source.chunk.page,
                    start_char=source.chunk.start_char,
                    end_char=source.chunk.end_char,
                    score=source.score,
                    text=source.chunk.text,
                )
                for number, source in enumerate(sources, start=1)
            ],
        )
        if request.retrieve_only:
            return response
        try:
            answer = generator_factory().generate(question, sources)
        except GenerationError as error:
            raise HTTPException(502, str(error)) from error
        return response.model_copy(
            update={
                "answer": answer.text,
                "supported": answer.is_supported,
                "citations": [
                    CitationOut(
                        number=citation.number,
                        doc_id=citation.chunk.doc_id,
                        page=citation.chunk.page,
                        start_char=citation.start_char,
                        end_char=citation.end_char,
                        quote=citation.quote,
                    )
                    for citation in answer.citations
                ],
                "model": answer.model,
                "input_tokens": answer.input_tokens,
                "output_tokens": answer.output_tokens,
            }
        )

    @app.post("/eval")
    def evaluate(request: EvalRequest) -> EvalResponse:
        """Run the retrieval evaluation. Free, but can take minutes on large documents."""
        if not eval_lock.acquire(blocking=False):
            raise HTTPException(409, "An evaluation is already running")
        try:
            result = run_evaluation(
                settings.eval_set,
                settings.docs_dir,
                list(dict.fromkeys(request.strategies)),
                request.k,
                embedder,
                settings.eval_db,
                settings.results_dir,
            )
        except (ValueError, EvalDataError, DocumentLoadError) as error:
            raise HTTPException(422, str(error)) from error
        finally:
            eval_lock.release()
        return EvalResponse(
            run_id=result.json_path.stem,
            summary=summary_line(result.scores, request.k),
            missed_by_all=result.missed_by_all,
            results=result.record,
        )

    @app.get("/eval/results")
    def eval_results() -> list[EvalRunInfo]:
        """List saved evaluation runs, newest first."""
        runs = []
        for path in sorted(settings.results_dir.glob("*.json"), reverse=True):
            if not _RUN_ID.fullmatch(path.stem):
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            runs.append(
                EvalRunInfo(
                    run_id=path.stem,
                    timestamp=record["timestamp"],
                    k=record["k"],
                    question_count=record["question_count"],
                )
            )
        return runs

    @app.get("/eval/results/{run_id}")
    def eval_result(run_id: str) -> dict[str, object]:
        """Return one run's full results."""
        path = _result_path(settings.results_dir, run_id, ".json")
        return json.loads(path.read_text(encoding="utf-8"))

    @app.get("/eval/results/{run_id}/chart", response_class=FileResponse)
    def eval_chart(run_id: str) -> FileResponse:
        """Return one run's comparison chart as a PNG."""
        return FileResponse(_result_path(settings.results_dir, run_id, ".png"))

    return app


def _save_upload(file: UploadFile, path: Path, max_bytes: int) -> None:
    """Copy an upload to disk in pieces, stopping if it is too large."""
    written = 0
    with path.open("wb") as output:
        while piece := file.file.read(_COPY_CHUNK_BYTES):
            written += len(piece)
            if written > max_bytes:
                raise HTTPException(413, f"File is larger than {max_bytes // 1024 // 1024} MB")
            output.write(piece)


def _result_path(results_dir: Path, run_id: str, suffix: str) -> Path:
    """Find a result file, accepting only well-formed run IDs so paths cannot escape."""
    path = results_dir / f"{run_id}{suffix}"
    if not _RUN_ID.fullmatch(run_id) or not path.is_file():
        raise HTTPException(404, f"No evaluation run {run_id!r}")
    return path


app = create_app()

__all__ = ["Settings", "Strategy", "app", "create_app"]
