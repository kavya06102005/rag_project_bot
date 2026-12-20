"""Ask a question about the indexed documents.

Usage: python -m src.rag.ask "What is the late fine?" --strategy recursive --k 5
"""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from dotenv import load_dotenv

from src.chunking import STRATEGIES
from src.config import CHROMA_DIR, DEFAULT_STRATEGY, DEFAULT_TOP_K
from src.embeddings import Embedder
from src.models import Answer, Chunk, RetrievedChunk
from src.rag.generator import AnswerGenerator, GenerationError
from src.rag.retriever import Retriever
from src.vectorstore import ChunkStore


def load_credentials() -> None:
    """Load .env, treating a key that was left blank as missing."""
    load_dotenv()
    if os.environ.get("ANTHROPIC_API_KEY") == "":
        del os.environ["ANTHROPIC_API_KEY"]


def _location(chunk: Chunk, start: int, end: int) -> str:
    page = f", page {chunk.page}" if chunk.page is not None else ""
    return f"{chunk.doc_id}{page}, characters {start}-{end}"


def format_sources(sources: Sequence[RetrievedChunk]) -> str:
    """List retrieved chunks with their similarity scores."""
    return "\n\n".join(
        f"[{number}] score {source.score:.2f} | "
        f"{_location(source.chunk, source.chunk.start_char, source.chunk.end_char)}\n"
        f"{source.chunk.text}"
        for number, source in enumerate(sources, start=1)
    )


def format_answer(answer: Answer) -> str:
    """Show the answer, the quotes behind it and the tokens used."""
    lines = [answer.text, ""]
    if answer.is_supported:
        lines.append("Sources:")
    else:
        lines.append("No sources were cited, so treat this answer as unsupported.")
    for citation in sorted(answer.citations, key=lambda c: (c.number, c.start_char)):
        location = _location(citation.chunk, citation.start_char, citation.end_char)
        quote = " ".join(citation.quote.split())
        lines.append(f'  [{citation.number}] {location}\n      "{quote}"')
    lines.append(
        f"\n{answer.model}: {answer.input_tokens} input, {answer.output_tokens} output tokens"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Run the command-line question answerer."""
    parser = argparse.ArgumentParser(description="Ask a question about your documents")
    parser.add_argument("question")
    parser.add_argument("--strategy", choices=STRATEGIES, default=DEFAULT_STRATEGY)
    parser.add_argument("--k", type=int, default=DEFAULT_TOP_K, help="chunks to retrieve")
    parser.add_argument("--db", type=Path, default=CHROMA_DIR, help="ChromaDB folder")
    parser.add_argument(
        "--retrieve-only", action="store_true", help="show the chunks without calling Claude"
    )
    args = parser.parse_args(argv)

    try:
        retriever = Retriever(Embedder(), ChunkStore(args.strategy, args.db))
        sources = retriever.retrieve(args.question, args.k)
    except ValueError as error:
        parser.error(str(error))
    if not sources:
        parser.error("Nothing is indexed yet. Run: python -m src.vectorstore.index data/docs")
    if args.retrieve_only:
        print(format_sources(sources))
        return

    load_credentials()
    try:
        answer = AnswerGenerator().generate(args.question, sources)
    except GenerationError as error:
        parser.exit(1, f"Error: {error}\n")
    print(format_answer(answer))


if __name__ == "__main__":
    main()
