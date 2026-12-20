"""Print the chunks a strategy produces, for checking them by eye.

Usage: python -m src.chunking.preview data/sample/sample.txt --strategy recursive
"""

import argparse

from src.chunking.registry import STRATEGIES, get_chunker
from src.embeddings import Embedder
from src.ingestion import DocumentLoadError, load_document


def main(argv: list[str] | None = None) -> None:
    """Run the command-line preview."""
    parser = argparse.ArgumentParser(description="Preview the chunks of one document")
    parser.add_argument("path", help="PDF, DOCX or TXT file")
    parser.add_argument("--strategy", choices=STRATEGIES, default="recursive")
    args = parser.parse_args(argv)

    try:
        document = load_document(args.path)
    except DocumentLoadError as error:
        parser.error(str(error))

    chunks = get_chunker(args.strategy, Embedder().embed).chunk(document)
    average = sum(len(chunk.text) for chunk in chunks) / len(chunks)
    print(f"{document.doc_id}: {len(chunks)} chunks, average {average:.0f} characters")
    for chunk in chunks:
        page = f", page {chunk.page}" if chunk.page is not None else ""
        print(f"\n--- {chunk.chunk_id} [{chunk.start_char}:{chunk.end_char}{page}] ---")
        print(chunk.text)


if __name__ == "__main__":
    main()
