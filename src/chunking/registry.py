"""Create chunkers by strategy name."""

from src.chunking.base import BaseChunker
from src.chunking.fixed import FixedSizeChunker
from src.chunking.recursive import RecursiveChunker
from src.chunking.semantic import EmbedFn, SemanticChunker
from src.chunking.sentence import SentenceChunker
from src.config import DEFAULT_CHUNKING, ChunkingConfig

STRATEGIES: tuple[str, ...] = ("fixed", "fixed_overlap", "recursive", "sentence", "semantic")


def get_chunker(
    strategy: str,
    embed_fn: EmbedFn | None = None,
    config: ChunkingConfig = DEFAULT_CHUNKING,
) -> BaseChunker:
    """Build the chunker for a strategy.

    Args:
        strategy: One of ``STRATEGIES``.
        embed_fn: Sentence embedder; required only for "semantic".
        config: Chunk sizes and thresholds.

    Raises:
        ValueError: If the strategy is unknown or a required embedder is missing.
    """
    if strategy == "fixed":
        return FixedSizeChunker(config.chunk_size)
    if strategy == "fixed_overlap":
        return FixedSizeChunker(config.chunk_size, config.overlap)
    if strategy == "recursive":
        return RecursiveChunker(config.chunk_size)
    if strategy == "sentence":
        return SentenceChunker(config.sentences_per_chunk, config.max_chunk_size)
    if strategy == "semantic":
        if embed_fn is None:
            raise ValueError("The semantic strategy needs an embedding function")
        return SemanticChunker(
            embed_fn,
            config.similarity_threshold,
            config.max_chunk_size,
            config.min_semantic_chunk_size,
        )
    raise ValueError(f"Unknown strategy {strategy!r}. Choose from: {', '.join(STRATEGIES)}")
