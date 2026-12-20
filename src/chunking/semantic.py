"""Strategy 5: split where the meaning changes."""

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from src.chunking.base import BaseChunker, require_positive
from src.chunking.sentences import split_sentences
from src.chunking.spans import Span, hard_split
from src.config import DEFAULT_CHUNKING
from src.models import Document

EmbedFn = Callable[[Sequence[str]], npt.ArrayLike]
"""Takes N texts and returns an N x D array of embeddings."""


def adjacent_similarities(embeddings: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return the cosine similarity between each row and the next one."""
    vectors = np.asarray(embeddings, dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = vectors / np.where(norms == 0, 1, norms)
    return np.sum(unit[:-1] * unit[1:], axis=1)


class SemanticChunker(BaseChunker):
    """Start a new chunk when adjacent sentences stop being similar.

    The embedding function is passed in rather than imported, so this class does
    not depend on a particular model and tests can use a fast fake.

    A chunk shorter than ``min_chunk_size`` keeps growing even when similarity is
    low. Otherwise headings and short sentences would become useless fragments.
    """

    def __init__(
        self,
        embed_fn: EmbedFn,
        similarity_threshold: float = DEFAULT_CHUNKING.similarity_threshold,
        max_chunk_size: int = DEFAULT_CHUNKING.max_chunk_size,
        min_chunk_size: int = DEFAULT_CHUNKING.min_semantic_chunk_size,
    ) -> None:
        """Configure the embedder, split threshold and size limits in characters."""
        require_positive(max_chunk_size=max_chunk_size)
        if not -1 <= similarity_threshold <= 1:
            raise ValueError(f"similarity_threshold must be in [-1, 1], got {similarity_threshold}")
        if not 0 <= min_chunk_size <= max_chunk_size:
            raise ValueError(
                f"min_chunk_size must be in [0, {max_chunk_size}], got {min_chunk_size}"
            )
        self.embed_fn = embed_fn
        self.similarity_threshold = similarity_threshold
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size

    @property
    def name(self) -> str:
        """Strategy name."""
        return "semantic"

    def split(self, document: Document) -> list[Span]:
        """Group sentences until similarity drops or the chunk is full."""
        sentences = split_sentences(document.text)
        if not sentences:
            return []
        groups = [sentences[0]]
        if len(sentences) > 1:
            embeddings = self.embed_fn([document.text[s:e].strip() for s, e in sentences])
            similarities = adjacent_similarities(embeddings)
            for (start, end), similarity in zip(sentences[1:], similarities, strict=True):
                fits = end - groups[-1][0] <= self.max_chunk_size
                too_small = start - groups[-1][0] < self.min_chunk_size
                if fits and (too_small or similarity >= self.similarity_threshold):
                    groups[-1] = (groups[-1][0], end)
                else:
                    groups.append((start, end))
        return [
            piece
            for group in groups
            for piece in hard_split(document.text, group, self.max_chunk_size)
        ]
