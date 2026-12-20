"""Shared test helpers."""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pytest

from src.chunking import STRATEGIES, BaseChunker, get_chunker

TOPICS = ("cat", "engine")


def fake_embed(texts: Sequence[str]) -> list[list[float]]:
    """Embed by counting topic words, so similarity is obvious and fast."""
    return [[float(text.lower().count(topic)) for topic in TOPICS] for text in texts]


class FakeEmbedder:
    def embed(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        # The constant keeps vectors non-zero, as cosine distance requires.
        return np.asarray([[*row, 0.1] for row in fake_embed(texts)], dtype=np.float32)

    def count_truncated(self, texts: Sequence[str]) -> int:
        return sum(len(text) > 1000 for text in texts)


@pytest.fixture(params=STRATEGIES)
def chunker(request: pytest.FixtureRequest) -> BaseChunker:
    return get_chunker(request.param, embed_fn=fake_embed)
