"""Wrapper around a local sentence-transformers model."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from src.config import EMBEDDING_MODEL

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class Embedder:
    """Turn text into vectors, loading the model on first use."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        """Choose the model; nothing is loaded yet."""
        self.model_name = model_name
        # One model is shared by all API requests, so use it one call at a time.
        self._lock = threading.Lock()

    @cached_property
    def _model(self) -> SentenceTransformer:
        """Load from the local cache, downloading only if it is not there."""
        # Imported here because it is slow and many commands never need it.
        from sentence_transformers import SentenceTransformer

        try:
            return SentenceTransformer(self.model_name, local_files_only=True)
        except OSError:
            return SentenceTransformer(self.model_name)

    def embed(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        """Return one unit-length vector per text."""
        with self._lock:
            return self._model.encode(
                list(texts),
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

    def count_truncated(self, texts: Sequence[str]) -> int:
        """Count texts that are too long for the model to read in full."""
        if not texts:
            return 0
        with self._lock:
            model = self._model
        token_ids = model.tokenizer(list(texts), truncation=False, verbose=False)["input_ids"]
        return sum(len(ids) > model.max_seq_length for ids in token_ids)
