"""Project-wide default settings."""

from dataclasses import dataclass
from pathlib import Path

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_DIR = Path("chroma_db")
DOCS_DIR = Path("data/docs")
MAX_UPLOAD_MB = 50

CLAUDE_MODEL = "claude-opus-5-5"
CLAUDE_EFFORT = "medium"  # how much Claude thinks: low, medium, high, xhigh or max
MAX_ANSWER_TOKENS = 16000  # includes thinking tokens

DEFAULT_STRATEGY = "recursive"
EVAL_SET = Path("data/eval/eval_set.jsonl")
EVAL_CHROMA_DIR = Path("chroma_db_eval")  # rebuilt on every eval run
RESULTS_DIR = Path("results")
DEFAULT_TOP_K = 5


@dataclass(frozen=True)
class ChunkingConfig:
    """Default chunking parameters; sizes are in characters.

    Sizes stay at or below 1,000 characters because all-MiniLM-L6-v2 ignores
    everything after 256 tokens (roughly 1,000 characters of English).

    The semantic threshold comes from measuring MiniLM on sample prose, where the
    similarity of neighbouring sentences had a median of only 0.3 to 0.4.
    """

    chunk_size: int = 800
    overlap: int = 150
    sentences_per_chunk: int = 5
    max_chunk_size: int = 1000
    similarity_threshold: float = 0.3
    min_semantic_chunk_size: int = 200


DEFAULT_CHUNKING = ChunkingConfig()
