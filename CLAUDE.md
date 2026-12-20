# RAG Project Bot

Document Q&A using RAG, plus an evaluation harness comparing chunking strategies.

## Status
- [x] Phase 1: loaders and chunking strategies
- [x] Phase 2: embeddings and one ChromaDB collection per strategy
- [x] Phase 3: retrieval and cited answers (CLI)
- [x] Phase 4: eval dataset, metrics, runner, chart
- [x] Phase 5: FastAPI
- [x] Phase 6: Streamlit UI
- [ ] Phase 7: README

Work one phase at a time. Each must run and pass tests before the next. After each
phase, give the run/test commands and suggest a commit message; the user commits.

## Commands
```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest            # fast tests, fake embedder
pytest -m model   # real MiniLM tests; downloads the model once
ruff check . && ruff format --check .
python -m src.chunking.preview data/sample/sample.txt --strategy recursive
python -m src.vectorstore.index data/docs --reset
python -m src.rag.ask "What is the late fine?" --retrieve-only   # free, no API call
python -m src.rag.ask "What is the late fine?" --strategy recursive   # paid API call
python -m src.eval.run --k 5   # free; needs data/eval/eval_set.jsonl and data/docs
python -m src.eval.run --k 5 --eval data/sample/eval_set.jsonl --docs data/sample   # demo
python -m src.eval.draft_questions --per-doc 5   # paid; writes data/eval/candidates.jsonl
uvicorn src.api.app:app --reload   # API at http://127.0.0.1:8000/docs
streamlit run app_ui.py            # UI at http://localhost:8501; needs the API running
```

## Rules
- `chunk.text == document.text[chunk.start_char:chunk.end_char]` always holds. Clean
  text in the loader, before offsets exist, and never edit chunk text afterwards.
- A chunker only implements `name` and `split()` (returns spans). `BaseChunker.chunk()`
  builds chunks. To add a strategy, also add it to `registry.py`; the contract tests
  then cover it automatically.
- The API is built by `create_app(settings, embedder, generator_factory)` so tests inject
  temporary folders, the fake embedder and a mocked Claude client. `/ask` with
  `retrieve_only: true` and `/eval` are free; `/ask` otherwise makes a paid call.
- The Streamlit UI (`app_ui.py`) only talks to the API through `src/ui/api_client.py`
  (base URL from `RAG_API_URL`). Keep logic in the API; keep pure formatting in
  `src/ui/formatting.py`. Paid answers are opt-in via an unticked checkbox.
- UI tests use `streamlit.testing.v1.AppTest` with an `ApiClient` wrapping FastAPI's
  `TestClient`, injected through `st.session_state["api_client"]`.
- Eval ground truth is an evidence span, never a chunk ID. A hit means any top-k chunk
  from the same document shares at least one character with it; evidence coverage is
  the stricter measure. Report context characters too: bigger chunks win hits more easily.
- `data/docs` holds the user's real documents; `data/sample` holds the demo document and
  its 10-question eval set. Keep them apart so the sample is never a distractor.
- The eval runner rebuilds its own index in `chroma_db_eval/`, separate from `chroma_db/`.
- Drafted questions come from sentence windows, not any strategy's chunks, so drafting
  does not favour a strategy. Drafts must be reviewed by hand before use.
- Chunks stay at or below 1,000 characters because MiniLM truncates at 256 tokens.
- `doc_id` is the filename and must be unique. `chunk_id` is `doc_id::strategy::index`.
- DOCX and TXT have no page numbers, so `page` is None.
- Embeddings are unit length and collections use cosine distance; score = 1 - distance.
- Answers use the Claude API's native citations: each chunk is one plain-text document
  block, so `document_index + 1` is the [n] marker. Citations cannot be combined with
  structured outputs (`output_config.format`).
- API tests run the real SDK over a mock transport. Never make paid calls from tests, and
  ask the user before making any paid call.
- Re-indexing a document replaces its chunks. Use `--reset` after changing chunk
  settings, switching model or deleting documents.
- Default tests use a fake embedder and must not need the network or an API key. Tests
  that need the real model are marked `model`.
- Do not tune chunk settings on the same eval questions used to report results.

## Conventions
- Python 3.10+ syntax, type hints and Google-style docstrings (enforced by ruff).
- Settings live in `src/config.py`. Secrets live in `.env`, which is never committed.
- Explain key decisions to the user in simple terms.
