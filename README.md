# Document Q&A with RAG and a chunking-strategy evaluation

Upload PDF, DOCX or TXT files, ask questions, and get answers with citations
like [1] and [2] that point to the exact passages used. The project also measures
**how the way documents are split into chunks affects retrieval quality**,
comparing five chunking strategies on a labelled question set.

**Stack:** Python 3.13 · sentence-transformers (all-MiniLM-L6-v2, local) ·
ChromaDB · Claude API · FastAPI · Streamlit · pytest · ruff

## Features

- **Loaders** for PDF (with page numbers), DOCX (with heading styles and tables)
  and TXT. Text is cleaned before character positions are recorded, so every
  chunk is an exact slice of its document.
- **Five chunking strategies** behind one interface: fixed-size, fixed-size with
  overlap, recursive (headings → paragraphs → sentences), sentence groups, and
  semantic (split where sentence similarity drops).
- **Local embeddings and vector search:** free, with no API calls. Each strategy
  has its own ChromaDB collection.
- **Cited answers** using the Claude API's built-in citations. Each [n] maps back
  to an exact character range in the original document.
- **Evaluation harness:** Hit@1/3/5, MRR, evidence coverage, 95% confidence
  intervals, chunk statistics and indexing time. Output is a terminal table, a JSON
  file and a chart.
- **A helper that drafts candidate eval questions** with Claude, for review by hand.
- **A FastAPI backend** (`/upload`, `/ask`, `/eval`) and a **Streamlit UI**.
- **209 tests.** API and UI tests use fakes, so they need no network access or API key.

## Architecture

```mermaid
flowchart LR
    subgraph Indexing
        F[PDF / DOCX / TXT] --> L[Loader<br/>clean text + pages + headings]
        L --> C[Chunker<br/>5 strategies]
        C --> E[MiniLM embeddings]
        E --> V[(ChromaDB<br/>1 collection per strategy)]
    end
    subgraph Answering
        Q[Question] --> QE[MiniLM embedding]
        QE --> R[Retriever: top-k chunks]
        V --> R
        R --> G[Claude with citations]
        G --> A[Answer with 1, 2 citations<br/>+ exact quotes]
    end
    subgraph Evaluation
        D[eval_set.jsonl<br/>question + evidence passage] --> M[Did a top-k chunk<br/>overlap the evidence?]
        R --> M
        M --> O[Table + JSON + chart]
    end
    UI[Streamlit UI] --> API[FastAPI]
    API --> L
    API --> R
    API --> M
```

The Streamlit UI only talks to the FastAPI backend, which keeps the interface
separate from the logic.

## Quick start

```bash
git clone https://github.com/kavya06102005/rag_project_bot.git
cd rag_project_bot
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                         # fast tests; no model or network needed
pytest -m model                # tests with the real embedding model (downloads it once)

# Try it on the included sample document
python -m src.vectorstore.index data/sample --reset
python -m src.chunking.preview data/sample/sample.txt --strategy recursive
python -m src.rag.ask "What is the fine for a late book?" --retrieve-only   # free
python -m src.eval.run --k 5 --eval data/sample/eval_set.jsonl --docs data/sample
```

**Cited answers from Claude** need credentials: run `ant auth login`, or copy
`.env.example` to `.env` and set `ANTHROPIC_API_KEY`. Then:

```bash
python -m src.rag.ask "What is the fine for a late book?" --strategy recursive
```

**API and UI** each run in their own terminal:

```bash
uvicorn src.api.app:app        # API docs at http://127.0.0.1:8000/docs
streamlit run app_ui.py        # UI at http://localhost:8501
```

## Chunking strategies

| Strategy | How it splits | Default |
|---|---|---|
| `fixed` | Every N characters, ignoring words and sentences | 800 chars |
| `fixed_overlap` | Like fixed, but each chunk repeats the end of the previous one | 800 chars, 150 overlap |
| `recursive` | By headings, then paragraphs, then sentences; never across a heading | up to 800 chars |
| `sentence` | Groups of K whole sentences | 5 sentences, max 1,000 chars |
| `semantic` | Starts a new chunk where the similarity between neighbouring sentences drops | threshold 0.3, 200 to 1,000 chars |

Chunks stay at or below 1,000 characters because all-MiniLM-L6-v2 reads only the
first 256 tokens of a text and silently ignores the rest.

## How the evaluation works

Each strategy creates different chunks with different IDs, so ground truth
**cannot** be a chunk ID. Each eval row instead stores the exact passage that
answers the question:

```json
{"question": "How many times can I renew a loan?", "expected_answer": "Twice...",
 "doc_id": "sample.txt", "evidence_text": "A loan can be renewed twice, online or at the front desk, ..."}
```

The runner finds the passage's character range in the document. A retrieval
counts as a **hit** if any of the top-k chunks overlaps that range.

| Metric | Meaning |
|---|---|
| Hit@1 / Hit@3 / Hit@k | Share of questions with the evidence in the top 1, 3 or k chunks |
| MRR | Mean reciprocal rank: 1 if the first chunk is a hit, 0.5 if the second is, 0 for a miss |
| Evidence coverage | How much of the evidence passage the top-k chunks contain (stricter than a hit) |
| Context chars | Characters retrieved per question, which is what the LLM has to read |
| 95% CI | How much Hit@k could change with a different set of questions |

Coverage and context size are reported because hit rate alone favours big
chunks: one 3,000-character chunk "hits" more often but gives the LLM far more
text to read.

## Results

> **Demo only.** These numbers come from the included 10-question sample on one
> short document. Every strategy reaches 100% Hit@5, and the confidence
> intervals overlap completely, so this shows that the harness works, not which
> strategy is best. Results on a real document set will replace this section.

| strategy | Hit@1 | Hit@3 | Hit@5 | MRR | coverage | ctx chars | chunks | avg len |
|---|---|---|---|---|---|---|---|---|
| fixed | 100% | 100% | 100% | 1.000 | 100% | 1927 | 3 | 642 |
| fixed_overlap | 90% | 100% | 100% | 0.950 | 100% | 2227 | 3 | 742 |
| recursive | 100% | 100% | 100% | 1.000 | 100% | 1725 | 6 | 320 |
| sentence | 90% | 100% | 100% | 0.950 | 100% | 1385 | 7 | 274 |
| semantic | 90% | 100% | 100% | 0.950 | 100% | 1380 | 7 | 274 |

![Sample evaluation chart](docs/images/sample_eval.png)

To run it on your own documents, add them to `data/docs/`, then draft questions
with `python -m src.eval.draft_questions --per-doc 5`. Review the drafts, copy the
good ones into `data/eval/eval_set.jsonl`, and run `python -m src.eval.run --k 5`.

## Key design decisions

- **Every chunk is an exact slice of the document:**
  `chunk.text == document.text[start:end]`. Every strategy is tested for this,
  and it is what makes the citations and the evaluation trustworthy.
- **Strategies only decide where to cut.** A shared base class builds the chunks,
  so the differences in results come from the strategy alone.
- **Built-in citations instead of asking the model to write [1]:** the API
  returns valid pointers to the sources, and they convert directly to positions
  in the original document.
- **Dependency injection for testing:** the semantic chunker, the API and the UI
  receive their embedder and LLM client as parameters, so tests run with fast fakes.
- **Drafted eval questions come from sentence windows, not from any strategy's
  chunks**, so drafting doesn't favour one strategy.

## Project structure

```
src/
  ingestion/    loaders, text cleaning, heading detection
  chunking/     base class + 5 strategies + registry + preview CLI
  embeddings/   MiniLM wrapper
  vectorstore/  ChromaDB store + indexing CLI
  rag/          retriever, cited answer generator, ask CLI
  eval/         dataset, metrics, runner, chart, question drafter
  api/          FastAPI app and schemas
  ui/           API client and formatting for the Streamlit app
app_ui.py       Streamlit UI
tests/          pytest suite
data/sample/    demo document and its eval set
data/docs/      your own documents (not committed)
```

## What I learned

<!-- Draft: rewrite this in your own words before sharing. -->

- **Chunking is a measurable design choice, not a detail.** The same retriever
  behaves differently depending on where the text is cut.
- **Evaluation design is harder than it looks.** Using chunk IDs as ground truth
  would make strategies impossible to compare, and hit rate alone rewards large
  chunks.
- **Small samples mislead.** With 10 questions, one question is 10 percentage
  points, so confidence intervals matter.
- **Defaults need checking against real data.** A semantic threshold of 0.5
  produced 25 fragments on a short document, because neighbouring sentences
  usually score only 0.3–0.4 with MiniLM.
- **Embedding models have limits.** MiniLM silently ignores text beyond 256
  tokens, which sets an upper bound on chunk size.

## Status and next steps

- [x] Loaders, chunking, embeddings, retrieval, cited answers, evaluation, API, UI
- [ ] Evaluate on a real document set with about 50 reviewed questions
- [ ] Local LLM option (Ollama) behind a provider interface
- [ ] Answer faithfulness and correctness scored by an LLM judge
- [ ] Test on Python 3.10–3.12 (developed on 3.13)
