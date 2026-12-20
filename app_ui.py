"""Streamlit UI for the document Q&A bot.

Start the API first, then the UI:
    uvicorn src.api.app:app
    streamlit run app_ui.py
"""

from typing import Any

import streamlit as st

from src.ui.api_client import ApiClient, ApiError
from src.ui.formatting import escape_markdown, location, missed_by_all, results_rows

DEFAULT_STRATEGY = "recursive"


def get_client() -> ApiClient:
    """One API client per browser session; tests put a fake one in session state."""
    if "api_client" not in st.session_state:
        st.session_state.api_client = ApiClient()
    return st.session_state.api_client


def show_answer(result: dict[str, Any]) -> None:
    """Render an /ask response: answer, quoted citations, then the retrieved sources."""
    if result.get("answer") is not None:
        st.subheader("Answer")
        st.markdown(result["answer"])
        if not result["supported"]:
            st.warning("The answer cites no sources, so treat it as unsupported.")
        for citation in result["citations"]:
            place = location(
                citation["doc_id"], citation["page"], citation["start_char"], citation["end_char"]
            )
            st.markdown(f"**[{citation['number']}]** {escape_markdown(place)}")
            st.markdown("> " + escape_markdown(" ".join(citation["quote"].split())))
        st.caption(
            f"{result['model']}: {result['input_tokens']} input, "
            f"{result['output_tokens']} output tokens"
        )
    st.subheader(f"Retrieved chunks ({result['strategy']})")
    for source in result["sources"]:
        place = location(source["doc_id"], source["page"], source["start_char"], source["end_char"])
        with st.expander(f"[{source['number']}] score {source['score']:.2f} · {place}"):
            st.text(source["text"])


def ask_tab(client: ApiClient, strategy: str, k: int) -> None:
    """Ask a question about the uploaded documents."""
    with st.form("ask"):
        question = st.text_input("Question", placeholder="What is the fine for a late book?")
        use_claude = st.checkbox(
            "Answer with Claude (paid API call)",
            value=False,
            help="When unticked, only the retrieved chunks are shown, at no cost.",
        )
        submitted = st.form_submit_button("Ask")
    if submitted:
        if not question.strip():
            st.error("Enter a question.")
            return
        with st.spinner("Searching..." if not use_claude else "Searching and asking Claude..."):
            try:
                st.session_state.last_answer = client.ask(
                    question, strategy, k, retrieve_only=not use_claude
                )
            except ApiError as error:
                st.error(str(error))
                return
    if "last_answer" in st.session_state:
        show_answer(st.session_state.last_answer)


def documents_tab(client: ApiClient) -> None:
    """Upload documents and list the ones already indexed."""
    files = st.file_uploader(
        "Upload PDF, DOCX or TXT files", type=["pdf", "docx", "txt"], accept_multiple_files=True
    )
    if files and st.button("Upload and index"):
        for file in files:
            with st.spinner(f"Indexing {file.name} with every strategy..."):
                try:
                    result = client.upload(file.name, file.getvalue())
                except ApiError as error:
                    st.error(f"{file.name}: {error}")
                    continue
            action = "Replaced" if result["replaced"] else "Added"
            counts = ", ".join(f"{name} {count}" for name, count in result["chunks"].items())
            st.success(f"{action} {result['doc_id']}. Chunks: {counts}")
    st.subheader("Documents")
    documents = client.documents()
    if documents:
        st.dataframe(documents, hide_index=True)
    else:
        st.info("No documents yet. Upload some above.")


def evaluation_tab(client: ApiClient, strategies: list[str], k: int) -> None:
    """Run the evaluation and browse saved runs."""
    with st.form("eval"):
        chosen = st.multiselect("Strategies", strategies, default=strategies)
        st.caption(f"Uses top-{k} from the sidebar, data/eval/eval_set.jsonl and data/docs.")
        submitted = st.form_submit_button("Run evaluation (free)")
    if submitted:
        with st.spinner("Indexing and scoring every strategy. This can take a few minutes..."):
            try:
                run = client.run_eval(k, chosen)
            except ApiError as error:
                st.error(str(error))
            else:
                st.success(run["summary"])
                st.session_state.selected_run = run["run_id"]

    runs = client.eval_runs()
    if not runs:
        st.info("No evaluation runs yet.")
        return
    labels = {
        r["run_id"]: f"{r['run_id']} · {r['question_count']} questions, k={r['k']}" for r in runs
    }
    ids = list(labels)
    selected = st.session_state.get("selected_run")
    run_id = st.selectbox(
        "Saved runs",
        ids,
        index=ids.index(selected) if selected in ids else 0,
        format_func=labels.__getitem__,
    )
    record = client.eval_result(run_id)
    st.dataframe(results_rows(record), hide_index=True)
    missed = missed_by_all(record)
    if missed:
        st.warning(f"Missed by every strategy, so check these questions: {', '.join(missed)}")
    st.image(client.eval_chart(run_id))


def main() -> None:
    """Lay out the page."""
    st.set_page_config(page_title="Document Q&A", page_icon="📄", layout="wide")
    st.title("Document Q&A with RAG")
    client = get_client()
    try:
        strategies = client.strategies()
    except ApiError as error:
        st.error(str(error))
        st.stop()

    with st.sidebar:
        st.header("Retrieval settings")
        strategy = st.selectbox(
            "Chunking strategy",
            strategies,
            index=strategies.index(DEFAULT_STRATEGY) if DEFAULT_STRATEGY in strategies else 0,
        )
        k = st.slider("Chunks to retrieve (k)", min_value=1, max_value=20, value=5)
        st.caption(f"API: {client.base_url}")

    ask, documents, evaluation = st.tabs(["Ask", "Documents", "Evaluation"])
    with ask:
        ask_tab(client, strategy, k)
    with documents:
        documents_tab(client)
    with evaluation:
        evaluation_tab(client, strategies, k)


main()
