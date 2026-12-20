"""Draft candidate eval questions from your documents with Claude.

The drafts are only a starting point: review every row by hand before copying it
into data/eval/eval_set.jsonl.

Usage: python -m src.eval.draft_questions --per-doc 5
"""

import argparse
import json
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import anthropic
from pydantic import BaseModel

from src.chunking.sentences import split_sentences
from src.chunking.spans import Span, trim_span
from src.config import CLAUDE_MODEL
from src.eval.dataset import locate_evidence
from src.ingestion import DocumentLoadError, load_directory
from src.models import Document
from src.rag.ask import load_credentials
from src.rag.generator import FALLBACK_BETAS, GenerationError, api_errors

MIN_PASSAGE_CHARS = 500
MAX_PASSAGE_CHARS = 1200

_SYSTEM_PROMPT = """\
You write test questions for a document search system. Given a passage from a \
document, write one question that the passage answers.

- The question must make sense to someone who has not seen the passage, so name the \
subject instead of saying "this section" or "the passage".
- Use your own words. Do not copy long phrases from the passage, because a search \
system that matches exact words would find it too easily.
- Ask about a specific fact with one clear answer, not an opinion or a summary.
- expected_answer: a short, complete answer.
- evidence_text: the shortest exact quote from the passage that answers the question, \
copied character for character, usually one or two sentences.
- If the passage has no factual content worth asking about, such as a table of \
contents, set all three fields to empty strings."""


class DraftedQuestion(BaseModel):
    """The structure Claude must return."""

    question: str
    expected_answer: str
    evidence_text: str


@dataclass(frozen=True)
class Candidate:
    """A drafted row in the eval set format, waiting for review."""

    id: str
    question: str
    expected_answer: str
    doc_id: str
    evidence_text: str


def sample_passages(document: Document, count: int, rng: random.Random) -> list[Span]:
    """Pick up to ``count`` passages of whole sentences spread across the document.

    Passages follow sentence boundaries, not any chunking strategy's chunks, so
    the questions do not favour one strategy.
    """
    sentences = split_sentences(document.text)
    if not sentences:
        return []
    count = min(count, len(sentences))
    passages: list[Span] = []
    next_free = 0  # first sentence not used by an earlier passage
    for part in range(count):
        low = max(next_free, part * len(sentences) // count)
        high = max(low, (part + 1) * len(sentences) // count - 1)
        if low >= len(sentences):
            break
        first = rng.randint(low, min(high, len(sentences) - 1))
        last = first
        while (
            last + 1 < len(sentences)
            and sentences[last][1] - sentences[first][0] < MIN_PASSAGE_CHARS
            and sentences[last + 1][1] - sentences[first][0] <= MAX_PASSAGE_CHARS
        ):
            last += 1
        next_free = last + 1
        start = sentences[first][0]
        passage = trim_span(
            document.text, (start, min(sentences[last][1], start + MAX_PASSAGE_CHARS))
        )
        if passage[0] < passage[1]:
            passages.append(passage)
    return passages


class QuestionDrafter:
    """Ask Claude for one question per passage."""

    def __init__(
        self, client: anthropic.Anthropic | None = None, model: str = CLAUDE_MODEL
    ) -> None:
        """Use the given client, or one configured from the environment."""
        self._client = client or anthropic.Anthropic()
        self._model = model
        self.input_tokens = 0
        self.output_tokens = 0

    def draft(self, document: Document, passage: Span) -> DraftedQuestion | None:
        """Draft a question, or return None if Claude finds nothing to ask.

        Raises:
            GenerationError: If the API call fails.
        """
        text = document.text[passage[0] : passage[1]]
        with api_errors():
            response = self._client.beta.messages.parse(
                model=self._model,
                max_tokens=4000,
                output_config={"effort": "low"},
                system=_SYSTEM_PROMPT,
                messages=[
                    {
                        "role": "user",
                        "content": f"Document: {document.doc_id}\n\n<passage>\n{text}\n</passage>",
                    }
                ],
                output_format=DraftedQuestion,
                betas=FALLBACK_BETAS,
                fallbacks="default",
            )
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens
        drafted = response.parsed_output
        if response.stop_reason != "end_turn" or drafted is None or not drafted.question.strip():
            return None
        return drafted


def draft_candidates(
    documents: Sequence[Document], drafter: QuestionDrafter, per_doc: int, seed: int
) -> tuple[list[Candidate], int]:
    """Draft questions for every document; return them and the number rejected.

    A draft is rejected when its evidence cannot be found inside its passage,
    because the evaluation needs an exact quote.
    """
    rng = random.Random(seed)
    candidates: list[Candidate] = []
    rejected = 0
    for document in documents:
        for number, passage in enumerate(sample_passages(document, per_doc, rng), start=1):
            drafted = drafter.draft(document, passage)
            spans = locate_evidence(document.text, drafted.evidence_text) if drafted else []
            if drafted is None or not any(
                passage[0] <= start and end <= passage[1] for start, end in spans
            ):
                rejected += 1
                continue
            candidates.append(
                Candidate(
                    id=f"{Path(document.doc_id).stem}-{number:02d}",
                    question=drafted.question.strip(),
                    expected_answer=drafted.expected_answer.strip(),
                    doc_id=document.doc_id,
                    evidence_text=drafted.evidence_text.strip(),
                )
            )
    return candidates, rejected


def main(argv: list[str] | None = None) -> None:
    """Run the command-line drafter."""
    parser = argparse.ArgumentParser(description="Draft eval questions for review")
    parser.add_argument("--docs", type=Path, default=Path("data/docs"))
    parser.add_argument("--per-doc", type=int, default=5, help="questions per document")
    parser.add_argument("--out", type=Path, default=Path("data/eval/candidates.jsonl"))
    parser.add_argument("--seed", type=int, default=0, help="change to sample other passages")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.per_doc < 1:
        parser.error("--per-doc must be at least 1")
    if args.out.exists() and not args.overwrite:
        parser.error(f"{args.out} exists. Use --overwrite to replace it")
    try:
        documents = load_directory(args.docs)
    except DocumentLoadError as error:
        parser.error(str(error))
    if not documents:
        parser.error(f"No PDF, DOCX or TXT files in {args.docs}")

    print(f"Drafting up to {args.per_doc} questions for each of {len(documents)} documents")
    load_credentials()
    drafter = QuestionDrafter()
    try:
        candidates, rejected = draft_candidates(documents, drafter, args.per_doc, args.seed)
    except GenerationError as error:
        parser.exit(1, f"Error: {error}\n")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as file:
        for candidate in candidates:
            file.write(json.dumps(asdict(candidate), ensure_ascii=False) + "\n")
    print(f"Wrote {len(candidates)} candidates to {args.out} ({rejected} rejected)")
    print(f"Tokens used: {drafter.input_tokens} input, {drafter.output_tokens} output")
    print(
        "Review each row, fix or delete it, then copy the good ones into data/eval/eval_set.jsonl"
    )


if __name__ == "__main__":
    main()
