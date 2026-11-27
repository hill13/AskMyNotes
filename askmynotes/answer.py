"""Question in, grounded answer out: the full query path.

    retrieve top-k  ->  relevance gate  ->  build_messages  ->  generate

Two layers stand between a question and an answer from outside the notes
(decisions.md #10). The gate refuses questions that are far from everything in
the notes, without calling the model at all: cheaper, instant, and identical
every time. Near misses pass the gate, and the prompt has to make the model
refuse them.

GenerationError is deliberately NOT caught here. The caller decides what an
outage means: the CLI prints it, an API returns 503, the eval marks the
question as an error. What must never happen is an outage coming back as the
refusal sentence -- the eval would score it as a correct refusal.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

from . import config, db
from .checks import Flags, check
from .embed import Embedder, get_embedder
from .generate import GenerationError, Generator, get_generator
from .prompt import REFUSAL, build_messages
from .query import retrieve


@dataclass(frozen=True)
class Answer:
    question: str
    text: str                      # what the USER sees, after the post-checks
    raw_text: str | None           # exactly what the model said; None if the gate refused
    flags: Flags                   # what the post-checks found (empty for a gate refusal)
    refused_by: str | None        # "gate", "model", or None (it answered)
    hits: tuple[db.Hit, ...]       # what retrieval returned: kept for debugging/evals
    top_similarity: float | None   # None when retrieval found nothing
    finish_reason: str | None      # None when the gate refused (no generation ran)
    input_tokens: int
    output_tokens: int
    model: str | None

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


def answer(
    question: str,
    *,
    conn,
    embedder: Embedder | None = None,
    generator: Generator | None = None,
    k: int = 5,
    threshold: float = config.RELEVANCE_THRESHOLD,
    max_tokens: int = config.MAX_ANSWER_TOKENS,
    document_id: int | None = None,
) -> Answer:
    if not question or not question.strip():
        raise ValueError("question is empty")

    hits = retrieve(question, conn=conn, embedder=embedder, k=k, document_id=document_id)
    top = hits[0].similarity if hits else None

    if top is None or top < threshold:
        return Answer(question=question, text=REFUSAL, raw_text=None, flags=Flags(),
                      refused_by="gate",
                      hits=tuple(hits), top_similarity=top, finish_reason=None,
                      input_tokens=0, output_tokens=0, model=None)

    # Created only after the gate, so a gate refusal never even builds a client.
    generator = generator or get_generator()
    generation = generator.generate(build_messages(question, hits), max_tokens=max_tokens)

    # Exact match only (ignoring surrounding whitespace). A refusal followed by
    # more text is NOT a clean refusal -- it may be outside knowledge slipping
    # in after it. That case is flagged by the post-checks, not counted here.
    refused = generation.text.strip() == REFUSAL
    display, flags = check(generation.text, generation.finish_reason, hits)

    return Answer(question=question, text=display, raw_text=generation.text, flags=flags,
                  refused_by="model" if refused else None,
                  hits=tuple(hits), top_similarity=top,
                  finish_reason=generation.finish_reason,
                  input_tokens=generation.input_tokens,
                  output_tokens=generation.output_tokens,
                  model=generation.model)


# --- CLI: a DEVELOPER tool ----------------------------------------------------
# It prints the raw model text when the guardrail changed it, plus the chunks on
# request. A user-facing API must never return the raw text -- that would undo
# the guardrail.

def _expected_embedding_model(provider: str) -> str:
    # Known without building the embedder, so the mismatch check below costs
    # nothing and needs no API key.
    return f"fake-{config.EMBEDDING_DIM}" if provider == "fake" else config.OPENAI_EMBEDDING_MODEL


def _stored_embedding_models(conn) -> set[str]:
    with conn.cursor() as cur:
        cur.execute("SELECT DISTINCT embedding_model FROM documents")
        return {r[0] for r in cur.fetchall()}


def _print_result(result: Answer, threshold: float, show_chunks: bool) -> None:
    print(f"Question: {result.question}\n")
    print(result.text)
    print()

    if result.refused_by == "gate":
        top = "no chunks retrieved" if result.top_similarity is None else (
            f"top similarity {result.top_similarity:.2f} < threshold {threshold:.2f}")
        print(f"Refused by: relevance gate ({top}); the model was not called.")
    elif result.refused_by == "model":
        print(f"Refused by: model (top similarity {result.top_similarity:.2f}).")

    f = result.flags
    if f.truncated:
        print("WARNING: answer was cut off at the token limit.")
    if f.refusal_with_extra:
        print("WARNING: the model refused, then kept going; only the refusal is shown.")
    if f.uncited:
        print("WARNING: no citations found (or none in the [file pN] format).")
    for c in f.invalid_citations:
        print(f"WARNING: citation {c} is not among the retrieved pages.")

    if result.raw_text is not None and result.raw_text != result.text:
        print("\nRaw model output (differs from what the user sees):")
        print(result.raw_text)

    if show_chunks:
        print("\nRetrieved chunks:")
        for rank, h in enumerate(result.hits, start=1):
            print(f"  #{rank}  {h.similarity:.2f}  {h.citation}")

    if result.model:
        # Tokens only, no dollars: token counts are facts the API reports;
        # prices change, and a stale hard-coded price prints a wrong number.
        print(f"\nTokens: {result.input_tokens} in, {result.output_tokens} out ({result.model})")


def main(argv: list[str] | None = None, *, conn=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m askmynotes.answer",
        description="Answer a question from the ingested notes.",
    )
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=5, help="chunks retrieved")
    parser.add_argument("--provider", default=config.GENERATION_PROVIDER,
                        choices=["fake", "openai"], help="generation provider (openai costs money)")
    parser.add_argument("--embed-provider", default=config.EMBEDDING_PROVIDER,
                        choices=["fake", "openai"], help="must match the stored vectors")
    parser.add_argument("--threshold", type=float, default=config.RELEVANCE_THRESHOLD,
                        help="relevance gate: refuse below this top similarity")
    parser.add_argument("--show-chunks", action="store_true")
    args = parser.parse_args(argv)

    # Arrows, dashes and slide text may not fit the Windows console's code page.
    # Replace what can't be printed rather than crash after paying for the call.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    if conn is None:
        with db.connect() as own_conn:
            return _run(args, own_conn)
    return _run(args, conn)


def _run(args, conn) -> int:
    # Checked BEFORE anything is embedded or generated: question vectors from a
    # different model than the stored ones make retrieval noise, so don't pay.
    expected = _expected_embedding_model(args.embed_provider)
    stored = _stored_embedding_models(conn)
    if stored and stored != {expected}:
        print(f"Stored vectors were made by {sorted(stored)}, but this run would embed "
              f"the question with {expected}. Pass --embed-provider to match.",
              file=sys.stderr)
        return 1

    if args.provider == "fake":
        print("NOTE: fake generator -- the answer below is a placeholder, not the model.\n")

    try:
        result = answer(
            args.question, conn=conn, k=args.k, threshold=args.threshold,
            embedder=get_embedder(args.embed_provider),
            generator=get_generator(args.provider),
        )
    except GenerationError as err:
        # Our own message -- never shown as a refusal (decisions.md #20).
        print(f"Error: {err}", file=sys.stderr)
        return 2
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 2

    _print_result(result, args.threshold, args.show_chunks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
