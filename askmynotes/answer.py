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

from dataclasses import dataclass

from . import config, db
from .checks import Flags, check
from .embed import Embedder
from .generate import Generator, get_generator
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
