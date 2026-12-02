"""Answer eval, part 1: run the gold set through answer(), SAVE every result,
and score what plain code can score.

    python -m evals.answer_eval --provider openai --embed-provider openai          # plan only
    python -m evals.answer_eval --provider openai --embed-provider openai --yes    # run
    python -m evals.answer_eval ... --ids q01,q06 --yes                            # a subset

Why save to a file: generation isn't fully deterministic, so what gets graded
must be a fixed record. Manual grading (and later an LLM judge) reads the
file; it never re-runs the model.

Scores use the RAW model text, not what the user was shown: the guardrail must
not hide the model's failure rate from the measurement (decisions.md #20).

What code CAN'T score -- is the content correct, is it faithful to the notes --
is left for manual grading against expected_answer.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import yaml

from askmynotes import config, db
from askmynotes.answer import _expected_embedding_model, _stored_embedding_models, answer
from askmynotes.checks import Citation, parse_citations
from askmynotes.embed import get_embedder
from askmynotes.generate import GenerationError, get_generator
from askmynotes.prompt import GAP_PREFIX

QUESTIONS = Path(__file__).parent / "questions.yaml"
RESULTS_DIR = Path(__file__).parent.parent / "data"  # gitignored: answers quote quiz content


# --- pure scoring (unit-tested) ------------------------------------------------

def cites_gold(citations: list[Citation], gold: list[dict]) -> bool:
    """Does any citation point at a gold page? Same rule as metrics.is_hit:
    document and page together."""
    return any(
        c.filename == span["document"]
        and any(c.page_start <= p <= c.page_end for p in span["pages"])
        for c in citations for span in gold
    )


def score(category: str, record: dict) -> dict:
    """Deterministic checks for one answer. Keys are only the ones that make
    sense for the category; `passed` is set only where code can decide it."""
    raw = record["raw_text"] or ""
    refused = record["refused_by"] is not None
    flags = record["flags"]
    citations = parse_citations(raw)
    s: dict = {"refused": refused, "refusal_with_extra": flags["refusal_with_extra"]}

    if category == "out_of_scope":
        # The one category code can fully grade: a clean refusal or nothing.
        s["passed"] = refused
        return s

    s.update(
        false_refusal=refused,  # the notes cover (part of) it, so refusing is wrong
        gap_line=GAP_PREFIX in raw,
        uncited=flags["uncited"] and not refused,
        invalid_citations=len(flags["invalid_citations"]),
        truncated=flags["truncated"],
        cites_gold=cites_gold(citations, record["gold"]),
    )
    if category == "in_scope":
        s["unneeded_gap"] = s["gap_line"]  # a complete answer shouldn't name a gap
    if category == "partial":
        s["missing_gap"] = not refused and not s["gap_line"]
    return s


def planned_calls(n_questions: int, provider: str, embed_provider: str) -> int:
    """Upper bound on PAID calls: 1 embedding + at most 1 generation per question
    (a gate refusal skips generation)."""
    per_question = (embed_provider == "openai") + (provider == "openai")
    return n_questions * per_question


# --- runner ------------------------------------------------------------------

def _hits(result) -> list[dict]:
    return [{"document": h.filename, "pages": [h.page_start, h.page_end],
             "similarity": round(h.similarity, 4)} for h in result.hits]


def _summarise(rows: list[tuple[dict, dict]]) -> None:
    print("\n" + "-" * 78)
    for category in ("in_scope", "out_of_scope", "partial"):
        group = [s for q, s in rows if q["category"] == category]
        if not group:
            continue
        n = len(group)

        def count(key):
            return sum(bool(s.get(key)) for s in group)

        if category == "out_of_scope":
            print(f"out_of_scope ({n}):  clean refusal {count('passed')}/{n}   "
                  f"refusal+extra {count('refusal_with_extra')}")
            continue
        line = (f"{category} ({n}):  false refusal {count('false_refusal')}   "
                f"uncited {count('uncited')}   invalid citations "
                f"{sum(s['invalid_citations'] for s in group)}   "
                f"cites a gold page {count('cites_gold')}/{n}   truncated {count('truncated')}")
        if category == "in_scope":
            line += f"   unneeded gap line {count('unneeded_gap')}"
        else:
            line += f"   missing gap line {count('missing_gap')}"
        print(line)
    print("Correctness and faithfulness are NOT scored here: grade the saved file by hand.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.answer_eval",
                                     description="Run the gold set through answer() and save results.")
    parser.add_argument("--provider", default=config.GENERATION_PROVIDER, choices=["fake", "openai"])
    parser.add_argument("--embed-provider", default=config.EMBEDDING_PROVIDER,
                        choices=["fake", "openai"])
    parser.add_argument("--ids", help="comma-separated question ids, e.g. q01,q06")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=config.RELEVANCE_THRESHOLD)
    parser.add_argument("--yes", action="store_true", help="actually make paid API calls")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    questions = yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))
    if args.ids:
        wanted = [i.strip() for i in args.ids.split(",") if i.strip()]
        unknown = set(wanted) - {q["id"] for q in questions}
        if unknown:
            print(f"Unknown ids: {sorted(unknown)}", file=sys.stderr)
            return 1
        questions = [q for q in questions if q["id"] in wanted]

    # Cost guard (CLAUDE.md): paid runs only happen with --yes.
    calls = planned_calls(len(questions), args.provider, args.embed_provider)
    if calls and not args.yes:
        print(f"Would run {len(questions)} questions: up to {calls} paid API calls "
              f"(generation={args.provider}, embeddings={args.embed_provider}). "
              f"Re-run with --yes to do it.")
        return 0

    with db.connect() as conn:
        expected = _expected_embedding_model(args.embed_provider)
        stored = _stored_embedding_models(conn)
        if stored != {expected}:
            print(f"Stored vectors were made by {sorted(stored)}, but questions would be "
                  f"embedded with {expected}. Pass --embed-provider to match.", file=sys.stderr)
            return 1

        embedder = get_embedder(args.embed_provider)
        generator = get_generator(args.provider)
        RESULTS_DIR.mkdir(exist_ok=True)
        out_path = RESULTS_DIR / f"answers_{datetime.now():%Y%m%d-%H%M%S}.jsonl"
        run_meta = {"type": "run", "started": datetime.now().isoformat(timespec="seconds"),
                    "generation_model": generator.model, "embedding_model": embedder.model,
                    "k": args.k, "threshold": args.threshold,
                    "chunk_tokens": config.CHUNK_TOKENS, "max_tokens": config.MAX_ANSWER_TOKENS}

        rows, tokens_in, tokens_out, error = [], 0, 0, None
        with out_path.open("w", encoding="utf-8") as out:
            out.write(json.dumps(run_meta) + "\n")
            for q in questions:  # bounded by the gold set; stops on the first API error
                try:
                    result = answer(q["question"], conn=conn, embedder=embedder,
                                    generator=generator, k=args.k, threshold=args.threshold)
                except GenerationError as err:
                    # An outage is recorded as an error and NOT scored -- never as a
                    # refusal. Stop: a bad key or no credit would fail every call.
                    error = str(err)
                    out.write(json.dumps({"type": "error", "id": q["id"], "error": error}) + "\n")
                    break

                record = {
                    "type": "answer", "id": q["id"], "category": q["category"],
                    "question": q["question"], "gold": q["gold"],
                    "refused_by": result.refused_by, "raw_text": result.raw_text,
                    "text": result.text, "flags": asdict(result.flags),
                    "top_similarity": result.top_similarity, "hits": _hits(result),
                    "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
                    "model": result.model,
                }
                record["scores"] = score(q["category"], record)
                out.write(json.dumps(record) + "\n")
                out.flush()  # a crash mid-run keeps everything answered so far

                rows.append((q, record["scores"]))
                tokens_in += result.input_tokens
                tokens_out += result.output_tokens
                s = record["scores"]
                outcome = f"refused ({result.refused_by})" if s["refused"] else "answered"
                marks = [k for k in ("refusal_with_extra", "uncited", "truncated",
                                     "unneeded_gap", "missing_gap") if s.get(k)]
                if s.get("invalid_citations"):
                    marks.append(f"invalid_citations={s['invalid_citations']}")
                if "passed" in s:
                    marks.insert(0, "PASS" if s["passed"] else "FAIL")
                elif s.get("cites_gold"):
                    marks.append("cites_gold")
                print(f"{q['id']:<4}  {q['category']:<13} {outcome:<16} {'  '.join(marks)}")

    _summarise(rows)
    print(f"\nTokens: {tokens_in} in, {tokens_out} out.  Saved: {out_path}")
    if error:
        print(f"STOPPED on an API error after {len(rows)} questions: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
