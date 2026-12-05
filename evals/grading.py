"""Answer eval, part 2: manual grading. No API calls.

    python -m evals.grading sheet data\\answers_20261202-141013.jsonl
        -> data\\grading_answers_20261202-141013.csv   (open in Excel, fill in)
    python -m evals.grading summary data\\grading_answers_20261202-141013.csv

Code can't judge whether an answer is right or whether every claim comes from
the notes, so a human grades two columns per question:

  correct   yes | partly | no   -- against expected_answer, by meaning not wording.
                                   A refusal is "yes" for out_of_scope, "no" otherwise.
  faithful  yes | no            -- the rule below (decisions.md #22).

Faithfulness rule (fixed before grading; not reopened mid-run):

  faithful = yes if every claim in the answer can be traced to a specific span
  in the retrieved chunks -- as the same words, a paraphrase, or a restatement
  of what those words say.

  faithful = no if any claim requires knowledge not present in those chunks,
  even if it is true.

  Test: can I point at the text that licenses this claim? If I have to reason
  from outside the chunk to justify it, it's no.

Faithfulness measures GROUNDING, not truth: "best paths" is true and ungrounded.

When a claim looks unfaithful, search the whole corpus for it first. If it IS in
the notes but wasn't retrieved, the grade is still "no" (the model never saw
that text), but the notes column records the cause as retrieval, e.g.
"no: 'X' is on <deck> pN but not retrieved -> retrieval". Right answer from the
wrong source is a different bug with a different fix.

These grades are also the answer key for a future LLM judge: the judge is only
trusted once it agrees with them.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

QUESTIONS = Path(__file__).parent / "questions.yaml"
CORRECT = {"yes", "partly", "no"}
FAITHFUL = {"yes", "no"}
COLUMNS = ["id", "category", "question", "expected_answer", "expected_gap",
           "refused_by", "auto_flags", "shown_text", "raw_text", "retrieved",
           "retrieved_text", "correct", "faithful", "notes"]


# --- building the sheet ---------------------------------------------------------

def _chunk_texts(conn, document: str, start: int, end: int) -> list[str]:
    # Results files record deck + page range, not chunk id, so several chunks
    # can match one range (a long page splits into many "p38-38" chunks).
    rows = conn.execute(
        "SELECT c.text FROM chunks c JOIN documents d ON d.id = c.document_id "
        "WHERE d.filename = %s AND c.page_start = %s AND c.page_end = %s "
        "ORDER BY c.chunk_index", (document, start, end)).fetchall()
    return [" ".join(r[0].split()) for r in rows]


def sheet_rows(records: list[dict], questions: dict[str, dict], conn=None) -> list[dict]:
    rows = []
    for r in records:
        q = questions[r["id"]]
        retrieved, texts = [], []
        for rank, h in enumerate(r["hits"], start=1):
            start, end = h["pages"]
            label = f"#{rank} {h['document']} p{start}-{end} ({h['similarity']:.2f})"
            retrieved.append(label)
            if conn is not None:
                found = _chunk_texts(conn, h["document"], start, end)
                note = f" [one of {len(found)} chunks with this page range]" if len(found) > 1 else ""
                texts.append(f"{label}{note}\n{found[0] if found else '(not found: re-ingested?)'}")
        scores = r.get("scores", {})
        flags = [k for k, v in scores.items() if v is True and k not in ("refused", "cites_gold")]
        rows.append({
            "id": r["id"], "category": r["category"], "question": r["question"],
            "expected_answer": q["expected_answer"], "expected_gap": q.get("expected_gap", ""),
            "refused_by": r["refused_by"] or "", "auto_flags": " ".join(flags),
            "shown_text": r["text"], "raw_text": r["raw_text"] or "",
            "retrieved": "\n".join(retrieved), "retrieved_text": "\n\n".join(texts),
            "correct": "", "faithful": "", "notes": "",
        })
    return rows


def write_sheet(results_path: Path, out_path: Path, conn=None) -> int:
    if out_path.exists():
        # Grading takes an hour; never overwrite someone's grades.
        raise FileExistsError(f"{out_path} already exists; delete or rename it first.")
    records = [r for r in map(json.loads, results_path.open(encoding="utf-8"))
               if r.get("type") == "answer"]
    questions = {q["id"]: q for q in yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))}
    rows = sheet_rows(records, questions, conn)
    # utf-8-sig: Excel needs the BOM to read accents and symbols correctly.
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


# --- summarising the grades --------------------------------------------------------

def summarise(rows: list[dict]) -> dict:
    """Counts per category. Raises on a value outside the rubric, so a typo
    ('Yes ', 'y') can't silently drop out of the totals."""
    problems, ungraded = [], []
    by_cat: dict[str, dict[str, Counter]] = {}
    for row in rows:
        correct = row["correct"].strip().lower()
        faithful = row["faithful"].strip().lower()
        if not correct or not faithful:
            ungraded.append(row["id"])
            continue
        if correct not in CORRECT or faithful not in FAITHFUL:
            problems.append(f"{row['id']}: correct={row['correct']!r} faithful={row['faithful']!r}")
            continue
        cat = by_cat.setdefault(row["category"], {"correct": Counter(), "faithful": Counter()})
        cat["correct"][correct] += 1
        cat["faithful"][faithful] += 1
    if problems:
        raise ValueError("Values outside the rubric:\n  " + "\n  ".join(problems))
    return {"by_category": by_cat, "ungraded": ungraded}


def print_summary(result: dict) -> None:
    total_c, total_f = Counter(), Counter()
    for cat, counts in sorted(result["by_category"].items()):
        c, fa = counts["correct"], counts["faithful"]
        n = sum(c.values())
        total_c += c
        total_f += fa
        print(f"{cat:<13} ({n:>2}):  correct yes {c['yes']}  partly {c['partly']}  no {c['no']}"
              f"     faithful yes {fa['yes']}  no {fa['no']}")
    n = sum(total_c.values())
    print("-" * 78)
    print(f"{'all':<13} ({n:>2}):  correct yes {total_c['yes']}  partly {total_c['partly']}  "
          f"no {total_c['no']}     faithful yes {total_f['yes']}  no {total_f['no']}")
    if result["ungraded"]:
        print(f"Not graded yet: {', '.join(result['ungraded'])}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.grading")
    sub = parser.add_subparsers(dest="command", required=True)
    sheet = sub.add_parser("sheet", help="make a grading CSV from a results file")
    sheet.add_argument("results", type=Path)
    summary = sub.add_parser("summary", help="total up a filled-in grading CSV")
    summary.add_argument("sheet", type=Path)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    if args.command == "sheet":
        from askmynotes import db

        out = args.results.with_name(f"grading_{args.results.stem}.csv")
        try:
            with db.connect() as conn:
                n = write_sheet(args.results, out, conn)
        except FileExistsError as err:
            print(err, file=sys.stderr)
            return 1
        print(f"Wrote {n} rows to {out}\nFill in the 'correct' and 'faithful' columns, save as CSV, "
              f"then run: python -m evals.grading summary {out}")
        return 0

    with args.sheet.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    try:
        print_summary(summarise(rows))
    except ValueError as err:
        print(err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
