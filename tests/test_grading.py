"""Grading sheet + summary. Pure: no database, no API, no questions.yaml."""
from __future__ import annotations

import json

import pytest

from evals.grading import sheet_rows, summarise, write_sheet

QUESTIONS = {"q01": {"expected_answer": "Forwarding is local.", "expected_gap": None},
             "q06": {"expected_answer": "This isn't covered in your notes."}}


def record(qid="q01", category="in_scope"):
    return {"type": "answer", "id": qid, "category": category, "question": "Q?",
            "refused_by": None, "text": "shown", "raw_text": "raw",
            "hits": [{"document": "a.pdf", "pages": [8, 11], "similarity": 0.49}],
            "scores": {"refused": False, "uncited": True, "cites_gold": True}}


def graded(qid, category, correct, faithful):
    return {"id": qid, "category": category, "correct": correct, "faithful": faithful}


def test_sheet_row_has_expected_answer_and_empty_grade_columns():
    row = sheet_rows([record()], QUESTIONS)[0]
    assert row["expected_answer"] == "Forwarding is local."
    assert row["retrieved"] == "#1 a.pdf p8-11 (0.49)"
    assert row["auto_flags"] == "uncited"  # True flags only; not refused/cites_gold
    assert row["correct"] == row["faithful"] == ""


def test_summary_counts_per_category():
    result = summarise([graded("q01", "in_scope", "yes", "yes"),
                        graded("q02", "in_scope", "Partly ", "no"),   # case/space tolerated
                        graded("q06", "out_of_scope", "yes", "yes")])
    in_scope = result["by_category"]["in_scope"]
    assert in_scope["correct"]["yes"] == 1 and in_scope["correct"]["partly"] == 1
    assert in_scope["faithful"]["no"] == 1
    assert result["ungraded"] == []


def test_blank_rows_are_reported_not_counted():
    result = summarise([graded("q01", "in_scope", "", "")])
    assert result["ungraded"] == ["q01"] and result["by_category"] == {}


def test_values_outside_the_rubric_are_rejected():
    with pytest.raises(ValueError, match="q01"):
        summarise([graded("q01", "in_scope", "y", "yes")])


def test_existing_sheet_is_never_overwritten(tmp_path):
    results = tmp_path / "answers.jsonl"
    results.write_text(json.dumps(record()) + "\n", encoding="utf-8")
    out = tmp_path / "grading.csv"
    out.write_text("my grades", encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_sheet(results, out)
    assert out.read_text(encoding="utf-8") == "my grades"
