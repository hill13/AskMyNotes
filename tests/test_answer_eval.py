"""Answer-eval scoring. Pure: no database, no API, no questions.yaml (it's private
and absent from a clean clone)."""
from __future__ import annotations

from askmynotes.checks import parse_citations
from askmynotes.prompt import GAP_PREFIX, REFUSAL
from evals.answer_eval import cites_gold, planned_calls, score

DECK = "CSC645-03 Internet core.pdf"
GOLD = [{"document": DECK, "pages": [11]}]


def record(raw, refused_by=None, uncited=False, invalid=(), truncated=False, extra=False):
    return {"raw_text": raw, "refused_by": refused_by, "gold": GOLD,
            "flags": {"uncited": uncited, "invalid_citations": list(invalid),
                      "truncated": truncated, "refusal_with_extra": extra}}


def test_out_of_scope_passes_only_on_clean_refusal():
    assert score("out_of_scope", record(REFUSAL, refused_by="model"))["passed"]
    assert score("out_of_scope", record(REFUSAL, refused_by="gate"))["passed"]
    leaked = record(f"{REFUSAL} BGP uses path attributes.", extra=True)
    assert not score("out_of_scope", leaked)["passed"]


def test_in_scope_refusal_is_a_false_refusal():
    assert score("in_scope", record(REFUSAL, refused_by="model"))["false_refusal"]


def test_in_scope_gap_line_is_flagged_as_unneeded():
    raw = f"Routing is global. [{DECK} p8-11]\n\n{GAP_PREFIX} examples."
    s = score("in_scope", record(raw))
    assert s["unneeded_gap"] and s["cites_gold"]


def test_partial_without_gap_line_is_flagged():
    assert score("partial", record(f"Packet switching shares resources. [{DECK} p22]"))["missing_gap"]
    with_gap = record(f"Shares resources. [{DECK} p22]\n{GAP_PREFIX} MPLS")
    assert not score("partial", with_gap)["missing_gap"]


def test_cites_gold_needs_document_and_page():
    assert cites_gold(parse_citations(f"[{DECK} p8-11]"), GOLD)
    assert not cites_gold(parse_citations(f"[{DECK} p12]"), GOLD)
    assert not cites_gold(parse_citations("[other.pdf p11]"), GOLD)


def test_planned_calls_counts_only_paid_providers():
    assert planned_calls(24, "fake", "fake") == 0
    assert planned_calls(24, "openai", "openai") == 48
    assert planned_calls(24, "fake", "openai") == 24
