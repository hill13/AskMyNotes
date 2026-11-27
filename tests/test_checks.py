"""Post-generation checks. Pure: no database, no API."""
from __future__ import annotations

from askmynotes.checks import (NOT_RETRIEVED, TRUNCATED_NOTE, UNCITED_NOTE, check,
                               is_supported, parse_citations)
from askmynotes.db import Hit
from askmynotes.prompt import REFUSAL

DECK = "CSC645-04 Protocol Layer.pdf"


def hit(page_start, page_end, filename=DECK):
    return Hit(chunk_id=0, document_id=1, filename=filename, chunk_index=0,
               text="", page_start=page_start, page_end=page_end, distance=0.0)


HITS = [hit(24, 26), hit(35, 37)]


# --- parsing ----------------------------------------------------------------

def test_parses_single_page_and_range_with_spaces_in_filename():
    text = f"A [{DECK} p25]. B [{DECK} p35-37]. C [{DECK} p35–36]."
    pages = [(c.filename, c.page_start, c.page_end) for c in parse_citations(text)]
    assert pages == [(DECK, 25, 25), (DECK, 35, 37), (DECK, 35, 36)]


def test_escaped_filename_is_compared_unescaped():
    # The prompt escapes < and >, so a faithful model echoes &lt; back.
    tricky = "a<b>.pdf"
    citation = parse_citations("x [a&lt;b&gt;.pdf p3]")[0]
    assert citation.filename == tricky
    assert is_supported(citation, [hit(1, 5, filename=tricky)])


# --- citation verification ---------------------------------------------------

def test_retrieved_page_is_supported():
    assert is_supported(parse_citations(f"[{DECK} p25]")[0], HITS)


def test_existing_but_unretrieved_page_is_not_supported():
    # p30 exists in the deck, but no retrieved chunk covers it.
    assert not is_supported(parse_citations(f"[{DECK} p30]")[0], HITS)


def test_right_page_wrong_file_is_not_supported():
    assert not is_supported(parse_citations("[other.pdf p25]")[0], HITS)


def test_range_must_be_fully_covered():
    assert is_supported(parse_citations(f"[{DECK} p24-26]")[0], HITS)
    assert not is_supported(parse_citations(f"[{DECK} p25-28]")[0], HITS)


def test_backwards_range_is_not_supported():
    assert not is_supported(parse_citations(f"[{DECK} p26-24]")[0], HITS)


# --- check(): what the user sees ----------------------------------------------

def test_clean_answer_is_unchanged():
    raw = f"Presentation and session are missing. [{DECK} p25]"
    display, flags = check(raw, "stop", HITS)
    assert display == raw and flags.ok


def test_bad_citation_is_marked_not_removed():
    raw = f"Routers use TTL. [{DECK} p99] Layers stack. [{DECK} p25]"
    display, flags = check(raw, "stop", HITS)
    assert f"[{DECK} p99 — {NOT_RETRIEVED}]" in display
    assert f"[{DECK} p25]" in display                    # the valid one untouched
    assert "Routers use TTL." in display                 # the claim stays visible
    assert flags.invalid_citations == (f"[{DECK} p99]",)


def test_truncated_answer_gets_a_note():
    display, flags = check(f"Encapsulation adds [{DECK} p25", "length", HITS)
    assert display.endswith(TRUNCATED_NOTE) and flags.truncated


def test_clean_refusal_passes_through():
    display, flags = check(f"  {REFUSAL}\n", "stop", HITS)
    assert display == REFUSAL and flags.ok


def test_refusal_plus_extra_shows_only_the_refusal():
    raw = f"{REFUSAL} However, BGP selects routes using path attributes."
    display, flags = check(raw, "stop", HITS)
    assert display == REFUSAL
    assert flags.refusal_with_extra
    assert "BGP" in raw                                  # the raw text is untouched


def test_answer_without_citations_is_flagged_and_marked():
    raw = "The Internet stack has five layers."
    display, flags = check(raw, "stop", HITS)
    assert flags.uncited
    assert display.startswith(raw) and display.endswith(UNCITED_NOTE)


def test_cited_answer_gets_no_uncited_note():
    display, _ = check(f"Five layers. [{DECK} p25]", "stop", HITS)
    assert UNCITED_NOTE not in display
