"""Post-generation checks: an output guardrail (decisions.md #20).

The prompt ASKS the model to cite real sources, refuse cleanly and stay short.
Nothing guarantees it, so the output is checked after generation. Each problem
is flagged, and what the user sees is changed visibly, never silently:

  truncated            -> the answer, plus a "cut off" note
  bad citation         -> the citation stays, marked "not in the retrieved notes"
  refusal + extra text -> the refusal sentence only (the extra text is, by the
                          model's own words, not from the notes)
  no citations at all  -> the answer, plus a visible "may not come from your
                          notes" note (strict grounding wants one per claim)

The model's raw text is never modified here; callers keep it next to the
displayed text, because evals must score what the MODEL did, not what this
guardrail tidied up.

Pure functions: no database, no API.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .db import Hit
from .prompt import REFUSAL

# "[CSC645-04 Protocol Layer.pdf p13]" or "[... p19-22]". The filename may contain
# spaces, so it's matched lazily up to the last " p<digits>". Accepts an en dash
# in ranges too, since models often write one.
_CITATION = re.compile(r"\[([^\[\]]+?)\s+p(\d+)(?:\s*[-–]\s*(\d+))?\]")

TRUNCATED_NOTE = "(Answer cut off at the length limit.)"
UNCITED_NOTE = "(No citations to your notes; this answer may not come from them.)"
NOT_RETRIEVED = "not in the retrieved notes"


@dataclass(frozen=True)
class Citation:
    raw: str          # exactly as written in the answer, brackets included
    filename: str
    page_start: int
    page_end: int


@dataclass(frozen=True)
class Flags:
    truncated: bool = False
    refusal_with_extra: bool = False
    uncited: bool = False
    invalid_citations: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not (self.truncated or self.refusal_with_extra or self.uncited
                    or self.invalid_citations)


def _unescape(text: str) -> str:
    # Exact inverse of prompt._escape: filenames reached the model escaped, so a
    # model faithfully copying a label echoes "&lt;" back. Compare the real name.
    return text.replace("&lt;", "<").replace("&gt;", ">")


def parse_citations(text: str) -> list[Citation]:
    citations = []
    for m in _CITATION.finditer(text):
        start = int(m.group(2))
        end = int(m.group(3)) if m.group(3) else start
        citations.append(Citation(raw=m.group(0), filename=_unescape(m.group(1).strip()),
                                  page_start=start, page_end=end))
    return citations


def is_supported(citation: Citation, hits: list[Hit]) -> bool:
    """Same file AND every cited page inside a retrieved chunk from that file.

    A page merely existing in the PDF isn't enough: if it wasn't retrieved, the
    model never saw it, so the citation is fabricated even though it points
    somewhere real. (Same rule as evals.metrics.is_hit: document and page
    together.)
    """
    if citation.page_end < citation.page_start:
        return False
    return all(
        any(h.filename == citation.filename and h.page_start <= p <= h.page_end for h in hits)
        for p in range(citation.page_start, citation.page_end + 1)
    )


def check(raw_text: str, finish_reason: str | None, hits: list[Hit]) -> tuple[str, Flags]:
    """Return (text to show the user, flags). `raw_text` is not modified."""
    truncated = finish_reason == "length"
    stripped = raw_text.strip()

    if stripped == REFUSAL:
        return REFUSAL, Flags(truncated=truncated)

    if REFUSAL in raw_text:
        # Refused, then kept going: whatever follows isn't from the notes.
        return REFUSAL, Flags(truncated=truncated, refusal_with_extra=True)

    citations = parse_citations(raw_text)
    invalid = [c for c in citations if not is_supported(c, hits)]
    invalid_raw = {c.raw for c in invalid}

    def mark(m: re.Match) -> str:
        if m.group(0) not in invalid_raw:
            return m.group(0)
        return f"{m.group(0)[:-1]} — {NOT_RETRIEVED}]"

    # Marked via re.sub on the same pattern (not str.replace), so a bad citation
    # can't accidentally match inside a different, valid one.
    display = _CITATION.sub(mark, raw_text)
    if not citations:
        # Nothing ties this answer to the notes (q12 in the first real run:
        # training-knowledge definitions, zero citations). Say so visibly.
        display = f"{display.rstrip()}\n\n{UNCITED_NOTE}"
    if truncated:
        display = f"{display.rstrip()}\n\n{TRUNCATED_NOTE}"

    return display, Flags(
        truncated=truncated,
        uncited=not citations,
        invalid_citations=tuple(c.raw for c in invalid),
    )
