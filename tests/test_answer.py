"""answer() tests. Needs the test database; never calls an API.

Under the fake embedder similarity is noise (~0), so each test sets the gate
threshold explicitly: 0.99 to force a gate refusal, -1.0 to force a pass.
"""
from __future__ import annotations

import textwrap

import pytest

from askmynotes.answer import answer
from askmynotes.embed import FakeEmbedder
from askmynotes.generate import FakeGenerator, GenerationError
from askmynotes.ingest import ingest_pdf
from askmynotes.prompt import REFUSAL

ALWAYS_REFUSE = 0.99
ALWAYS_PASS = -1.0


def _pdf(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    page = doc.new_page()
    y = 60
    for line in textwrap.wrap("Routing determines source-to-destination paths. " * 12, 80):
        page.insert_text((50, y), line, fontsize=9)
        y += 12
    path = tmp_path / "notes.pdf"
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def corpus(conn, tmp_path):
    with conn.cursor() as cur:
        cur.execute("TRUNCATE documents CASCADE")
    conn.commit()
    ingest_pdf(_pdf(tmp_path), conn=conn, embedder=FakeEmbedder(),
               chunk_tokens=200, overlap_tokens=20)


def ask(conn, question="What is routing?", **kwargs):
    kwargs.setdefault("embedder", FakeEmbedder())
    return answer(question, conn=conn, **kwargs)


def test_gate_refuses_without_calling_the_model(conn, corpus):
    gen = FakeGenerator()
    result = ask(conn, generator=gen, threshold=ALWAYS_REFUSE)
    assert result.text == REFUSAL
    assert result.refused_by == "gate"
    assert result.finish_reason is None
    assert gen.calls == []          # the whole point: no model call


def test_empty_corpus_is_refused_by_the_gate(conn):
    with conn.cursor() as cur:
        cur.execute("TRUNCATE documents CASCADE")
    conn.commit()
    gen = FakeGenerator()
    result = ask(conn, generator=gen, threshold=ALWAYS_PASS)
    assert result.refused_by == "gate"
    assert result.top_similarity is None
    assert gen.calls == []


def test_passing_the_gate_sends_the_built_messages(conn, corpus):
    gen = FakeGenerator(reply="Routing finds paths. [notes.pdf p1]")
    result = ask(conn, "What is routing?", generator=gen, threshold=ALWAYS_PASS)
    assert len(gen.calls) == 1
    system, user = gen.calls[0]
    assert system["role"] == "system" and REFUSAL in system["content"]
    assert "What is routing?" in user["content"]
    assert "source-to-destination" in user["content"]  # retrieved chunk text
    assert result.text == "Routing finds paths. [notes.pdf p1]"
    assert result.refused_by is None
    assert result.finish_reason == "stop"
    assert result.hits and result.top_similarity == result.hits[0].similarity


def test_exact_model_refusal_is_classified(conn, corpus):
    gen = FakeGenerator(reply=f"  {REFUSAL}\n")
    assert ask(conn, generator=gen, threshold=ALWAYS_PASS).refused_by == "model"


def test_refusal_plus_extra_text_is_not_a_clean_refusal(conn, corpus):
    gen = FakeGenerator(reply=f"{REFUSAL} However, BGP uses path attributes.")
    assert ask(conn, generator=gen, threshold=ALWAYS_PASS).refused_by is None


def test_truncation_is_visible(conn, corpus):
    gen = FakeGenerator(reply="Routing is", finish_reason="length")
    assert ask(conn, generator=gen, threshold=ALWAYS_PASS).truncated


def test_guardrail_changes_what_user_sees_but_keeps_raw(conn, corpus):
    raw = f"{REFUSAL} However, BGP uses path attributes."
    result = ask(conn, generator=FakeGenerator(reply=raw), threshold=ALWAYS_PASS)
    assert result.text == REFUSAL            # the user sees only the refusal
    assert result.raw_text == raw            # the eval sees what the model said
    assert result.flags.refusal_with_extra


def test_gate_refusal_has_no_raw_text(conn, corpus):
    result = ask(conn, generator=FakeGenerator(), threshold=ALWAYS_REFUSE)
    assert result.raw_text is None and result.flags.ok


class FailingGenerator:
    model = "failing"

    def generate(self, messages, *, max_tokens):
        raise GenerationError("OpenAI is down")


def test_generation_errors_propagate_not_disguised_as_refusal(conn, corpus):
    with pytest.raises(GenerationError):
        ask(conn, generator=FailingGenerator(), threshold=ALWAYS_PASS)


# --- CLI (fake providers only; the test DB holds fake-1536 vectors) ------------

import askmynotes.answer as answer_module  # noqa: E402


def run_cli(conn, *args):
    return answer_module.main([*args, "--provider", "fake", "--embed-provider", "fake"],
                              conn=conn)


def test_cli_prints_answer_and_tokens(conn, corpus, capsys):
    assert run_cli(conn, "What is routing?", "--threshold", "-1") == 0
    out = capsys.readouterr().out
    assert "fake generator" in out and "Tokens:" in out


def test_cli_reports_gate_refusal(conn, corpus, capsys):
    assert run_cli(conn, "What is routing?", "--threshold", "0.99") == 0
    out = capsys.readouterr().out
    assert REFUSAL in out and "relevance gate" in out and "Tokens:" not in out


def test_cli_refuses_mismatched_embedder_before_any_call(conn, corpus, capsys, monkeypatch):
    called = []
    monkeypatch.setattr(answer_module, "answer", lambda *a, **k: called.append(1))
    code = answer_module.main(["What is routing?", "--provider", "fake",
                               "--embed-provider", "openai"], conn=conn)
    assert code == 1 and called == []
    assert "Stored vectors were made by" in capsys.readouterr().err


def test_cli_shows_raw_text_when_guardrail_changed_it(conn, corpus, capsys, monkeypatch):
    raw = f"{REFUSAL} However, BGP uses path attributes."
    monkeypatch.setattr(answer_module, "get_generator", lambda p: FakeGenerator(reply=raw))
    run_cli(conn, "How does BGP work?", "--threshold", "-1")
    out = capsys.readouterr().out
    assert "Raw model output" in out and "BGP uses path attributes" in out


def test_cli_generation_error_is_an_error_not_a_refusal(conn, corpus, capsys, monkeypatch):
    monkeypatch.setattr(answer_module, "get_generator", lambda p: FailingGenerator())
    assert run_cli(conn, "What is routing?", "--threshold", "-1") == 2
    captured = capsys.readouterr()
    assert "OpenAI is down" in captured.err
    assert REFUSAL not in captured.out


def test_empty_question_rejected(conn):
    with pytest.raises(ValueError):
        ask(conn, "   ", generator=FakeGenerator())
