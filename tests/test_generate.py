"""Generator tests. No API calls: OpenAIGenerator is given a stub client."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

openai = pytest.importorskip("openai")
httpx = pytest.importorskip("httpx2")  # the HTTP library this openai version uses

from askmynotes.generate import (FakeGenerator, GenerationError, OpenAIGenerator,  # noqa: E402
                                 get_generator)

MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
FAKE_KEY = "sk-test-SECRET-must-never-be-shown"


class StubClient:
    """Stands in for openai.OpenAI: client.chat.completions.create(...) either
    returns a canned response or raises a canned error, and records its kwargs."""

    def __init__(self, response=None, error=None):
        self.chat = self.completions = self
        self.response, self.error, self.kwargs = response, error, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.response


def status_error(cls, status, code=None):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    # The provider's own message echoes the key -- our wrapper must not pass it on.
    return cls(f"Incorrect API key provided: {FAKE_KEY}",
               response=httpx.Response(status, request=request),
               body={"code": code} if code else None)


# --- FakeGenerator ----------------------------------------------------------

def test_fake_starts_with_no_calls():
    assert FakeGenerator().calls == []


def test_fake_records_what_it_was_sent():
    gen = FakeGenerator(reply="hi")
    out = gen.generate(MESSAGES, max_tokens=10)
    assert out.text == "hi" and out.finish_reason == "stop"
    assert gen.calls == [MESSAGES]


def test_factory():
    assert isinstance(get_generator("fake"), FakeGenerator)
    with pytest.raises(ValueError):
        get_generator("nope")


# --- OpenAIGenerator, success path -------------------------------------------

def test_sends_temperature_zero_and_the_cap():
    reply = NS(choices=[NS(message=NS(content="ok"), finish_reason="stop")],
               usage=NS(prompt_tokens=5, completion_tokens=2), model="gpt-4o-mini")
    client = StubClient(response=reply)
    out = OpenAIGenerator(client=client).generate(MESSAGES, max_tokens=123)
    assert client.kwargs["temperature"] == 0
    assert client.kwargs["max_tokens"] == 123
    assert client.kwargs["messages"] == MESSAGES
    assert (out.text, out.input_tokens, out.output_tokens) == ("ok", 5, 2)


def test_truncation_and_empty_content_are_reported():
    reply = NS(choices=[NS(message=NS(content=None), finish_reason="length")],
               usage=None, model="gpt-4o-mini")
    out = OpenAIGenerator(client=StubClient(response=reply)).generate(MESSAGES, max_tokens=5)
    assert out.text == "" and out.finish_reason == "length"


# --- OpenAIGenerator, errors --------------------------------------------------

REQ = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


@pytest.mark.parametrize("make_error, expected", [
    (lambda: status_error(openai.AuthenticationError, 401), "rejected the API key"),
    (lambda: status_error(openai.RateLimitError, 429, "insufficient_quota"), "out of credit"),
    (lambda: status_error(openai.RateLimitError, 429), "rate limit"),
    (lambda: status_error(openai.NotFoundError, 404), "model not found"),
    (lambda: status_error(openai.InternalServerError, 500), "HTTP 500"),
    (lambda: openai.APITimeoutError(request=REQ), "did not respond"),
    (lambda: openai.APIConnectionError(request=REQ), "Could not reach"),
])
def test_openai_errors_become_generation_error(make_error, expected):
    gen = OpenAIGenerator(client=StubClient(error=make_error()))
    with pytest.raises(GenerationError) as exc:
        gen.generate(MESSAGES, max_tokens=10)
    assert expected in str(exc.value)
    assert FAKE_KEY not in str(exc.value)


def test_our_own_bugs_are_not_relabelled():
    gen = OpenAIGenerator(client=StubClient(error=KeyError("bug in our code")))
    with pytest.raises(KeyError):
        gen.generate(MESSAGES, max_tokens=10)


def test_missing_key_fails_clearly(monkeypatch):
    from askmynotes import config
    monkeypatch.setattr(config, "OPENAI_API_KEY", None)
    with pytest.raises(GenerationError, match="OPENAI_API_KEY"):
        OpenAIGenerator()
