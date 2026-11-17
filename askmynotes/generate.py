"""Generation providers behind one interface -- the same pattern as embed.py.

A Generator is a dumb transport: it takes FINISHED messages (built by
prompt.build_messages, which owns the trust boundary) and returns the model's
reply. It knows nothing about questions, chunks or retrieval.

Two implementations:
  FakeGenerator   - scripted reply, free, offline. Records every call, so tests
                    can check WHETHER the model was called (the relevance gate
                    must refuse without calling it) and WHAT it was sent.
  OpenAIGenerator - the real thing (gpt-4o-mini by default).

OpenAI errors are translated into GenerationError here (same reason as
ExtractionError in extract.py): no caller ever needs to import openai. The
messages are ours, and name the setting to check, never the key itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from . import config


class GenerationError(Exception):
    """The model could not be reached or refused the request. Never disguise
    this as an answer: an outage reported as "not in your notes" would score
    as a correct refusal in the eval."""


@dataclass(frozen=True)
class Generation:
    text: str
    finish_reason: str  # "stop" = finished; "length" = hit the cap (truncated)
    input_tokens: int
    output_tokens: int
    model: str


class Generator(Protocol):
    model: str

    def generate(self, messages: list[dict], *, max_tokens: int) -> Generation: ...


@dataclass
class FakeGenerator:
    reply: str = "Fake answer. [fake.pdf p1]"
    finish_reason: str = "stop"
    model: str = "fake-generator"
    calls: list[list[dict]] = field(default_factory=list)

    def generate(self, messages: list[dict], *, max_tokens: int) -> Generation:
        self.calls.append(messages)
        return Generation(text=self.reply, finish_reason=self.finish_reason,
                          input_tokens=0, output_tokens=0, model=self.model)


class OpenAIGenerator:
    # The library retries connection errors, timeouts, 429s and 5xx itself,
    # with exponential backoff. Both limits are explicit: retries are a loop
    # that costs money, so it gets a hard cap; and the library's default read
    # timeout is 10 minutes, which would hang the CLI.
    MAX_RETRIES = 2
    TIMEOUT_SECONDS = 30

    def __init__(self, model: str = config.OPENAI_CHAT_MODEL, client=None):
        self.model = model
        if client is None:
            from openai import OpenAI

            if not config.OPENAI_API_KEY:
                raise GenerationError(
                    "GENERATION_PROVIDER=openai but OPENAI_API_KEY is not set. "
                    "Add it to .env, or use GENERATION_PROVIDER=fake."
                )
            client = OpenAI(api_key=config.OPENAI_API_KEY,
                            max_retries=self.MAX_RETRIES, timeout=self.TIMEOUT_SECONDS)
        self._client = client

    def generate(self, messages: list[dict], *, max_tokens: int) -> Generation:
        try:
            response = self._client.chat.completions.create(
                model=self.model, messages=messages, temperature=0, max_tokens=max_tokens
            )
        except Exception as err:
            raise _translate(err) from err

        choice = response.choices[0]
        usage = response.usage
        return Generation(
            # content can be None (e.g. a safety refusal); never pass None on.
            text=choice.message.content or "",
            finish_reason=choice.finish_reason,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            model=response.model,
        )


def _translate(err: Exception) -> Exception:
    """Map an OpenAI error to a GenerationError with our own wording. Anything
    unrecognised is returned unchanged -- a bug in our code should surface as
    itself, not be relabelled as an API problem."""
    import openai

    # Order matters: APITimeoutError is a subclass of APIConnectionError.
    if isinstance(err, openai.APITimeoutError):
        msg = (f"OpenAI did not respond within {OpenAIGenerator.TIMEOUT_SECONDS}s "
               f"(after {OpenAIGenerator.MAX_RETRIES} retries). Try again shortly.")
    elif isinstance(err, openai.APIConnectionError):
        msg = "Could not reach OpenAI. Check your internet connection."
    elif isinstance(err, openai.AuthenticationError):
        msg = "OpenAI rejected the API key. Check OPENAI_API_KEY in .env."
    elif isinstance(err, openai.RateLimitError):
        # Out of credit ALSO comes back as 429. Retrying won't help with that.
        if getattr(err, "code", None) == "insufficient_quota":
            msg = "OpenAI account is out of credit. Check billing; retrying won't help."
        else:
            msg = "OpenAI rate limit hit (after retries). Wait a minute and try again."
    elif isinstance(err, openai.NotFoundError):
        msg = "OpenAI model not found. Check OPENAI_CHAT_MODEL in .env."
    elif isinstance(err, openai.BadRequestError):
        msg = "OpenAI rejected the request as invalid (e.g. prompt too long)."
    elif isinstance(err, openai.APIStatusError):
        msg = f"OpenAI returned an error (HTTP {err.status_code}). Try again shortly."
    else:
        return err
    return GenerationError(msg)


def get_generator(provider: str | None = None) -> Generator:
    provider = (provider or config.GENERATION_PROVIDER).strip().lower()
    if provider == "fake":
        return FakeGenerator()
    if provider == "openai":
        return OpenAIGenerator()
    raise ValueError(f"Unknown GENERATION_PROVIDER {provider!r}; expected 'fake' or 'openai'.")
