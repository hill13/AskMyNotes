"""Central configuration, read once from the environment (.env supported)."""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    # tolerate inline comments in .env files: "10485760  # 10 MB"
    return int(raw.split("#", 1)[0].strip())


DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://askmynotes:askmynotes@localhost:5434/askmynotes"
)
# Seconds to wait for a connection. Short for local dev; a hosted DB with cold
# starts (e.g. after deploy) may need this raised via .env.
DB_CONNECT_TIMEOUT = _int("DB_CONNECT_TIMEOUT", 5)

# Two different limits, enforced at two different moments. See limits.py.
MAX_FILE_BYTES = _int("MAX_FILE_BYTES", 10 * 1024 * 1024)
MAX_DOCUMENT_TOKENS = _int("MAX_DOCUMENT_TOKENS", 50_000)

# Chosen by a measured sweep (100/200/400/800 at k=5), not guessed: 200 had the
# best MRR. Slides run ~70-100 tokens/page, so 200 is about two slides.
CHUNK_TOKENS = _int("CHUNK_TOKENS", 200)
CHUNK_OVERLAP_TOKENS = _int("CHUNK_OVERLAP_TOKENS", 25)

EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "fake").strip().lower()
EMBEDDING_DIM = _int("EMBEDDING_DIM", 1536)
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Generation. "fake" by default, like embeddings: spending money needs an
# explicit opt-in.
GENERATION_PROVIDER = os.getenv("GENERATION_PROVIDER", "fake").strip().lower()
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
# Output cap (decisions.md #13). Hitting it shows up as finish_reason == "length".
MAX_ANSWER_TOKENS = _int("MAX_ANSWER_TOKENS", 400)
# Relevance gate (decisions.md #10). Deliberately LOW: measured out-of-scope
# questions scored 0.34-0.37 while weak in-scope ones scored ~0.39, so no
# threshold separates near misses. The gate only stops questions far from all
# notes; near misses are the prompt's job.
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.25").split("#", 1)[0])

# cl100k_base is the tokenizer used by text-embedding-3-* and gpt-4o-class models.
TOKENIZER_ENCODING = os.getenv("TOKENIZER_ENCODING", "cl100k_base")
