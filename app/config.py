"""Settings read from environment variables (see .env.example)."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """All knobs of the app in one place."""

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    database_url: str = ""  # empty -> use the in-memory vector store
    gemini_api_key: str = ""  # empty -> use the offline extractive answer
    gemini_model: str = "gemini-2.5-flash"
    chunk_words: int = 120
    chunk_overlap: int = 30
    top_k: int = 4


def load_settings() -> Settings:
    """Build Settings from environment variables, falling back to defaults."""
    defaults = Settings()
    return Settings(
        embedding_model=os.getenv("EMBEDDING_MODEL", defaults.embedding_model),
        database_url=os.getenv("DATABASE_URL", ""),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_model=os.getenv("GEMINI_MODEL", defaults.gemini_model),
        chunk_words=int(os.getenv("CHUNK_WORDS", defaults.chunk_words)),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", defaults.chunk_overlap)),
        top_k=int(os.getenv("TOP_K", defaults.top_k)),
    )
