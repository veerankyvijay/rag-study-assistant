"""Shared test fixtures: a fast pipeline that needs no model download and no database."""

from pathlib import Path

import pytest

from app.config import Settings
from app.embeddings import HashingEmbedder
from app.rag import RagPipeline
from app.vector_store import InMemoryStore

SAMPLE_PDF = Path(__file__).resolve().parents[1] / "data" / "sample" / "optimization_notes.pdf"


@pytest.fixture
def pipeline() -> RagPipeline:
    """Pipeline with the hashing embedder, in-memory store and no Gemini key."""
    settings = Settings(chunk_words=40, chunk_overlap=10, top_k=3, gemini_api_key="")
    return RagPipeline(HashingEmbedder(), InMemoryStore(), settings)
