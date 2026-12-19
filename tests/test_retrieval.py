"""Tests for embeddings, the in-memory vector store, metrics and the answer step."""

import numpy as np

from app.answer import extractive_answer, generate_answer
from app.documents import Chunk
from app.embeddings import HashingEmbedder
from app.vector_store import InMemoryStore, SearchResult
from eval.metrics import first_hit_rank, hit_rate_at_k, mean_reciprocal_rank
from tests.conftest import SAMPLE_PDF


def test_embeddings_are_unit_length() -> None:
    vectors = HashingEmbedder().embed(["simplex method", "dual variables"])
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_store_returns_most_similar_chunk_first() -> None:
    embedder = HashingEmbedder()
    texts = ["the simplex method pivots", "gradient descent step size", "binary variables"]
    store = InMemoryStore()
    store.add([Chunk(t, "x.pdf", 1) for t in texts], embedder.embed(texts))
    results = store.search(embedder.embed(["gradient descent"])[0], k=2)
    assert results[0].chunk.text == "gradient descent step size"
    assert results[0].score >= results[1].score
    assert store.count() == 3


def test_pipeline_finds_bland_rule(pipeline) -> None:
    pipeline.ingest_pdf(SAMPLE_PDF)
    answer, mode, sources = pipeline.ask("Which rule prevents cycling in the simplex method?")
    assert mode == "extractive"  # no key in tests
    assert any("Bland" in s.chunk.text for s in sources)
    assert answer


def test_extractive_answer_without_match() -> None:
    results = [SearchResult(Chunk("Cats sleep a lot.", "a.pdf", 1), 0.1)]
    assert "could not find" in extractive_answer("simplex pivot rule", results)


def test_gemini_failure_falls_back_to_extractive(monkeypatch) -> None:
    import httpx

    def broken_post(*args, **kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "post", broken_post)
    results = [SearchResult(Chunk("Bland's rule prevents cycling.", "a.pdf", 2), 0.9)]
    _, mode = generate_answer("What prevents cycling?", results, api_key="fake", model="m")
    assert mode == "extractive"


def test_metrics() -> None:
    assert first_hit_rank(["abc", "the Incumbent"], "incumbent") == 2
    ranks = [1, 2, None, 4]
    assert hit_rate_at_k(ranks, 2) == 0.5
    assert mean_reciprocal_rank(ranks) == (1 + 0.5 + 0.25) / 4
