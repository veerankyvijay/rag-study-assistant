"""Integration test for the Postgres + pgvector store.

Skipped unless DATABASE_URL points to a Postgres with pgvector (CI starts one).
"""

import os

import pytest

from app.documents import Chunk
from app.embeddings import HashingEmbedder

pytestmark = pytest.mark.pgvector


@pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="needs DATABASE_URL")
def test_pgvector_store_round_trip() -> None:
    from app.vector_store import PgVectorStore

    embedder = HashingEmbedder()
    store = PgVectorStore(os.environ["DATABASE_URL"], embedder.dim)
    store.clear()
    texts = ["duality and shadow prices", "branch and bound for integer programs"]
    store.add([Chunk(t, "notes.pdf", 3) for t in texts], embedder.embed(texts))
    results = store.search(embedder.embed(["integer programs branch"])[0], k=1)
    assert store.count() == 2
    assert results[0].chunk.text == texts[1]
    assert results[0].chunk.page == 3
