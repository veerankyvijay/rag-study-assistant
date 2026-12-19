"""Store chunk vectors and find the closest ones to a question.

- InMemoryStore: numpy matrix in RAM. Used for tests and when no database is set.
- PgVectorStore: Postgres + pgvector extension. Used in production (docker-compose).
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from app.documents import Chunk


@dataclass
class SearchResult:
    """A chunk found by search and its cosine similarity to the question."""

    chunk: Chunk
    score: float


class VectorStore(Protocol):
    """Common interface so the rest of the app does not care which store is used."""

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...

    def search(self, query_vector: np.ndarray, k: int) -> list[SearchResult]: ...

    def count(self) -> int: ...


class InMemoryStore:
    """Keeps all vectors in one numpy matrix. Fine for a few thousand chunks."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """Append chunks and their vectors."""
        self.chunks.extend(chunks)
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])

    def search(self, query_vector: np.ndarray, k: int) -> list[SearchResult]:
        """Return the k chunks with the highest cosine similarity (vectors are unit length)."""
        if self.vectors is None:
            return []
        scores = self.vectors @ query_vector
        best = np.argsort(-scores)[:k]
        return [SearchResult(self.chunks[i], float(scores[i])) for i in best]

    def count(self) -> int:
        """Number of stored chunks."""
        return len(self.chunks)


class PgVectorStore:
    """Stores chunks in a Postgres table with a `vector` column (pgvector)."""

    def __init__(self, database_url: str, dim: int) -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        self.conn = psycopg.connect(database_url, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.conn.execute(
            f"""CREATE TABLE IF NOT EXISTS chunks (
                id BIGSERIAL PRIMARY KEY,
                source TEXT NOT NULL,
                page INT NOT NULL,
                text TEXT NOT NULL,
                embedding vector({int(dim)}) NOT NULL)"""
        )

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """Insert one row per chunk."""
        with self.conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (source, page, text, embedding) VALUES (%s, %s, %s, %s)",
                [(c.source, c.page, c.text, v) for c, v in zip(chunks, vectors, strict=True)],
            )

    def search(self, query_vector: np.ndarray, k: int) -> list[SearchResult]:
        """Use pgvector's cosine distance operator `<=>` (similarity = 1 - distance)."""
        rows = self.conn.execute(
            """SELECT source, page, text, 1 - (embedding <=> %s) AS score
               FROM chunks ORDER BY embedding <=> %s LIMIT %s""",
            (query_vector, query_vector, k),
        ).fetchall()
        return [SearchResult(Chunk(text=t, source=s, page=p), float(sc)) for s, p, t, sc in rows]

    def count(self) -> int:
        """Number of stored chunks."""
        return self.conn.execute("SELECT count(*) FROM chunks").fetchone()[0]

    def clear(self) -> None:
        """Delete all rows (used by tests)."""
        self.conn.execute("TRUNCATE chunks")
