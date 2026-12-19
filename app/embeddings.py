"""Turn text into vectors (embeddings).

Two embedders share one tiny interface (`dim` and `embed`):
- SentenceTransformerEmbedder: the real model (all-MiniLM-L6-v2, 384 numbers, CPU).
- HashingEmbedder: a fast word-hashing stand-in, used in unit tests (no download).
"""

import hashlib
import re
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    """Anything that can turn a list of texts into a matrix of unit vectors."""

    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Wraps a small sentence-transformers model running on the CPU."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # heavy import, load lazily

        self.model = SentenceTransformer(model_name, device="cpu")
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one normalised vector per text (shape: len(texts) x dim)."""
        vectors = self.model.encode(texts, batch_size=16, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)


class HashingEmbedder:
    """Bag-of-words vectors made with a hash function. Fast and deterministic."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        """Count hashed words per text, then scale each row to length 1."""
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim
                matrix[row, bucket] += 1.0
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.maximum(norms, 1e-9)
