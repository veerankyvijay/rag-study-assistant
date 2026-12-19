"""The RAG pipeline: ingest PDFs, then retrieve + answer questions."""

from pathlib import Path

from app.answer import generate_answer
from app.config import Settings
from app.documents import pdf_to_chunks
from app.embeddings import Embedder
from app.vector_store import SearchResult, VectorStore


class RagPipeline:
    """Glues together chunking, embedding, the vector store and the answer step."""

    def __init__(self, embedder: Embedder, store: VectorStore, settings: Settings) -> None:
        self.embedder = embedder
        self.store = store
        self.settings = settings

    def ingest_pdf(self, path: str | Path, source: str | None = None) -> int:
        """Chunk a PDF, embed every chunk and save it. Returns the number of chunks."""
        chunks = pdf_to_chunks(
            path, self.settings.chunk_words, self.settings.chunk_overlap, source=source
        )
        if chunks:
            vectors = self.embedder.embed([c.text for c in chunks])
            self.store.add(chunks, vectors)
        return len(chunks)

    def retrieve(self, question: str, k: int | None = None) -> list[SearchResult]:
        """Embed the question and return the k most similar chunks."""
        query_vector = self.embedder.embed([question])[0]
        return self.store.search(query_vector, k or self.settings.top_k)

    def ask(self, question: str, k: int | None = None) -> tuple[str, str, list[SearchResult]]:
        """Retrieve context and write an answer. Returns (answer, mode, sources)."""
        results = self.retrieve(question, k)
        answer, mode = generate_answer(
            question, results, self.settings.gemini_api_key, self.settings.gemini_model
        )
        return answer, mode, results
