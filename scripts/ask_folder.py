"""Ingest every PDF in a folder (e.g. your own course slides) and ask questions.

Your PDFs stay on your computer; nothing is uploaded unless GEMINI_API_KEY is set.
Run:  uv run python scripts/ask_folder.py "path/to/pdfs" "What is a convex set?"
"""

import sys
import time
from pathlib import Path

from app.config import load_settings
from app.embeddings import SentenceTransformerEmbedder
from app.rag import RagPipeline
from app.vector_store import InMemoryStore


def main(folder: str, questions: list[str]) -> None:
    """Ingest all PDFs in `folder`, then print answer + top sources for each question."""
    pipeline = RagPipeline(SentenceTransformerEmbedder(), InMemoryStore(), load_settings())
    start = time.perf_counter()
    for pdf in sorted(Path(folder).glob("*.pdf")):
        print(f"ingested {pdf.name}: {pipeline.ingest_pdf(pdf)} chunks")
    print(f"total {pipeline.store.count()} chunks in {time.perf_counter() - start:.1f} s\n")
    for question in questions:
        answer, mode, sources = pipeline.ask(question)
        print(f"Q: {question}\nA ({mode}): {answer}")
        for s in sources:
            print(f"   - {s.chunk.source} p.{s.chunk.page} (score {s.score:.2f})")
        print()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
