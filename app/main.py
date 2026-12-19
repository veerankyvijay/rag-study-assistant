"""FastAPI REST API: /health, /ingest (upload a PDF) and /ask.

Run:  uv run uvicorn app.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""

import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.config import load_settings
from app.embeddings import SentenceTransformerEmbedder
from app.rag import RagPipeline
from app.vector_store import InMemoryStore, PgVectorStore, VectorStore


class AskRequest(BaseModel):
    """Body of POST /ask."""

    question: str = Field(min_length=3, examples=["What is the simplex method?"])
    top_k: int = Field(default=4, ge=1, le=20)


class Source(BaseModel):
    """One retrieved chunk shown to the user."""

    source: str
    page: int
    score: float
    text: str


class AskResponse(BaseModel):
    """Answer plus the chunks it was based on."""

    answer: str
    mode: str  # "gemini" or "extractive"
    sources: list[Source]


class IngestResponse(BaseModel):
    """Result of POST /ingest."""

    file: str
    chunks_added: int
    total_chunks: int


@lru_cache
def get_pipeline() -> RagPipeline:
    """Build the pipeline once (loading the model takes a few seconds)."""
    settings = load_settings()
    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    store: VectorStore
    if settings.database_url:
        store = PgVectorStore(settings.database_url, embedder.dim)
    else:
        store = InMemoryStore()
    return RagPipeline(embedder, store, settings)


app = FastAPI(title="RAG Study Assistant", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check; does not load the model."""
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse)
async def ingest(
    file: Annotated[UploadFile, File()], pipeline: Annotated[RagPipeline, Depends(get_pipeline)]
) -> IngestResponse:
    """Upload a PDF; it is chunked, embedded and stored."""
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a .pdf file")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "upload.pdf"
        path.write_bytes(await file.read())
        added = pipeline.ingest_pdf(path, source=file.filename)
    return IngestResponse(
        file=file.filename, chunks_added=added, total_chunks=pipeline.store.count()
    )


@app.post("/ask", response_model=AskResponse)
def ask(
    request: AskRequest, pipeline: Annotated[RagPipeline, Depends(get_pipeline)]
) -> AskResponse:
    """Answer a question from the ingested PDFs."""
    if pipeline.store.count() == 0:
        raise HTTPException(status_code=409, detail="No documents yet. Call /ingest first.")
    answer, mode, results = pipeline.ask(request.question, request.top_k)
    sources = [
        Source(source=r.chunk.source, page=r.chunk.page, score=round(r.score, 4), text=r.chunk.text)
        for r in results
    ]
    return AskResponse(answer=answer, mode=mode, sources=sources)
