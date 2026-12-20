# RAG Study Assistant

[![CI](https://github.com/veerankyvijay/rag-study-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/veerankyvijay/rag-study-assistant/actions/workflows/ci.yml)

Ask questions about your own course PDFs and get an answer **with the page it came from**.

Built as a learning project for my Master in Data Science: I wanted one place to search
lecture notes and textbook chapters by meaning, not just by exact words.

## What it does

1. **Ingest** a PDF: read the text page by page, cut it into overlapping chunks of ~120 words.
2. **Embed** every chunk with a small sentence-transformers model (`all-MiniLM-L6-v2`,
   384 numbers per chunk, runs on CPU).
3. **Store** the vectors in **Postgres + pgvector** (production) or an in-memory numpy store
   (tests / quick local use).
4. **Ask**: embed the question, find the most similar chunks (cosine similarity), then write an
   answer:
   - with a free **Gemini** API key (env var `GEMINI_API_KEY`): the LLM answers using only those chunks;
   - without a key: an **extractive** answer (the best-matching sentences) - works fully offline.

## Architecture

```mermaid
flowchart LR
    U[User] -->|POST /ingest PDF| API[FastAPI app]
    U -->|POST /ask question| API
    API --> D[documents.py<br/>pypdf + chunking]
    D --> E[embeddings.py<br/>all-MiniLM-L6-v2 CPU]
    E --> V[(vector_store.py<br/>pgvector or in-memory)]
    API -->|question vector| V
    V -->|top-k chunks| A[answer.py]
    A -->|key set| G[Gemini free tier]
    A -->|no key| X[extractive answer]
    A -->|answer + sources| U
```

| File | Job |
|---|---|
| `app/documents.py` | PDF -> page text -> overlapping word chunks (with file + page) |
| `app/embeddings.py` | real model + a tiny hashing embedder for fast tests |
| `app/vector_store.py` | `InMemoryStore` and `PgVectorStore`, same 3 methods |
| `app/answer.py` | Gemini answer, or offline extractive fallback |
| `app/rag.py` | `RagPipeline`: ingest / retrieve / ask |
| `app/main.py` | REST API: `/health`, `/ingest`, `/ask` (Pydantic models) |
| `eval/` | 15 hand-written Q&A pairs, hit rate + MRR |

## How to run

Needs [uv](https://docs.astral.sh/uv/). Python 3.12 is installed by uv.

```bash
uv sync                                   # install (CPU-only PyTorch)
uv run pytest -q                          # tests (no model download, no database)
uv run uvicorn app.main:app --reload      # API on http://127.0.0.1:8000/docs
```

Try it:

```bash
curl -F "file=@data/sample/optimization_notes.pdf" localhost:8000/ingest
curl -H "Content-Type: application/json" -d '{"question":"What is a shadow price?"}' localhost:8000/ask
```

Your own PDFs from a folder (they stay local and are never committed - `*.pdf` is git-ignored):

```bash
uv run python scripts/ask_folder.py "path/to/your/pdfs" "What is an orthonormal basis?"
```

With Docker (API + Postgres/pgvector):

```bash
cp .env.example .env        # optional: add a free Gemini key
docker compose up --build
```

Retrieval evaluation:

```bash
uv run python -m eval.evaluate   # writes eval/results.md
```

## Results (measured on my laptop, CPU only)

**Retrieval quality**, 15 hand-written questions on the sample PDF (6 pages, 40-word chunks,
28 chunks). Hit@k = share of questions whose correct chunk is in the top k.
MRR = mean reciprocal rank (1.0 = always first).

| Embedder | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|---|
| word hashing (baseline) | 28 | 0.47 | 0.87 | 0.93 | 0.658 |
| all-MiniLM-L6-v2 | 28 | 0.40 | 0.87 | 0.93 | 0.628 |

Honest reading: on this small sample the neural model is **not better** than simple word
matching, because my questions reuse many words from the notes (e.g. "Bland's rule",
"slack variables"). Both find the right chunk in the top 3 for 13 of 15 questions.
Next step would be harder paraphrased questions and a larger set.

**Real course material**: 3 chapters of my Mathematics for Data Science textbook
(not in the repo) -> 511 chunks, ingested in **76 s** on CPU. For "What does the spectral
theorem say?" the top hit was the right section (Spectral Theorem for Hermitian matrices, p.19).

**Tests**: 13 pass locally + 1 pgvector test that runs in GitHub Actions against a real
Postgres/pgvector service container. Docker is built and smoke-tested in CI (no Docker on my PC).

## What I learned

- RAG is mostly **retrieval**: if the right chunk is not found, no LLM can fix the answer.
- Chunk size and overlap change the numbers a lot; measure instead of guessing.
- A simple baseline (word hashing) is important: it showed me the model's advantage is small here.
- Putting both vector stores behind the same 3-method interface made testing easy
  (fast in-memory tests, real pgvector in CI).
- Always have an offline fallback for the LLM step so the app and tests work without a key.
