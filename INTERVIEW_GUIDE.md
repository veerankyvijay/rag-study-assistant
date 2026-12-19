# Interview Guide: rag-study-assistant

Plain-English notes so I can explain this project in an interview. This is a personal
learning project, not job experience.

## 1. The skills, each in 3 sentences

**RAG (retrieval augmented generation).** A language model only knows what it was trained on,
so RAG first *retrieves* relevant text from my own documents and then lets the model
*generate* an answer from that text. This reduces made-up answers and lets me show the source.
The two halves are retrieval (search) and generation (writing the answer).

**Embeddings.** An embedding is a list of numbers that represents the meaning of a text.
Texts with similar meaning get vectors that point in similar directions, measured with cosine
similarity. I use `all-MiniLM-L6-v2` from sentence-transformers: 384 numbers, small, runs on CPU.

**Vector database (pgvector).** A vector database stores embeddings and quickly finds the ones
closest to a query vector. pgvector is an extension that adds a `vector` column type and
distance operators (like `<=>` for cosine distance) to normal Postgres. For tests I use an
in-memory numpy store with the same interface.

**FastAPI + Pydantic.** FastAPI is a Python web framework for REST APIs with automatic docs at
`/docs`. Pydantic models describe the request and response shapes and validate them (for
example, a question must be at least 3 characters). Wrong input gets a clear 422 error for free.

**LLM answer step (Gemini, with fallback).** If a free Gemini API key is set as an environment
variable, the app sends the question plus the retrieved chunks to Gemini with a strict prompt
("answer only from the context"). Without a key, or if the call fails, it picks the best
matching sentences itself (extractive answer). So the app and tests always work offline.

**Retrieval evaluation (hit rate, MRR).** I wrote 15 questions and, for each, a phrase that the
correct chunk must contain. Hit@k is the share of questions where that chunk is in the top k
results; MRR averages 1/rank of the first correct chunk. These numbers tell me if a change
(chunk size, model) really helps.

**pytest.** pytest runs small functions that check my code automatically. I use fixtures to
build a fast pipeline (hashing embedder, in-memory store) so tests run in about 2 seconds.
FastAPI's `TestClient` lets me call the API in tests without starting a server.

**Docker + docker-compose.** A Dockerfile describes how to build an image that contains Python,
the dependencies, the code and the downloaded model. docker-compose starts two containers
together: my API and Postgres with pgvector. Docker is not installed on my PC, so the build is
proven in CI.

**GitHub Actions CI.** CI runs automatically on every push. My workflow runs ruff (linter),
pytest (with a real pgvector Postgres as a service container), then builds the Docker image
and checks `/health`. If anything fails, the commit is marked red.

## 2. How the project uses them (key files)

**`app/documents.py`**
- `read_pdf_pages` uses `pypdf.PdfReader` to get the text of each page.
- `chunk_text` cleans whitespace, splits into words and takes windows of `chunk_words` words,
  moving forward by `chunk_words - overlap`, so neighbouring chunks share a few words.
- `pdf_to_chunks` returns `Chunk(text, source, page)` objects, so every answer can cite file + page.

**`app/embeddings.py`**
- `SentenceTransformerEmbedder` loads the model on `device="cpu"` and calls
  `encode(..., normalize_embeddings=True)`, so each vector has length 1 (then dot product = cosine).
- `HashingEmbedder` hashes each word into one of 256 buckets and counts; it is a fast,
  download-free stand-in for tests and a baseline in the evaluation.

**`app/vector_store.py`**
- `VectorStore` is a `Protocol` with three methods: `add`, `search`, `count`.
- `InMemoryStore.search` computes `vectors @ query_vector` (all similarities at once) and
  `argsort` picks the top k.
- `PgVectorStore` creates the extension and a table with `embedding vector(384)`, inserts rows
  with `executemany`, and searches with `ORDER BY embedding <=> %s LIMIT k`
  (similarity = 1 - cosine distance).

**`app/answer.py`**
- `PROMPT` tells the LLM to answer only from the context and cite `[file p.page]`.
- `gemini_answer` posts to the Gemini REST endpoint with the key in a header (never in code).
- `generate_answer` tries Gemini only if a key exists and falls back to `extractive_answer`
  on any HTTP error; it returns which mode was used.

**`app/rag.py`**
- `RagPipeline.ingest_pdf`: chunk -> embed all chunks in one batch -> `store.add`.
- `retrieve`: embed the question -> `store.search`.
- `ask`: retrieve, then `generate_answer`.

**`app/main.py`**
- Pydantic models `AskRequest` (question min length 3, `top_k` 1-20), `AskResponse`, `Source`.
- `get_pipeline` is cached with `lru_cache` so the model loads once; it picks pgvector when
  `DATABASE_URL` is set, otherwise in-memory.
- `/ingest` rejects non-PDF files (400), `/ask` returns 409 if nothing was ingested yet.
- Tests replace `get_pipeline` via `app.dependency_overrides`.

**`eval/metrics.py` + `eval/evaluate.py`**
- `first_hit_rank` finds the rank of the first retrieved chunk containing the expected phrase.
- `evaluate` ingests the sample PDF and scores both embedders; results go to `eval/results.md`.

## 3. Likely interview questions (my short answers)

1. **What is RAG and why use it?** I retrieve relevant chunks from my documents and give them
   to the LLM as context. That way answers are based on my notes, can cite pages, and I do not
   need to retrain any model.
2. **Why do you split documents into chunks?** Embeddings of very long texts blur many topics
   together, and LLM context is limited. I used about 120 words with 30 words overlap so a
   sentence on a border is not lost.
3. **How did you pick the chunk size?** I started with a common size and measured with my
   evaluation set; for the evaluation I used smaller 40-word chunks to make retrieval harder
   and the differences visible.
4. **Which embedding model and why?** all-MiniLM-L6-v2: small (about 90 MB), 384 dimensions,
   fast on CPU. My laptop has little RAM, so a small model was a hard requirement.
5. **What is cosine similarity?** It measures the angle between two vectors: 1 means same
   direction. I normalise vectors to length 1, so cosine is just the dot product.
6. **Why pgvector and not a dedicated vector DB?** Postgres is already a common database, and
   pgvector adds vector search to it, so metadata and vectors live in one place. For a few
   thousand chunks it is more than enough.
7. **How would you make search faster for millions of chunks?** Add an approximate index in
   pgvector, like HNSW or IVFFlat, which trades a little accuracy for much faster search.
8. **How do you test without downloading the model or running Postgres?** Both are behind small
   interfaces. Tests use a hashing embedder and an in-memory store; one extra test runs against
   a real pgvector database in GitHub Actions.
9. **What are hit rate and MRR?** Hit@k is the share of questions where the right chunk is in
   the top k. MRR is the average of 1 divided by the rank of the first right chunk.
10. **What were your results?** Both embedders reached Hit@3 0.87 and Hit@5 0.93 on 15 questions.
    The word-hashing baseline had MRR 0.658 and MiniLM 0.628, so the model was not better on
    this small set.
11. **Why was the model not better?** My questions reused many exact words from the notes, which
    favours word matching. I would add paraphrased questions and a bigger set, and maybe try
    hybrid search (keywords + embeddings).
12. **How do you reduce hallucinations?** The prompt says to answer only from the context and to
    say "I could not find this" otherwise, and I return the sources so the user can check.
13. **What happens without an API key?** The app returns an extractive answer: the sentences that
    share the most words with the question. Everything still runs offline and tests pass.
14. **How do you handle secrets?** The Gemini key comes from an environment variable; only
    `.env.example` is in git, and `.env` and all private PDFs are in `.gitignore`.
15. **What does your CI do?** On every push: ruff lint, pytest with a pgvector service container,
    then docker build and a `/health` smoke test of the container.

## 4. Say this in 60 seconds

"I built a RAG study assistant to search my own Master's course PDFs. You upload a PDF through
a FastAPI endpoint; it is split into overlapping chunks, embedded with a small
sentence-transformers model on CPU, and stored in Postgres with pgvector. When you ask a
question, I embed it, retrieve the most similar chunks, and either let Gemini write an answer
from only those chunks, or, without an API key, return the best matching sentences. Every
answer shows file and page. I measured retrieval on 15 hand-written questions: hit rate at 3
was 0.87, and, interestingly, a simple word-hashing baseline did as well as the neural model,
which taught me to always compare against a baseline. The project has pytest tests, a Docker
and docker-compose setup, and GitHub Actions CI that lints, tests against a real pgvector
database and builds the Docker image."

## 5. Learn more (free, links checked 20 Dec 2026)

1. Sentence Transformers documentation - https://sbert.net/
2. pgvector README (operators, HNSW/IVFFlat indexes) - https://github.com/pgvector/pgvector
3. FastAPI tutorial - https://fastapi.tiangolo.com/tutorial/
