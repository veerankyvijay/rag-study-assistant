"""Measure retrieval quality on 15 hand-written question/answer pairs.

Compares the real embedding model with a simple word-hashing baseline.
Run:  uv run python -m eval.evaluate
Writes eval/results.md.
"""

import json
import time
from pathlib import Path

from app.config import Settings
from app.embeddings import Embedder, HashingEmbedder, SentenceTransformerEmbedder
from app.rag import RagPipeline
from app.vector_store import InMemoryStore
from eval.metrics import first_hit_rank, hit_rate_at_k, mean_reciprocal_rank

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "data" / "sample" / "optimization_notes.pdf"
K = 5
# Small chunks make the task harder (more candidates) and the numbers more telling.
SETTINGS = Settings(chunk_words=40, chunk_overlap=10, top_k=K)


def evaluate(embedder: Embedder, qa_pairs: list[dict]) -> dict[str, float]:
    """Ingest the sample PDF and score retrieval for every question."""
    pipeline = RagPipeline(embedder, InMemoryStore(), SETTINGS)
    n_chunks = pipeline.ingest_pdf(PDF)
    start = time.perf_counter()
    ranks = []
    for pair in qa_pairs:
        texts = [r.chunk.text for r in pipeline.retrieve(pair["question"], K)]
        ranks.append(first_hit_rank(texts, pair["expected"]))
    ms_per_query = (time.perf_counter() - start) * 1000 / len(qa_pairs)
    return {
        "chunks": n_chunks,
        "hit@1": hit_rate_at_k(ranks, 1),
        "hit@3": hit_rate_at_k(ranks, 3),
        "hit@5": hit_rate_at_k(ranks, 5),
        "mrr": mean_reciprocal_rank(ranks),
        "ms_per_query": ms_per_query,
    }


def main() -> None:
    """Run both embedders and write a markdown table."""
    qa_pairs = json.loads((ROOT / "eval" / "qa_pairs.json").read_text(encoding="utf-8"))
    rows = {
        "word hashing (baseline)": evaluate(HashingEmbedder(), qa_pairs),
        "all-MiniLM-L6-v2": evaluate(SentenceTransformerEmbedder(), qa_pairs),
    }
    lines = [
        f"Retrieval on {len(qa_pairs)} questions, sample PDF, "
        f"chunks of {SETTINGS.chunk_words} words (overlap {SETTINGS.chunk_overlap}).",
        "",
        "| Embedder | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR | ms/query (CPU) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in rows.items():
        lines.append(
            f"| {name} | {m['chunks']} | {m['hit@1']:.2f} | {m['hit@3']:.2f} | "
            f"{m['hit@5']:.2f} | {m['mrr']:.3f} | {m['ms_per_query']:.1f} |"
        )
    report = "\n".join(lines)
    (ROOT / "eval" / "results.md").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
