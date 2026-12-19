"""Retrieval metrics: hit rate @ k and MRR (mean reciprocal rank)."""


def first_hit_rank(retrieved_texts: list[str], expected: str) -> int | None:
    """1-based rank of the first text that contains `expected` (case-insensitive), else None."""
    needle = expected.lower()
    for rank, text in enumerate(retrieved_texts, start=1):
        if needle in text.lower():
            return rank
    return None


def hit_rate_at_k(ranks: list[int | None], k: int) -> float:
    """Share of questions whose correct chunk is in the top k."""
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    """Average of 1/rank (0 when the correct chunk was not retrieved at all)."""
    return sum(1 / r for r in ranks if r is not None) / len(ranks)
