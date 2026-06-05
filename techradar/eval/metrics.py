from __future__ import annotations

from typing import Optional


def retrieval_precision_at_k(
    retrieved: list[dict],
    relevant_keywords: list[str],
    k: int = 5,
) -> float:
    """
    Keyword-based proxy for precision@k.
    A chunk is considered relevant if it contains at least one relevant keyword.
    """
    if not retrieved:
        return 0.0

    top_k = retrieved[:k]
    keywords_lower = [kw.lower() for kw in relevant_keywords]

    hits = 0
    for chunk in top_k:
        text = chunk.get("chunk_text", "").lower()
        if any(kw in text for kw in keywords_lower):
            hits += 1

    return hits / len(top_k)


def stale_citation_rate(briefs: list[dict]) -> float:
    """
    Fraction of evidence items across all briefs that are stale and not flagged.
    An item is 'unflagged stale' if is_stale is True but the excerpt or title
    does not contain '[STALE]' or 'stale'.
    """
    total = 0
    unflagged_stale = 0

    for brief in briefs:
        for item in brief.get("evidence", []):
            total += 1
            if item.get("is_stale"):
                title = (item.get("title") or "").lower()
                excerpt = (item.get("excerpt") or "").lower()
                if "stale" not in title and "stale" not in excerpt:
                    unflagged_stale += 1

    if total == 0:
        return 0.0

    return unflagged_stale / total


def bucket_coverage(retrieved: list[dict], expected_buckets: list[str]) -> float:
    """
    Fraction of expected buckets represented in retrieved chunks.
    """
    if not expected_buckets:
        return 1.0

    found_buckets = {c.get("kb_bucket") for c in retrieved}
    covered = sum(1 for b in expected_buckets if b in found_buckets)
    return covered / len(expected_buckets)
