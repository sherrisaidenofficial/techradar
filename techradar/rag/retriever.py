from __future__ import annotations

from typing import Optional

from rank_bm25 import BM25Okapi

from techradar.rag.embedder import embed_query
from techradar.schema.document import KBBucket
from techradar.storage import vector


DENSE_WEIGHT = 0.3  # tuned via eval/tune_weights.py; BM25 dominates for domain-specific terminology


def retrieve(
    query: str,
    buckets: Optional[list[KBBucket]] = None,
    exclude_stale: bool = True,
    top_k: int = 5,
    dense_candidates: int = 20,
    dense_weight: float = DENSE_WEIGHT,
) -> list[dict]:
    query_vec = embed_query(query)

    candidates = vector.search(
        query_vector=query_vec,
        buckets=buckets,
        exclude_stale=exclude_stale,
        limit=dense_candidates,
    )

    if not candidates:
        return []

    reranked = _bm25_rerank(query, candidates, top_k, dense_weight)
    return reranked


def _bm25_rerank(query: str, candidates: list[dict], top_k: int, dense_weight: float = DENSE_WEIGHT) -> list[dict]:
    if len(candidates) <= top_k:
        return candidates

    tokenized_corpus = [c["chunk_text"].lower().split() for c in candidates]
    bm25 = BM25Okapi(tokenized_corpus)

    query_tokens = query.lower().split()
    bm25_scores = bm25.get_scores(query_tokens)

    max_dense = max(c["score"] for c in candidates) or 1.0
    max_bm25 = max(bm25_scores) or 1.0

    scored = []
    for i, candidate in enumerate(candidates):
        dense_norm = candidate["score"] / max_dense
        bm25_norm = bm25_scores[i] / max_bm25
        combined = dense_weight * dense_norm + (1 - dense_weight) * bm25_norm
        scored.append((combined, candidate))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]
