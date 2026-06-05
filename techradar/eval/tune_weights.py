from __future__ import annotations

import yaml
from techradar.eval.metrics import retrieval_precision_at_k
from techradar.rag.embedder import embed_query
from techradar.rag.retriever import _bm25_rerank
from techradar.schema.document import KBBucket
from techradar.storage import vector


QUERIES_PATH = "techradar/eval/queries.yaml"


def load_queries():
    with open(QUERIES_PATH) as f:
        return yaml.safe_load(f)["queries"]


def eval_at_weight(queries: list[dict], dense_weight: float, top_k: int = 5) -> float:
    scores = []
    for q in queries:
        bucket_str = q.get("bucket")
        buckets = None
        if bucket_str:
            try:
                buckets = [KBBucket(bucket_str)]
            except ValueError:
                pass

        query_vec = embed_query(q["query"])
        candidates = vector.search(
            query_vector=query_vec,
            buckets=buckets,
            exclude_stale=True,
            limit=20,
        )

        if not candidates:
            continue

        retrieved = _bm25_rerank(q["query"], candidates, top_k, dense_weight)
        precision = retrieval_precision_at_k(
            retrieved=retrieved,
            relevant_keywords=q.get("relevant_keywords", []),
            k=top_k,
        )
        scores.append(precision)

    return sum(scores) / len(scores) if scores else 0.0


def main():
    queries = load_queries()

    print(f"Tuning BM25/dense weights over {len(queries)} queries...\n")
    print(f"{'dense_weight':>12}  {'bm25_weight':>11}  {'precision@5':>11}")
    print("-" * 40)

    best_weight = 0.6
    best_score = 0.0

    for i in range(11):
        dense_weight = round(i / 10, 1)
        score = eval_at_weight(queries, dense_weight)
        marker = " <-- best" if score > best_score else ""
        if score > best_score:
            best_score = score
            best_weight = dense_weight
        print(f"{dense_weight:>12.1f}  {1-dense_weight:>11.1f}  {score:>11.4f}{marker}")

    print(f"\nBest dense_weight = {best_weight} (precision@5 = {best_score:.4f})")
    print(f"\nUpdate DENSE_WEIGHT in techradar/rag/retriever.py to {best_weight}")


if __name__ == "__main__":
    main()
