from __future__ import annotations

import os
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

from techradar.schema.document import Chunk, KBBucket


COLLECTION = "techradar_chunks"
VECTOR_SIZE = 384  # all-MiniLM-L6-v2

_client: Optional[QdrantClient] = None


def client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(
            host=os.getenv("QDRANT_HOST", "localhost"),
            port=int(os.getenv("QDRANT_PORT", "6333")),
        )
    return _client


def ensure_collection() -> None:
    c = client()
    existing = [col.name for col in c.get_collections().collections]
    if COLLECTION not in existing:
        c.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
        c.create_payload_index(
            collection_name=COLLECTION,
            field_name="kb_bucket",
            field_schema="keyword",
        )
        c.create_payload_index(
            collection_name=COLLECTION,
            field_name="is_stale",
            field_schema="bool",
        )
        c.create_payload_index(
            collection_name=COLLECTION,
            field_name="doc_type",
            field_schema="keyword",
        )


def upsert_chunk(chunk: Chunk, embedding: list[float]) -> None:
    client().upsert(
        collection_name=COLLECTION,
        points=[
            PointStruct(
                id=int(chunk.chunk_id, 16) % (2**63),
                vector=embedding,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "kb_bucket": chunk.kb_bucket.value,
                    "source": chunk.source,
                    "doc_type": chunk.doc_type.value,
                    "chunk_index": chunk.chunk_index,
                    "chunk_text": chunk.chunk_text,
                    "pub_date": chunk.pub_date.isoformat() if chunk.pub_date else None,
                    "is_stale": chunk.is_stale,
                },
            )
        ],
    )


def upsert_chunks_batch(chunks: list[tuple[Chunk, list[float]]]) -> None:
    points = []
    for chunk, embedding in chunks:
        points.append(
            PointStruct(
                id=int(chunk.chunk_id, 16) % (2**63),
                vector=embedding,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "kb_bucket": chunk.kb_bucket.value,
                    "source": chunk.source,
                    "doc_type": chunk.doc_type.value,
                    "chunk_index": chunk.chunk_index,
                    "chunk_text": chunk.chunk_text,
                    "pub_date": chunk.pub_date.isoformat() if chunk.pub_date else None,
                    "is_stale": chunk.is_stale,
                },
            )
        )
    client().upsert(collection_name=COLLECTION, points=points)


def search(
    query_vector: list[float],
    buckets: Optional[list[KBBucket]] = None,
    exclude_stale: bool = True,
    limit: int = 20,
) -> list[dict]:
    must_conditions = []

    if buckets:
        must_conditions.append(
            FieldCondition(
                key="kb_bucket",
                match=MatchValue(value=buckets[0].value) if len(buckets) == 1
                else MatchAny(any=[b.value for b in buckets]),
            )
        )

    if exclude_stale:
        must_conditions.append(
            FieldCondition(key="is_stale", match=MatchValue(value=False))
        )

    query_filter = Filter(must=must_conditions) if must_conditions else None

    results = client().query_points(
        collection_name=COLLECTION,
        query=query_vector,
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
    ).points

    return [
        {**hit.payload, "score": hit.score}
        for hit in results
    ]


def delete_by_document(document_id: str) -> None:
    client().delete(
        collection_name=COLLECTION,
        points_selector=FilterSelector(
            filter=Filter(
                must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
            )
        ),
    )


def collection_stats() -> dict:
    info = client().get_collection(COLLECTION)
    return {
        "total_chunks": info.points_count,
        "collection": COLLECTION,
    }
