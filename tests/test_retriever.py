from __future__ import annotations

from techradar.eval.metrics import bucket_coverage, retrieval_precision_at_k, stale_citation_rate
from techradar.rag.chunker import chunk_document
from techradar.schema.document import DocType, Document, KBBucket, StorageMode
from datetime import datetime, timezone


def make_doc(**kwargs):
    defaults = dict(
        document_id="abc123",
        canonical_url="https://arxiv.org/abs/2401.00001",
        source="arxiv",
        doc_type=DocType.arxiv_paper,
        kb_bucket=KBBucket.research,
        fetch_date=datetime.now(timezone.utc),
        last_checked_date=datetime.now(timezone.utc),
        title="Grid Voltage Stability",
        abstract="This paper studies voltage stability in power grids using control algorithms.",
        storage_mode=StorageMode.abstract_only,
        content_hash="abc",
    )
    defaults.update(kwargs)
    return Document(**defaults)


def test_chunk_document_produces_chunks():
    doc = make_doc()
    chunks = chunk_document(doc)
    assert len(chunks) > 0
    assert all(c.document_id == doc.document_id for c in chunks)
    assert all(c.kb_bucket == doc.kb_bucket for c in chunks)


def test_chunk_inherits_stale_flag():
    doc = make_doc(is_stale=True)
    chunks = chunk_document(doc)
    assert all(c.is_stale for c in chunks)


def test_chunk_empty_document():
    doc = make_doc(title="", abstract=None, full_text=None)
    chunks = chunk_document(doc)
    assert chunks == []


def test_precision_at_k_full_match():
    chunks = [
        {"chunk_text": "voltage stability control in power grids", "kb_bucket": "research"},
        {"chunk_text": "voltage regulation and stability analysis", "kb_bucket": "research"},
    ]
    score = retrieval_precision_at_k(chunks, ["voltage", "stability"], k=5)
    assert score == 1.0


def test_precision_at_k_no_match():
    chunks = [{"chunk_text": "unrelated text about cats", "kb_bucket": "research"}]
    score = retrieval_precision_at_k(chunks, ["voltage", "grid"], k=5)
    assert score == 0.0


def test_stale_citation_rate_no_stale():
    briefs = [{"evidence": [{"title": "Doc 1", "is_stale": False, "excerpt": "some text"}]}]
    assert stale_citation_rate(briefs) == 0.0


def test_stale_citation_rate_flagged():
    briefs = [{"evidence": [{"title": "Doc [STALE]", "is_stale": True, "excerpt": "stale content"}]}]
    assert stale_citation_rate(briefs) == 0.0


def test_stale_citation_rate_unflagged():
    briefs = [{"evidence": [{"title": "Doc 1", "is_stale": True, "excerpt": "some content"}]}]
    assert stale_citation_rate(briefs) == 1.0


def test_bucket_coverage_full():
    retrieved = [
        {"kb_bucket": "research"},
        {"kb_bucket": "regulatory"},
    ]
    assert bucket_coverage(retrieved, ["research", "regulatory"]) == 1.0


def test_bucket_coverage_partial():
    retrieved = [{"kb_bucket": "research"}]
    assert bucket_coverage(retrieved, ["research", "regulatory"]) == 0.5
