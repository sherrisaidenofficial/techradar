from __future__ import annotations

from datetime import date, datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from techradar.schema.document import DocType, Document, KBBucket, StorageMode
from techradar.storage import db


def make_doc(**kwargs) -> Document:
    defaults = dict(
        document_id="abc123",
        canonical_url="https://arxiv.org/abs/2401.00001",
        source="arxiv",
        doc_type=DocType.arxiv_paper,
        kb_bucket=KBBucket.research,
        fetch_date=datetime.now(timezone.utc),
        last_checked_date=datetime.now(timezone.utc),
        title="Test Paper",
        abstract="A test abstract.",
        storage_mode=StorageMode.abstract_only,
        content_hash=Document.hash_content("Test Paper\n\nA test abstract."),
    )
    defaults.update(kwargs)
    return Document(**defaults)


def test_document_make_id_is_deterministic():
    url = "https://arxiv.org/abs/2401.00001"
    assert Document.make_id(url) == Document.make_id(url)


def test_document_hash_changes_with_content():
    h1 = Document.hash_content("hello")
    h2 = Document.hash_content("world")
    assert h1 != h2


def test_document_natural_key():
    doc = make_doc()
    assert doc.natural_key == "https://arxiv.org/abs/2401.00001::1"


def test_upsert_new_document(tmp_path):
    db_path = str(tmp_path / "test.duckdb")
    with patch.dict("os.environ", {"DUCKDB_PATH": db_path}):
        import importlib
        import techradar.storage.db as db_module
        importlib.reload(db_module)

        conn = db_module._conn()
        db_module.migrate(conn)

        doc = make_doc()
        result = db_module.upsert_document(conn, doc)
        assert result == "new"

        result2 = db_module.upsert_document(conn, doc)
        assert result2 == "skipped"

        conn.close()


def test_upsert_updated_document(tmp_path):
    db_path = str(tmp_path / "test.duckdb")
    with patch.dict("os.environ", {"DUCKDB_PATH": db_path}):
        import importlib
        import techradar.storage.db as db_module
        importlib.reload(db_module)

        conn = db_module._conn()
        db_module.migrate(conn)

        doc = make_doc()
        db_module.upsert_document(conn, doc)

        updated = make_doc(
            abstract="Updated abstract with new content.",
            content_hash=Document.hash_content("Test Paper\n\nUpdated abstract with new content."),
        )
        result = db_module.upsert_document(conn, updated)
        assert result == "updated"

        conn.close()
