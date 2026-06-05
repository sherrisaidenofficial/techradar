from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import datetime
from typing import Generator, Optional

import duckdb

from techradar.schema.document import Document, RunLog


DB_PATH = os.getenv("DUCKDB_PATH", "./data/techradar.duckdb")


def _conn() -> duckdb.DuckDBPyConnection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return duckdb.connect(DB_PATH)


@contextmanager
def connection() -> Generator[duckdb.DuckDBPyConnection, None, None]:
    conn = _conn()
    try:
        yield conn
    finally:
        conn.close()


def migrate(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            document_id      VARCHAR PRIMARY KEY,
            canonical_url    VARCHAR NOT NULL,
            source           VARCHAR NOT NULL,
            doc_type         VARCHAR NOT NULL,
            kb_bucket        VARCHAR NOT NULL,
            pub_date         DATE,
            fetch_date       TIMESTAMP NOT NULL,
            last_checked_date TIMESTAMP NOT NULL,
            title            VARCHAR NOT NULL,
            abstract         VARCHAR,
            full_text        VARCHAR,
            domain_tags      VARCHAR[],
            arxiv_id         VARCHAR,
            doi              VARCHAR,
            osti_id          VARCHAR,
            docket_number    VARCHAR,
            version          VARCHAR NOT NULL DEFAULT '1',
            superseded_by    VARCHAR,
            storage_mode     VARCHAR NOT NULL,
            content_hash     VARCHAR NOT NULL,
            is_stale         BOOLEAN NOT NULL DEFAULT false,
            stale_reason     VARCHAR
        )
    """)

    conn.execute("CREATE SEQUENCE IF NOT EXISTS run_logs_id_seq START 1")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS run_logs (
            id               INTEGER PRIMARY KEY DEFAULT nextval('run_logs_id_seq'),
            source           VARCHAR NOT NULL,
            started_at       TIMESTAMP NOT NULL,
            finished_at      TIMESTAMP,
            fetched          INTEGER DEFAULT 0,
            new              INTEGER DEFAULT 0,
            updated          INTEGER DEFAULT 0,
            skipped          INTEGER DEFAULT 0,
            failed           INTEGER DEFAULT 0,
            stale_flagged    INTEGER DEFAULT 0,
            errors           VARCHAR[]
        )
    """)

    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_documents_bucket
        ON documents (kb_bucket)
    """)

    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_documents_arxiv
        ON documents (arxiv_id)
    """)

    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_documents_doi
        ON documents (doi)
    """)


def upsert_document(conn: duckdb.DuckDBPyConnection, doc: Document) -> str:
    existing = conn.execute(
        "SELECT content_hash FROM documents WHERE document_id = ?",
        [doc.document_id],
    ).fetchone()

    if existing:
        if existing[0] == doc.content_hash:
            return "skipped"
        conn.execute(
            """
            UPDATE documents SET
                last_checked_date = ?,
                content_hash = ?,
                full_text = ?,
                abstract = ?,
                is_stale = ?,
                stale_reason = ?,
                superseded_by = ?
            WHERE document_id = ?
            """,
            [
                doc.last_checked_date,
                doc.content_hash,
                doc.full_text,
                doc.abstract,
                doc.is_stale,
                doc.stale_reason,
                doc.superseded_by,
                doc.document_id,
            ],
        )
        return "updated"

    conn.execute(
        """
        INSERT INTO documents VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
        """,
        [
            doc.document_id,
            doc.canonical_url,
            doc.source,
            doc.doc_type.value,
            doc.kb_bucket.value,
            doc.pub_date,
            doc.fetch_date,
            doc.last_checked_date,
            doc.title,
            doc.abstract,
            doc.full_text,
            doc.domain_tags,
            doc.arxiv_id,
            doc.doi,
            doc.osti_id,
            doc.docket_number,
            doc.version,
            doc.superseded_by,
            doc.storage_mode.value,
            doc.content_hash,
            doc.is_stale,
            doc.stale_reason,
        ],
    )
    return "new"


def iter_all_documents(conn: duckdb.DuckDBPyConnection, batch_size: int = 100):
    columns = [
        "document_id", "canonical_url", "source", "doc_type", "kb_bucket",
        "pub_date", "fetch_date", "last_checked_date", "title", "abstract",
        "full_text", "domain_tags", "arxiv_id", "doi", "osti_id", "docket_number",
        "version", "superseded_by", "storage_mode", "content_hash", "is_stale", "stale_reason",
    ]
    offset = 0
    while True:
        rows = conn.execute(
            "SELECT * FROM documents WHERE is_stale = false ORDER BY document_id LIMIT ? OFFSET ?",
            [batch_size, offset],
        ).fetchall()
        if not rows:
            break
        yield [dict(zip(columns, row)) for row in rows]
        offset += len(rows)


def get_document(conn: duckdb.DuckDBPyConnection, document_id: str) -> Optional[dict]:
    row = conn.execute(
        "SELECT * FROM documents WHERE document_id = ?", [document_id]
    ).fetchdf()
    if row.empty:
        return None
    return row.iloc[0].to_dict()


def find_by_arxiv_id(conn: duckdb.DuckDBPyConnection, arxiv_id: str) -> Optional[str]:
    row = conn.execute(
        "SELECT document_id FROM documents WHERE arxiv_id = ?", [arxiv_id]
    ).fetchone()
    return row[0] if row else None


def find_by_doi(conn: duckdb.DuckDBPyConnection, doi: str) -> Optional[str]:
    row = conn.execute(
        "SELECT document_id FROM documents WHERE doi = ?", [doi]
    ).fetchone()
    return row[0] if row else None


def mark_stale(
    conn: duckdb.DuckDBPyConnection,
    document_id: str,
    reason: str,
    superseded_by: Optional[str] = None,
) -> None:
    conn.execute(
        """
        UPDATE documents
        SET is_stale = true, stale_reason = ?, superseded_by = ?
        WHERE document_id = ?
        """,
        [reason, superseded_by, document_id],
    )


def corpus_stats(conn: duckdb.DuckDBPyConnection) -> dict:
    rows = conn.execute("""
        SELECT kb_bucket, COUNT(*) as count, MAX(fetch_date) as last_fetch
        FROM documents
        GROUP BY kb_bucket
    """).fetchdf()
    return rows.to_dict(orient="records")


def save_run_log(conn: duckdb.DuckDBPyConnection, log: RunLog) -> None:
    conn.execute(
        """
        INSERT INTO run_logs
            (source, started_at, finished_at, fetched, new, updated, skipped, failed, stale_flagged, errors)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            log.source,
            log.started_at,
            log.finished_at,
            log.fetched,
            log.new,
            log.updated,
            log.skipped,
            log.failed,
            log.stale_flagged,
            log.errors,
        ],
    )
