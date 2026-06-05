from __future__ import annotations

import argparse
import logging
import os
from datetime import date, datetime, timezone
from typing import Optional

import yaml
from rich.console import Console
from rich.table import Table

from techradar.ingestion.arxiv import ArxivFetcher
from techradar.ingestion.base import BaseFetcher
from techradar.ingestion.ferc import FERCFetcher
from techradar.ingestion.github import GitHubFetcher
from techradar.ingestion.osti import OSTIFetcher
from techradar.rag.chunker import chunk_document
from techradar.rag.embedder import embed_texts
from techradar.schema.document import RunLog
from techradar.storage import db, vector


log = logging.getLogger(__name__)
console = Console()

FETCHER_REGISTRY: dict[str, type[BaseFetcher]] = {
    "arxiv": ArxivFetcher,
    "osti": OSTIFetcher,
    "ferc": FERCFetcher,
    "github": GitHubFetcher,
}


def load_sources(config_path: str = "config/sources.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)["sources"]


def run_source(
    source_name: str,
    source_config: dict,
    conn,
    since: Optional[date] = None,
    until: Optional[date] = None,
) -> RunLog:
    fetcher_type = source_config.get("type")
    fetcher_cls = FETCHER_REGISTRY.get(fetcher_type)

    if not fetcher_cls:
        raise ValueError(f"Unknown fetcher type: {fetcher_type}")

    fetcher = fetcher_cls(source_config)
    run_log = RunLog(source=source_name, started_at=datetime.now(timezone.utc))

    for doc in fetcher.fetch(since=since, until=until):
        run_log.fetched += 1

        try:
            existing_id = None
            if doc.arxiv_id:
                existing_id = db.find_by_arxiv_id(conn, doc.arxiv_id)
            elif doc.doi:
                existing_id = db.find_by_doi(conn, doc.doi)

            if existing_id and existing_id != doc.document_id:
                run_log.skipped += 1
                continue

            result = db.upsert_document(conn, doc)

            if result == "skipped":
                run_log.skipped += 1
                continue
            elif result == "updated":
                run_log.updated += 1
                vector.delete_by_document(doc.document_id)
            else:
                run_log.new += 1

            text = doc.abstract or doc.title
            if not text:
                continue

            chunks = chunk_document(doc)
            if not chunks:
                continue

            texts = [c.chunk_text for c in chunks]
            embeddings = embed_texts(texts)

            vector.upsert_chunks_batch(list(zip(chunks, embeddings)))

        except Exception as e:
            run_log.failed += 1
            run_log.errors.append(str(e))
            log.error("Failed processing document %s: %s", doc.canonical_url, e)

    run_log.finished_at = datetime.now(timezone.utc)
    db.save_run_log(conn, run_log)
    return run_log


def run_pipeline(
    sources: Optional[list[str]] = None,
    since: Optional[date] = None,
    until: Optional[date] = None,
    config_path: str = "config/sources.yaml",
) -> dict[str, RunLog]:
    source_configs = load_sources(config_path)
    vector.ensure_collection()

    results: dict[str, RunLog] = {}

    with db.connection() as conn:
        db.migrate(conn)

        targets = sources or list(source_configs.keys())

        for name in targets:
            if name not in source_configs:
                log.warning("Source %s not found in config, skipping", name)
                continue

            log.info("Running source: %s", name)
            try:
                run_log = run_source(name, source_configs[name], conn, since=since, until=until)
            except Exception as e:
                log.error("Source %s failed: %s", name, e)
                continue
            results[name] = run_log

            console.print(
                f"[green]{name}[/green] — "
                f"fetched={run_log.fetched} "
                f"new={run_log.new} "
                f"updated={run_log.updated} "
                f"skipped={run_log.skipped} "
                f"failed={run_log.failed}"
            )

            if run_log.errors:
                for err in run_log.errors[:5]:
                    log.warning("  error: %s", err)

    _print_staleness_report(results)
    return results


def _print_staleness_report(results: dict[str, RunLog]) -> None:
    total_stale = sum(r.stale_flagged for r in results.values())
    if total_stale == 0:
        return

    table = Table(title="Staleness Report")
    table.add_column("Source")
    table.add_column("Stale Flagged")

    for name, r in results.items():
        if r.stale_flagged > 0:
            table.add_row(name, str(r.stale_flagged))

    console.print(table)


def reindex_vectors() -> None:
    vector.ensure_collection()
    indexed = 0
    failed = 0

    with db.connection() as conn:
        for batch in db.iter_all_documents(conn):
            for row in batch:
                try:
                    from techradar.schema.document import Document, DocType, KBBucket, StorageMode

                    pub_date = row["pub_date"]
                    if hasattr(pub_date, "date"):
                        pub_date = pub_date.date()
                    elif pub_date is None:
                        pub_date = None

                    doc = Document(
                        document_id=row["document_id"],
                        canonical_url=row["canonical_url"],
                        source=row["source"],
                        doc_type=DocType(row["doc_type"]),
                        kb_bucket=KBBucket(row["kb_bucket"]),
                        pub_date=pub_date,
                        fetch_date=row["fetch_date"],
                        last_checked_date=row["last_checked_date"],
                        title=row["title"],
                        abstract=row["abstract"] or None,
                        full_text=row["full_text"] or None,
                        domain_tags=row["domain_tags"] or [],
                        arxiv_id=row.get("arxiv_id"),
                        doi=row.get("doi"),
                        osti_id=row.get("osti_id"),
                        docket_number=row.get("docket_number"),
                        version=row.get("version") or "1",
                        storage_mode=StorageMode(row["storage_mode"]),
                        content_hash=row["content_hash"],
                        is_stale=bool(row["is_stale"]),
                    )

                    text = doc.abstract or doc.title
                    if not text:
                        continue

                    chunks = chunk_document(doc)
                    if not chunks:
                        continue

                    texts = [c.chunk_text for c in chunks]
                    embeddings = embed_texts(texts)
                    vector.upsert_chunks_batch(list(zip(chunks, embeddings)))
                    indexed += 1

                except Exception as e:
                    failed += 1
                    log.error("Failed to reindex %s: %s", row.get("document_id"), e)

            console.print(f"  indexed={indexed} failed={failed}", end="\r")

    console.print(f"\nReindex complete: indexed={indexed} failed={failed}")


def main() -> None:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

    parser = argparse.ArgumentParser(description="TechRadar ingestion pipeline")
    parser.add_argument("--sources", nargs="+", help="Source names to run (default: all)")
    parser.add_argument("--since", type=date.fromisoformat, help="Backfill from date (YYYY-MM-DD)")
    parser.add_argument("--until", type=date.fromisoformat, help="Backfill until date (YYYY-MM-DD)")
    parser.add_argument("--config", default="config/sources.yaml", help="Path to sources config")
    parser.add_argument("--reindex", action="store_true", help="Re-embed all documents into Qdrant")

    args = parser.parse_args()

    if args.reindex:
        reindex_vectors()
        return

    run_pipeline(
        sources=args.sources,
        since=args.since,
        until=args.until,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
