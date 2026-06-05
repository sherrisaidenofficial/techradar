from __future__ import annotations

import re
from datetime import date, datetime, timezone
from typing import Iterator, Optional

import httpx
import feedparser
from tenacity import retry, stop_after_attempt, wait_exponential

from techradar.ingestion.base import BaseFetcher
from techradar.schema.document import DocType, Document, KBBucket, StorageMode


FERC_RSS = "https://www.ferc.gov/news-releases/rss.xml"
FERC_ORDERS_BASE = "https://www.ferc.gov/media/orders"


class FERCFetcher(BaseFetcher):
    source_name = "ferc"

    def fetch(
        self,
        since: Optional[date] = None,
        until: Optional[date] = None,
    ) -> Iterator[Document]:
        feed = feedparser.parse(FERC_RSS)

        for entry in feed.entries:
            pub_date = None
            if hasattr(entry, "published_parsed") and entry.published_parsed:
                pub_date = date(*entry.published_parsed[:3])

            if since and pub_date and pub_date < since:
                continue
            if until and pub_date and pub_date > until:
                continue

            doc = self._to_document(entry, pub_date)
            if doc:
                yield doc

    def _to_document(self, entry: dict, pub_date: Optional[date]) -> Optional[Document]:
        url = entry.get("link", "").strip()
        title = entry.get("title", "").strip()

        if not url or not title:
            return None

        abstract = entry.get("summary", "").strip()
        docket = self._extract_docket(title + " " + abstract)
        content_hash = Document.hash_content(f"{title}\n\n{abstract}")
        document_id = Document.make_id(url)
        now = datetime.now(timezone.utc)

        return Document(
            document_id=document_id,
            canonical_url=url,
            source=self.source_name,
            doc_type=DocType.regulatory_order,
            kb_bucket=KBBucket.regulatory,
            pub_date=pub_date,
            fetch_date=now,
            last_checked_date=now,
            title=title,
            abstract=abstract or None,
            docket_number=docket,
            storage_mode=StorageMode.abstract_only,
            content_hash=content_hash,
        )

    @staticmethod
    def _extract_docket(text: str) -> Optional[str]:
        match = re.search(r"\b([A-Z]{2,4}-\d{2,3}-\d{3,4})\b", text)
        return match.group(1) if match else None
