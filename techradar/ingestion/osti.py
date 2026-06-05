from __future__ import annotations

import time
from datetime import date, datetime, timezone
from typing import Iterator, Optional
from urllib.parse import urlencode

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from techradar.ingestion.base import BaseFetcher
from techradar.schema.document import DocType, Document, KBBucket, StorageMode


OSTI_API = "https://www.osti.gov/api/v1/records"


class OSTIFetcher(BaseFetcher):
    source_name = "osti"

    def fetch(
        self,
        since: Optional[date] = None,
        until: Optional[date] = None,
    ) -> Iterator[Document]:
        query = self.config.get("query", "energy systems")
        max_results = self.config.get("max_results_per_run", 200)
        page_size = 25

        params: dict = {
            "q": query,
            "rows": page_size,
            "start": 0,
            "sort": "publication_date desc",
        }

        if since:
            params["publication_date_start"] = since.strftime("%m/%d/%Y")
        if until:
            params["publication_date_end"] = until.strftime("%m/%d/%Y")

        fetched = 0

        while fetched < max_results:
            params["start"] = fetched
            data = self._get(params)
            if not data:
                break

            records = data if isinstance(data, list) else data.get("records", [])
            if not records:
                break

            for record in records:
                doc = self._to_document(record)
                if doc:
                    yield doc

            fetched += len(records)

            if len(records) < page_size:
                break

            time.sleep(1)

    @retry(
        retry=retry_if_exception_type((httpx.ConnectTimeout, httpx.ReadTimeout, httpx.HTTPStatusError)),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=10, max=120),
        reraise=True,
    )
    def _get(self, params: dict) -> Optional[dict]:
        with httpx.Client(timeout=60) as c:
            r = c.get(OSTI_API, params=params, headers={"Accept": "application/json"})
            if r.status_code == 429:
                retry_after = int(r.headers.get("Retry-After", 60))
                time.sleep(retry_after)
                raise httpx.HTTPStatusError("429 Too Many Requests", request=r.request, response=r)
            r.raise_for_status()
            return r.json()

    def _to_document(self, record: dict) -> Optional[Document]:
        osti_id = str(record.get("osti_id", "")).strip()
        title = (record.get("title") or "").strip()

        if not osti_id or not title:
            return None

        url = record.get("doi_url") or f"https://www.osti.gov/biblio/{osti_id}"
        doi = record.get("doi")

        abstract = (record.get("description") or "").strip()
        content = f"{title}\n\n{abstract}"
        content_hash = Document.hash_content(content)
        document_id = Document.make_id(url)
        now = datetime.now(timezone.utc)

        pub_date = None
        raw_date = record.get("publication_date")
        if raw_date:
            try:
                pub_date = datetime.strptime(raw_date, "%m/%d/%Y").date()
            except ValueError:
                pass

        return Document(
            document_id=document_id,
            canonical_url=url,
            source=self.source_name,
            doc_type=DocType.technical_report,
            kb_bucket=KBBucket.research,
            pub_date=pub_date,
            fetch_date=now,
            last_checked_date=now,
            title=title,
            abstract=abstract or None,
            domain_tags=record.get("subject_categories", []),
            osti_id=osti_id,
            doi=doi,
            storage_mode=StorageMode.abstract_only,
            content_hash=content_hash,
        )
