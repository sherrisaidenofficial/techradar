from __future__ import annotations

import time
from datetime import date, datetime, timezone
from typing import Iterator, Optional
from urllib.parse import urlencode

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from techradar.ingestion.base import BaseFetcher
from techradar.schema.document import DocType, Document, KBBucket, StorageMode


ARXIV_API = "https://export.arxiv.org/api/query"


class ArxivFetcher(BaseFetcher):
    source_name = "arxiv"

    def fetch(
        self,
        since: Optional[date] = None,
        until: Optional[date] = None,
    ) -> Iterator[Document]:
        categories = self.config.get("categories", ["eess.SY"])
        max_results = self.config.get("max_results_per_run", 100)
        batch_size = 100

        category_query = " OR ".join(f"cat:{c}" for c in categories)

        date_filter = ""
        if since:
            start = since.strftime("%Y%m%d")
            end = (until or date.today()).strftime("%Y%m%d")
            date_filter = f" AND submittedDate:[{start}0000 TO {end}2359]"

        query = f"({category_query}){date_filter}"

        fetched = 0
        start = 0

        while fetched < max_results:
            batch = min(batch_size, max_results - fetched)
            params = {
                "search_query": query,
                "start": start,
                "max_results": batch,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }

            raw = self._get(f"{ARXIV_API}?{urlencode(params)}")
            if not raw:
                break

            entries = self._parse_atom(raw)
            if not entries:
                break

            for entry in entries:
                doc = self._to_document(entry)
                if doc:
                    yield doc

            fetched += len(entries)
            start += len(entries)

            if len(entries) < batch:
                break

            time.sleep(3)

    @retry(
        retry=retry_if_exception_type((httpx.ReadTimeout, httpx.HTTPStatusError)),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=10, max=120),
        reraise=True,
    )
    def _get(self, url: str) -> Optional[str]:
        with httpx.Client(timeout=60) as c:
            r = c.get(url)
            if r.status_code == 429:
                retry_after = int(r.headers.get("Retry-After", 60))
                time.sleep(retry_after)
                raise httpx.HTTPStatusError("429 Too Many Requests", request=r.request, response=r)
            r.raise_for_status()
            return r.text

    def _parse_atom(self, xml: str) -> list[dict]:
        import xml.etree.ElementTree as ET

        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "arxiv": "http://arxiv.org/schemas/atom",
        }

        root = ET.fromstring(xml)
        entries = []

        for entry in root.findall("atom:entry", ns):
            arxiv_id_raw = entry.findtext("atom:id", default="", namespaces=ns)
            arxiv_id = arxiv_id_raw.split("/abs/")[-1].strip()

            published_str = entry.findtext("atom:published", default="", namespaces=ns)
            try:
                pub_date = datetime.fromisoformat(published_str.replace("Z", "+00:00")).date()
            except (ValueError, AttributeError):
                pub_date = None

            authors = [
                a.findtext("atom:name", default="", namespaces=ns)
                for a in entry.findall("atom:author", ns)
            ]

            categories = [
                t.get("term", "")
                for t in entry.findall("atom:category", ns)
            ]

            entries.append({
                "arxiv_id": arxiv_id,
                "title": (entry.findtext("atom:title", default="", namespaces=ns) or "").strip(),
                "abstract": (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip(),
                "pub_date": pub_date,
                "authors": authors,
                "categories": categories,
                "url": f"https://arxiv.org/abs/{arxiv_id}",
            })

        return entries

    def _to_document(self, entry: dict) -> Optional[Document]:
        if not entry.get("arxiv_id") or not entry.get("title"):
            return None

        content = f"{entry['title']}\n\n{entry.get('abstract', '')}"
        content_hash = Document.hash_content(content)
        document_id = Document.make_id(entry["url"])
        now = datetime.now(timezone.utc)

        return Document(
            document_id=document_id,
            canonical_url=entry["url"],
            source=self.source_name,
            doc_type=DocType.arxiv_paper,
            kb_bucket=KBBucket.research,
            pub_date=entry.get("pub_date"),
            fetch_date=now,
            last_checked_date=now,
            title=entry["title"],
            abstract=entry.get("abstract"),
            full_text=None,
            domain_tags=entry.get("categories", []),
            arxiv_id=entry["arxiv_id"],
            storage_mode=StorageMode.abstract_only,
            content_hash=content_hash,
        )
