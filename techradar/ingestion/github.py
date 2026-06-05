from __future__ import annotations

import time
from datetime import date, datetime, timezone
from typing import Iterator, Optional

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from techradar.ingestion.base import BaseFetcher
from techradar.schema.document import DocType, Document, KBBucket, StorageMode


GITHUB_API = "https://api.github.com/search/repositories"


class GitHubFetcher(BaseFetcher):
    source_name = "github"

    def fetch(
        self,
        since: Optional[date] = None,
        until: Optional[date] = None,
    ) -> Iterator[Document]:
        topics = self.config.get("topics", ["energy-systems"])
        max_results = self.config.get("max_results_per_run", 100)

        for topic in topics:
            query = f"topic:{topic}"
            if since:
                query += f" pushed:>={since.isoformat()}"

            fetched = 0
            page = 1

            while fetched < max_results:
                data = self._search(query, page)
                if not data or not data.get("items"):
                    break

                for repo in data["items"]:
                    doc = self._to_document(repo)
                    if doc:
                        yield doc

                fetched += len(data["items"])
                page += 1

                if len(data["items"]) < 30:
                    break

                time.sleep(2)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
    def _search(self, query: str, page: int) -> Optional[dict]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        with httpx.Client(timeout=30) as c:
            r = c.get(
                GITHUB_API,
                params={"q": query, "sort": "updated", "per_page": 30, "page": page},
                headers=headers,
            )
            if r.status_code == 403:
                time.sleep(60)
                return None
            r.raise_for_status()
            return r.json()

    def _to_document(self, repo: dict) -> Optional[Document]:
        url = repo.get("html_url", "").strip()
        name = repo.get("full_name", "").strip()
        description = (repo.get("description") or "").strip()

        if not url or not name:
            return None

        pushed_at = repo.get("pushed_at")
        pub_date = None
        if pushed_at:
            try:
                pub_date = datetime.fromisoformat(pushed_at.replace("Z", "+00:00")).date()
            except ValueError:
                pass

        topics = repo.get("topics", [])
        content = f"{name}\n\n{description}"
        content_hash = Document.hash_content(content)
        document_id = Document.make_id(url)
        now = datetime.now(timezone.utc)

        return Document(
            document_id=document_id,
            canonical_url=url,
            source=self.source_name,
            doc_type=DocType.github_repo,
            kb_bucket=KBBucket.practitioner,
            pub_date=pub_date,
            fetch_date=now,
            last_checked_date=now,
            title=name,
            abstract=description or None,
            domain_tags=topics,
            storage_mode=StorageMode.hyperlink_only,
            content_hash=content_hash,
        )
