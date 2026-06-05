from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date
from typing import Iterator, Optional

from techradar.schema.document import Document, RunLog


class BaseFetcher(ABC):
    source_name: str

    def __init__(self, config: dict):
        self.config = config

    @abstractmethod
    def fetch(
        self,
        since: Optional[date] = None,
        until: Optional[date] = None,
    ) -> Iterator[Document]:
        ...

    def backfill(self, from_date: date, until: Optional[date] = None) -> Iterator[Document]:
        return self.fetch(since=from_date, until=until)
