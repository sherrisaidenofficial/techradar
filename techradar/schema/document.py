from __future__ import annotations

import hashlib
from datetime import date, datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, computed_field


class KBBucket(str, Enum):
    research = "research"
    regulatory = "regulatory"
    practitioner = "practitioner"


class DocType(str, Enum):
    arxiv_paper = "arxiv_paper"
    technical_report = "technical_report"
    regulatory_order = "regulatory_order"
    reliability_standard = "reliability_standard"
    github_repo = "github_repo"
    whitepaper = "whitepaper"


class StorageMode(str, Enum):
    full_text = "full_text"
    abstract_only = "abstract_only"
    hyperlink_only = "hyperlink_only"


class Document(BaseModel):
    document_id: str
    canonical_url: str
    source: str
    doc_type: DocType
    kb_bucket: KBBucket

    pub_date: Optional[date] = None
    fetch_date: datetime
    last_checked_date: datetime

    title: str
    abstract: Optional[str] = None
    full_text: Optional[str] = None

    domain_tags: list[str] = Field(default_factory=list)
    arxiv_id: Optional[str] = None
    doi: Optional[str] = None
    osti_id: Optional[str] = None
    docket_number: Optional[str] = None

    version: str = "1"
    superseded_by: Optional[str] = None

    storage_mode: StorageMode
    content_hash: str

    is_stale: bool = False
    stale_reason: Optional[str] = None

    @computed_field
    @property
    def natural_key(self) -> str:
        return f"{self.canonical_url}::{self.version}"

    @staticmethod
    def make_id(canonical_url: str, version: str = "1") -> str:
        return hashlib.sha256(f"{canonical_url}::{version}".encode()).hexdigest()[:16]

    @staticmethod
    def hash_content(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()


class Chunk(BaseModel):
    chunk_id: str
    document_id: str
    kb_bucket: KBBucket
    source: str
    doc_type: DocType

    chunk_index: int
    chunk_text: str

    pub_date: Optional[date] = None
    is_stale: bool = False

    @staticmethod
    def make_id(document_id: str, chunk_index: int) -> str:
        return hashlib.sha256(f"{document_id}::{chunk_index}".encode()).hexdigest()[:16]


class RunLog(BaseModel):
    source: str
    started_at: datetime
    finished_at: Optional[datetime] = None
    fetched: int = 0
    new: int = 0
    updated: int = 0
    skipped: int = 0
    failed: int = 0
    stale_flagged: int = 0
    errors: list[str] = Field(default_factory=list)
