from __future__ import annotations

from typing import Annotated, Optional
from typing_extensions import TypedDict

from langgraph.graph.message import add_messages


class SubQuestion(TypedDict):
    question: str
    bucket: str


class RetrievedChunk(TypedDict):
    chunk_id: str
    document_id: str
    chunk_text: str
    source: str
    doc_type: str
    kb_bucket: str
    pub_date: Optional[str]
    is_stale: bool
    score: float


class AgentState(TypedDict):
    query: str
    subquestions: list[SubQuestion]
    active_buckets: list[str]
    retrieved_chunks: list[RetrievedChunk]
    intermediate_findings: list[str]
    gaps: list[str]
    iteration: int
    brief: Optional[dict]
    messages: Annotated[list, add_messages]
