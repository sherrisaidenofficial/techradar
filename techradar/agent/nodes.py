from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any

from langchain_ollama import ChatOllama

from techradar.agent.prompts import ASSESS_GAPS_PROMPT, DECOMPOSE_PROMPT, SYNTHESIZE_PROMPT
from techradar.agent.state import AgentState, RetrievedChunk, SubQuestion
from techradar.rag.retriever import retrieve
from techradar.schema.document import KBBucket


log = logging.getLogger(__name__)

MAX_ITERATIONS = 3


def _llm() -> ChatOllama:
    return ChatOllama(
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        model=os.getenv("OLLAMA_MODEL", "mistral:7b"),
        temperature=0,
    )


def _parse_json(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    return json.loads(text)


def decompose_query(state: AgentState) -> AgentState:
    prompt = DECOMPOSE_PROMPT.format(query=state["query"])
    response = _llm().invoke(prompt)

    try:
        subquestions: list[SubQuestion] = _parse_json(response.content)
    except (json.JSONDecodeError, AttributeError):
        log.warning("Failed to parse subquestions, using original query")
        subquestions = [{"question": state["query"], "bucket": "research"}]

    active_buckets = list({sq.get("bucket", "research") for sq in subquestions})
    return {**state, "subquestions": subquestions, "active_buckets": active_buckets}


def retrieve_for_subquestions(state: AgentState) -> AgentState:
    all_chunks: list[RetrievedChunk] = list(state.get("retrieved_chunks", []))
    seen_ids = {c["chunk_id"] for c in all_chunks}

    for sq in state.get("subquestions", []):
        bucket_str = sq.get("bucket", "research")
        try:
            bucket = KBBucket(bucket_str)
            buckets = [bucket]
        except ValueError:
            buckets = None

        chunks = retrieve(
            query=sq["question"],
            buckets=buckets,
            exclude_stale=True,
            top_k=5,
        )

        for chunk in chunks:
            if chunk["chunk_id"] not in seen_ids:
                all_chunks.append(chunk)
                seen_ids.add(chunk["chunk_id"])

    return {**state, "retrieved_chunks": all_chunks}


def assess_gaps(state: AgentState) -> AgentState:
    chunks = state.get("retrieved_chunks", [])

    findings_text = "\n\n".join(
        f"[{c['kb_bucket']} / {c['source']}] {c['chunk_text'][:300]}"
        for c in chunks[:15]
    )

    if not findings_text:
        findings_text = "No findings retrieved yet."

    prompt = ASSESS_GAPS_PROMPT.format(
        query=state["query"],
        findings=findings_text,
    )

    response = _llm().invoke(prompt)

    try:
        gaps: list[str] = _parse_json(response.content)
    except (json.JSONDecodeError, AttributeError):
        gaps = []

    return {
        **state,
        "gaps": gaps,
        "intermediate_findings": [findings_text],
    }


def retrieve_for_gaps(state: AgentState) -> AgentState:
    gaps = state.get("gaps", [])
    if not gaps:
        return state

    all_chunks: list[RetrievedChunk] = list(state.get("retrieved_chunks", []))
    seen_ids = {c["chunk_id"] for c in all_chunks}

    bucket_strs = state.get("active_buckets", [])
    buckets = None
    if bucket_strs:
        try:
            buckets = [KBBucket(b) for b in bucket_strs]
        except ValueError:
            buckets = None

    for gap in gaps[:3]:
        chunks = retrieve(query=gap, buckets=buckets, top_k=3)
        for chunk in chunks:
            if chunk["chunk_id"] not in seen_ids:
                all_chunks.append(chunk)
                seen_ids.add(chunk["chunk_id"])

    return {
        **state,
        "retrieved_chunks": all_chunks,
        "iteration": state.get("iteration", 0) + 1,
    }


def synthesize(state: AgentState) -> AgentState:
    chunks = state.get("retrieved_chunks", [])

    evidence_lines = []
    for c in chunks:
        stale_flag = " [STALE]" if c.get("is_stale") else ""
        line = (
            f"Source: {c['source']}{stale_flag} | Bucket: {c['kb_bucket']} "
            f"| Date: {c.get('pub_date', 'unknown')}\n"
            f"{c['chunk_text'][:500]}"
        )
        evidence_lines.append(line)

    evidence_text = "\n\n---\n\n".join(evidence_lines)

    prompt = SYNTHESIZE_PROMPT.format(
        query=state["query"],
        evidence=evidence_text or "No evidence retrieved.",
    )

    response = _llm().invoke(prompt)

    try:
        brief = _parse_json(response.content)
    except (json.JSONDecodeError, AttributeError):
        brief = {
            "key_findings": [],
            "evidence": [],
            "confidence_notes": "Failed to parse structured output from model.",
            "identified_gaps": [],
            "suggested_followups": [],
        }

    brief["data_freshness_timestamp"] = datetime.now(timezone.utc).isoformat()
    brief["query"] = state["query"]

    return {**state, "brief": brief}


def should_iterate(state: AgentState) -> str:
    iteration = state.get("iteration", 0)
    gaps = state.get("gaps", [])

    if gaps and iteration < MAX_ITERATIONS:
        return "iterate"
    return "synthesize"
