from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Optional

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from techradar.rag.retriever import retrieve
from techradar.schema.document import KBBucket
from techradar.storage import db, vector


log = logging.getLogger(__name__)

server = Server("techradar-kb")


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="kb_search",
            description=(
                "Search the TechRadar knowledge base. Supports bucket scoping "
                "(research, regulatory, practitioner), date filtering, and stale-document exclusion."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "buckets": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["research", "regulatory", "practitioner"]},
                        "description": "Restrict search to these KB buckets",
                    },
                    "exclude_stale": {
                        "type": "boolean",
                        "default": True,
                        "description": "Exclude stale documents from results",
                    },
                    "top_k": {
                        "type": "integer",
                        "default": 5,
                        "description": "Number of results to return",
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="kb_document",
            description="Retrieve full metadata and content for a specific document by ID.",
            inputSchema={
                "type": "object",
                "properties": {
                    "document_id": {"type": "string", "description": "Document ID"},
                },
                "required": ["document_id"],
            },
        ),
        Tool(
            name="kb_status",
            description="Corpus health statistics — document counts by bucket, last fetch timestamps, index freshness.",
            inputSchema={
                "type": "object",
                "properties": {},
                "required": [],
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    freshness_ts = datetime.now(timezone.utc).isoformat()

    if name == "kb_search":
        query = arguments["query"]
        bucket_strs = arguments.get("buckets", [])
        exclude_stale = arguments.get("exclude_stale", True)
        top_k = arguments.get("top_k", 5)

        buckets = None
        if bucket_strs:
            try:
                buckets = [KBBucket(b) for b in bucket_strs]
            except ValueError as e:
                return [TextContent(type="text", text=f"Invalid bucket: {e}")]

        results = retrieve(
            query=query,
            buckets=buckets,
            exclude_stale=exclude_stale,
            top_k=top_k,
        )

        output = {
            "results": results,
            "count": len(results),
            "data_freshness_timestamp": freshness_ts,
        }
        return [TextContent(type="text", text=json.dumps(output, indent=2))]

    if name == "kb_document":
        document_id = arguments["document_id"]
        with db.connection() as conn:
            doc = db.get_document(conn, document_id)

        if not doc:
            return [TextContent(type="text", text=json.dumps({"error": "Document not found"}))]

        output = {
            "document": {k: str(v) if not isinstance(v, (str, int, float, bool, list, type(None))) else v for k, v in doc.items()},
            "data_freshness_timestamp": freshness_ts,
        }
        return [TextContent(type="text", text=json.dumps(output, indent=2))]

    if name == "kb_status":
        with db.connection() as conn:
            stats = db.corpus_stats(conn)

        vec_stats = vector.collection_stats()

        output = {
            "buckets": stats,
            "vector_index": vec_stats,
            "data_freshness_timestamp": freshness_ts,
        }
        return [TextContent(type="text", text=json.dumps(output, indent=2, default=str))]

    return [TextContent(type="text", text=f"Unknown tool: {name}")]


def main() -> None:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

    async def _run():
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    import asyncio
    asyncio.run(_run())


if __name__ == "__main__":
    main()
