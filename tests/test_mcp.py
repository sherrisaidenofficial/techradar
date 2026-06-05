from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.mark.asyncio
async def test_kb_status_returns_freshness_timestamp():
    with (
        patch("techradar.mcp_server.server.db.connection") as mock_conn,
        patch("techradar.mcp_server.server.db.corpus_stats", return_value=[]),
        patch("techradar.mcp_server.server.vector.collection_stats", return_value={"total_chunks": 0}),
    ):
        mock_conn.return_value.__enter__ = MagicMock(return_value=MagicMock())
        mock_conn.return_value.__exit__ = MagicMock(return_value=False)

        from techradar.mcp_server.server import call_tool

        results = await call_tool("kb_status", {})
        assert len(results) == 1

        data = json.loads(results[0].text)
        assert "data_freshness_timestamp" in data
        assert "buckets" in data


@pytest.mark.asyncio
async def test_kb_search_invalid_bucket():
    from techradar.mcp_server.server import call_tool

    results = await call_tool("kb_search", {"query": "test", "buckets": ["invalid_bucket"]})
    assert "Invalid bucket" in results[0].text


@pytest.mark.asyncio
async def test_unknown_tool():
    from techradar.mcp_server.server import call_tool

    results = await call_tool("nonexistent_tool", {})
    assert "Unknown tool" in results[0].text
