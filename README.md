# TechRadar

Research agent for energy systems and AI infrastructure. Pulls papers from ArXiv, OSTI, FERC, and GitHub into a local knowledge base and answers questions with sourced briefs.

## Requirements

- Docker
- Python 3.10+

## Setup

```bash
# 1. Start Qdrant and Ollama
docker compose up -d

# 2. Pull the LLM (few minutes, ~4GB)
docker exec techradar-ollama-1 ollama pull mistral:7b

# 3. Install
pip install -e ".[dev]"
```

## Ingest data

```bash
# All sources
techradar-ingest

# One source with backfill
techradar-ingest --sources arxiv_power_systems --since 2024-01-01
```

Sources: `arxiv_power_systems`, `osti`, `ferc`, `github_energy` — configured in `config/sources.yaml`.

## Query

```bash
python -c "from techradar.agent.graph import run; print(run('What are recent advances in grid control?'))"
```

Output:
```json
{
  "key_findings": ["..."],
  "evidence": [{"title": "...", "source": "...", "pub_date": "..."}],
  "confidence_notes": "...",
  "identified_gaps": ["..."],
  "suggested_followups": ["..."]
}
```

## MCP server (Claude Code)

The KB is exposed as an MCP tool server. Claude Code picks it up via `.claude/mcp.json`.

```bash
techradar-mcp
```

Tools: `kb_search`, `kb_document`, `kb_status`.

## Eval

```bash
techradar-eval              # retrieval + agent stale-citation check
techradar-eval --skip-agent # retrieval only (faster)
```

**Baseline results (arxiv + github corpus, 1,246 docs):**

| Metric | Value |
|--------|-------|
| Retrieval Precision@5 | 50% overall / 74% over queries with corpus coverage |
| Stale Citation Rate | 0% (corpus is 2024–present, nothing stale yet) |

3 of 10 eval queries score 0 due to corpus gaps (no FERC/NERC/IEA data). Note: the OSTI API was unreachable on macOS during ingest (connection refused) — not a code issue. FERC RSS also returns an HTML page instead of a feed. Both sources can be retried on a different network.

Retrieval uses dense + BM25 hybrid. Weights tuned via `python -m techradar.eval.tune_weights`: best at dense=0.3 / BM25=0.7 — keyword matching dominates for domain-specific terminology.

## Tests

```bash
pytest tests/ -v
```
