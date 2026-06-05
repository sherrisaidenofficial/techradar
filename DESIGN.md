# Design Notes

**Why DuckDB + Qdrant as two stores?**
DuckDB handles metadata, deduplication, and run logs as plain SQL. Qdrant handles vector search with bucket filtering. Combining them into one store would mean either losing SQL or losing native ANN — neither option was worth it at this scale.

**Why local KB instead of live web search?**
At query time you want deterministic retrieval, not rate limits or network failures. The tradeoff is freshness — the KB is only as current as the last ingest run. The brief's `identified_gaps` field is the mitigation: it tells you where the KB is thin rather than pretending it isn't.

**Why abstract-only storage?**
Fetching full PDFs would take hours and gigabytes. Abstracts are enough for most questions. For deep regulatory questions they're not, and the model will correctly surface that as a gap.

**What is fragile?**
The agent depends on mistral:7b emitting valid JSON at three points (decompose, assess gaps, synthesize). The fallbacks are coarse. The Qdrant client and server version must be kept in sync manually — already caused two breakages. BM25 rerank weights (0.6/0.4) are untested guesses.

**What would change with more time?**
Build a small gold eval set and tune retrieval weights against it. Add constrained JSON decoding so the LLM can't break the parser. Fetch full text for FERC orders and NERC standards specifically — those are the documents where depth actually matters.
