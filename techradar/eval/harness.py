from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import yaml
from rich.console import Console
from rich.table import Table

from techradar.eval.metrics import bucket_coverage, retrieval_precision_at_k, stale_citation_rate
from techradar.rag.retriever import retrieve
from techradar.schema.document import KBBucket


log = logging.getLogger(__name__)
console = Console()

RESULTS_DIR = Path("eval/results")
QUERIES_PATH = Path("techradar/eval/queries.yaml")


def load_queries() -> list[dict]:
    with open(QUERIES_PATH) as f:
        return yaml.safe_load(f)["queries"]


def run_retrieval_eval(queries: list[dict]) -> dict:
    results = []

    for q in queries:
        bucket_str = q.get("bucket")
        buckets = None
        if bucket_str:
            try:
                buckets = [KBBucket(bucket_str)]
            except ValueError:
                pass

        retrieved = retrieve(
            query=q["query"],
            buckets=buckets,
            exclude_stale=True,
            top_k=5,
        )

        precision = retrieval_precision_at_k(
            retrieved=retrieved,
            relevant_keywords=q.get("relevant_keywords", []),
            k=5,
        )

        results.append({
            "query_id": q["id"],
            "query": q["query"],
            "bucket": bucket_str,
            "precision_at_5": precision,
            "retrieved_count": len(retrieved),
            "top_sources": [c.get("source") for c in retrieved[:3]],
        })

    avg_precision = sum(r["precision_at_5"] for r in results) / len(results) if results else 0.0

    return {
        "metric": "retrieval_precision_at_5",
        "average": round(avg_precision, 4),
        "per_query": results,
    }


def run_stale_eval(briefs: list[dict]) -> dict:
    rate = stale_citation_rate(briefs)
    return {
        "metric": "stale_citation_rate",
        "rate": round(rate, 4),
        "interpretation": (
            "Fraction of stale evidence items that were not explicitly flagged as stale. "
            f"{'Acceptable' if rate < 0.05 else 'Needs attention'} ({rate:.1%})."
        ),
    }


def write_results(results: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    path = RESULTS_DIR / f"eval_{ts}.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    return path


def print_summary(retrieval_result: dict, stale_result: dict) -> None:
    table = Table(title="Evaluation Results")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_column("Interpretation")

    avg = retrieval_result["average"]
    table.add_row(
        "Retrieval Precision@5",
        f"{avg:.2%}",
        "Fraction of top-5 results containing a relevant keyword. "
        f"{'Good' if avg >= 0.6 else 'Needs improvement'}.",
    )

    rate = stale_result["rate"]
    table.add_row(
        "Stale Citation Rate",
        f"{rate:.2%}",
        stale_result["interpretation"],
    )

    console.print(table)

    console.print("\n[bold]Per-query breakdown:[/bold]")
    for r in retrieval_result["per_query"]:
        color = "green" if r["precision_at_5"] >= 0.6 else "yellow" if r["precision_at_5"] >= 0.4 else "red"
        console.print(
            f"  [{color}]{r['query_id']}[/{color}] {r['query'][:60]} — "
            f"precision={r['precision_at_5']:.2f} retrieved={r['retrieved_count']}"
        )


def run_agent_eval(queries: list[dict]) -> list[dict]:
    from techradar.agent.graph import run as agent_run

    briefs = []
    for q in queries:
        try:
            brief = agent_run(q["query"])
            if brief:
                briefs.append(brief)
        except Exception as e:
            log.warning("Agent failed on query %s: %s", q["id"], e)
    return briefs


def main() -> None:
    import argparse
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-agent", action="store_true", help="Skip agent eval (faster, retrieval only)")
    args = parser.parse_args()

    queries = load_queries()
    console.print(f"Running retrieval eval on {len(queries)} queries...")
    retrieval_result = run_retrieval_eval(queries)

    briefs = []
    if not args.skip_agent:
        console.print("Running agent eval for stale citation check (slow — use --skip-agent to skip)...")
        briefs = run_agent_eval(queries)

    stale_result = run_stale_eval(briefs)

    results = {
        "ran_at": datetime.now(timezone.utc).isoformat(),
        "retrieval_eval": retrieval_result,
        "stale_eval": stale_result,
        "agent_briefs_evaluated": len(briefs),
    }

    out_path = write_results(results)
    print_summary(retrieval_result, stale_result)
    console.print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
