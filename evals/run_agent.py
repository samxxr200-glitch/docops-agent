"""Evaluate the tool-using agent on evals/agent_cases.jsonl.

Metrics:
  grounded_rate         — fraction of answers that searched the docs (guardrail check)
  github_used           — of cases that should consult issues, how often it did
  escalation_recall     — of out-of-scope cases, how often it escalated
  false_escalation_rate — of answerable cases, how often it escalated by mistake
  avg_steps, p50 latency

Runs on the local Ollama backend (free). Checkpoints to results/agent-checkpoint.jsonl.

Usage: uv run python evals/run_agent.py [--resume] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

from docops.agent import Agent
from docops.retrieval import Retriever

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"
CHECKPOINT = RESULTS_DIR / "agent-checkpoint.jsonl"


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_done() -> dict[str, dict]:
    if not CHECKPOINT.exists():
        return {}
    with CHECKPOINT.open(encoding="utf-8") as f:
        return {r["id"]: r for r in (json.loads(x) for x in f if x.strip())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    cases = load(EVAL_DIR / "agent_cases.jsonl")
    if args.limit:
        cases = cases[: args.limit]

    RESULTS_DIR.mkdir(exist_ok=True)
    done = load_done() if args.resume else {}
    if not args.resume:
        CHECKPOINT.unlink(missing_ok=True)

    retriever = Retriever()
    agent = Agent(retriever)
    rows: list[dict] = []
    t0 = time.perf_counter()
    try:
        with CHECKPOINT.open("a", encoding="utf-8") as ckpt:
            for i, c in enumerate(cases, start=1):
                if c["id"] in done:
                    rows.append(done[c["id"]])
                    continue
                try:
                    a = agent.run(c["question"])
                    tools_used = [s.tool for s in a.trace]
                    row = {
                        "id": c["id"],
                        "expect": c["expect"],
                        "grounded": a.searched_docs,
                        "escalated": a.escalated,
                        "tools": tools_used,
                        "steps": a.steps,
                        "n_citations": len(a.citations),
                        "latency_s": a.latency_s,
                    }
                    print(
                        f"  [{i}/{len(cases)}] {c['id']}: {tools_used} "
                        f"grounded={a.searched_docs} escalated={a.escalated} ({a.latency_s:.0f}s)",
                        flush=True,
                    )
                except Exception as e:  # one slow/failed question must not sink the run
                    row = {
                        "id": c["id"],
                        "expect": c["expect"],
                        "grounded": False,
                        "escalated": False,
                        "tools": [],
                        "steps": 0,
                        "n_citations": 0,
                        "latency_s": None,
                        "error": f"{type(e).__name__}: {e}",
                    }
                    print(f"  [{i}/{len(cases)}] {c['id']}: ERROR {row['error']}", flush=True)
                rows.append(row)
                ckpt.write(json.dumps(row) + "\n")
                ckpt.flush()
    finally:
        retriever.close()

    def rate(items, pred):
        return round(sum(1 for r in items if pred(r)) / len(items), 3) if items else None

    ok = [r for r in rows if "error" not in r]
    gh_cases = [r for r in ok if r["expect"].get("tool") == "search_github_issues"]
    esc_cases = [r for r in ok if r["expect"].get("escalate")]
    keep_cases = [r for r in ok if not r["expect"].get("escalate")]  # should NOT escalate
    metrics = {
        "n": len(rows),
        "errors": len(rows) - len(ok),
        "grounded_rate": rate(ok, lambda r: r["grounded"]),
        "github_used_when_expected": rate(gh_cases, lambda r: "search_github_issues" in r["tools"]),
        "escalation_recall": rate(esc_cases, lambda r: r["escalated"]),
        "false_escalation_rate": rate(keep_cases, lambda r: r["escalated"]),
        "avg_steps": round(statistics.mean(r["steps"] for r in ok), 2) if ok else None,
        "latency_p50_s": round(statistics.median(r["latency_s"] for r in ok), 1) if ok else None,
        "seconds": round(time.perf_counter() - t0, 1),
    }

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"agent-{stamp}.json"
    out.write_text(json.dumps({"metrics": metrics, "rows": rows}, indent=2), encoding="utf-8")
    CHECKPOINT.unlink(missing_ok=True)
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved {out.relative_to(EVAL_DIR.parent)}")


if __name__ == "__main__":
    main()
