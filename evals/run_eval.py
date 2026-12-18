"""Evaluate DocOps against evals/questions.jsonl.

Modes:
  retrieval  (free, no API calls) - is the right doc page in the top-k results?
             Metrics: hit@1, hit@3, hit@k, MRR, over answerable questions.
  e2e        (calls Claude)       - full answers. Metrics:
             - answered-with-correct-citation: answerable question, not refused,
               and at least one citation points to an expected page
             - false refusal rate: answerable question refused
             - correct refusal rate: out-of-scope question refused
             - tokens, cost, latency

Usage:
  uv run python evals/run_eval.py --mode retrieval
  uv run python evals/run_eval.py --mode e2e --limit 10
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from docops.chunking import page_url
from docops.config import settings
from docops.retrieval import Retriever

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"

# USD per million tokens (input, output). Update if you change models.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def first_rank(retrieved: list[str], expected: set[str]) -> int | None:
    for i, doc in enumerate(retrieved, start=1):
        if doc in expected:
            return i
    return None


# The retrieval variants compared in one run: name -> search kwargs.
VARIANTS: dict[str, dict] = {
    "dense (week-1 baseline)": {"mode": "dense", "rerank": False, "dedup": False},
    "hybrid (BM25 + dense)": {"mode": "hybrid", "rerank": False, "dedup": False},
    "hybrid + dedup": {"mode": "hybrid", "rerank": False, "dedup": True},
    "hybrid + rerank + dedup": {"mode": "hybrid", "rerank": True, "dedup": True},
}


def _score_variant(retriever: Retriever, questions: list[dict], k: int, kwargs: dict) -> dict:
    rows = []
    for q in questions:
        if not q["expected_docs"]:
            continue
        hits = retriever.search(q["question"], k=k, **kwargs)
        docs = [h.doc_path for h in hits]
        rank = first_rank(docs, set(q["expected_docs"]))
        rows.append({"id": q["id"], "rank": rank, "retrieved": docs})
    n = len(rows)

    def hit_at(cut: int) -> float:
        return sum(1 for r in rows if r["rank"] and r["rank"] <= cut) / n

    return {
        "metrics": {
            "n": n,
            "k": k,
            "hit@1": round(hit_at(1), 3),
            "hit@3": round(hit_at(3), 3),
            f"hit@{k}": round(hit_at(k), 3),
            "mrr": round(sum(1 / r["rank"] for r in rows if r["rank"]) / n, 3),
        },
        "rows": rows,
    }


def run_retrieval(questions: list[dict], k: int, variant: str | None = None) -> dict:
    """Score one variant, or all of them for a before/after comparison."""
    retriever = Retriever()
    try:
        if variant:
            kwargs = VARIANTS.get(variant) or {"mode": variant}
            result = _score_variant(retriever, questions, k, kwargs)
            result["metrics"]["variant"] = variant
            return result

        variants = {name: _score_variant(retriever, questions, k, kw) for name, kw in VARIANTS.items()}
    finally:
        retriever.close()

    table = {name: r["metrics"] for name, r in variants.items()}
    print("\nRetrieval variants (higher is better):")
    print(f"  {'variant':<28} {'hit@1':>6} {'hit@3':>6} {f'hit@{k}':>6} {'mrr':>6}")
    for name, m in table.items():
        print(f"  {name:<28} {m['hit@1']:>6} {m['hit@3']:>6} {m[f'hit@{k}']:>6} {m['mrr']:>6}")

    best = max(VARIANTS, key=lambda nm: (table[nm]["hit@1"], table[nm]["mrr"]))
    return {"metrics": {"k": k, "best": best, "table": table}, "variants": variants}


CHECKPOINT = RESULTS_DIR / "e2e-checkpoint.jsonl"


def _load_checkpoint() -> dict[str, dict]:
    if not CHECKPOINT.exists():
        return {}
    done = {}
    with CHECKPOINT.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r
    return done


def run_e2e(questions: list[dict], k: int, resume: bool = False) -> dict:
    from docops.answer import build_answerer  # imported lazily: retrieval mode needs no backend

    RESULTS_DIR.mkdir(exist_ok=True)
    done = _load_checkpoint() if resume else {}
    if not resume:
        CHECKPOINT.unlink(missing_ok=True)
    if done:
        print(f"Resuming: {len(done)} question(s) already done, skipping them.", flush=True)

    retriever = Retriever()
    answerer = build_answerer()
    rows: list[dict] = []
    try:
        with CHECKPOINT.open("a", encoding="utf-8") as ckpt:
            for i, q in enumerate(questions, start=1):
                if q["id"] in done:
                    rows.append(done[q["id"]])
                    continue
                hits = retriever.search(q["question"], k=k)
                try:
                    a = answerer.answer(q["question"], hits)
                    expected_urls = {page_url(d) for d in q["expected_docs"]}
                    cited_pages = {c.url.split("#")[0] for c in a.citations}
                    row = {
                        "id": q["id"],
                        "category": q["category"],
                        "answerable": bool(q["expected_docs"]),
                        "refused": a.refused,
                        "n_citations": len(a.citations),
                        "cited_expected": bool(cited_pages & expected_urls),
                        "input_tokens": a.input_tokens,
                        "output_tokens": a.output_tokens,
                        "latency_s": a.latency_s,
                        "model": a.model,
                        "answer": a.text,
                    }
                    status = "REFUSED" if a.refused else f"{len(a.citations)} cites"
                    print(f"  [{i}/{len(questions)}] {q['id']}: {status} ({a.latency_s:.1f}s)", flush=True)
                except Exception as e:  # one bad call shouldn't waste the whole run
                    row = {"id": q["id"], "category": q["category"], "error": str(e)[:200]}
                    print(f"  [{i}/{len(questions)}] {q['id']}: ERROR {type(e).__name__}", flush=True)
                rows.append(row)
                ckpt.write(json.dumps(row) + "\n")  # persisted immediately, so a crash loses nothing
                ckpt.flush()
    finally:
        retriever.close()

    ok = [r for r in rows if "error" not in r]  # metrics ignore failed calls
    errors = len(rows) - len(ok)
    answerable = [r for r in ok if r["answerable"]]
    unanswerable = [r for r in ok if not r["answerable"]]
    model_used = ok[0]["model"] if ok else ""
    in_price, out_price = PRICES.get(model_used, (0.0, 0.0))  # 0 for local models
    cost = sum(r["input_tokens"] * in_price + r["output_tokens"] * out_price for r in ok) / 1e6

    def rate(items: list[dict], pred) -> float | None:
        return round(sum(1 for r in items if pred(r)) / len(items), 3) if items else None

    metrics = {
        "n": len(ok),
        "errors": errors,
        "backend": answerer.backend,
        "model": model_used,
        "answered_with_correct_citation": rate(answerable, lambda r: not r["refused"] and r["cited_expected"]),
        "false_refusal_rate": rate(answerable, lambda r: r["refused"]),
        "correct_refusal_rate": rate(unanswerable, lambda r: r["refused"]),
        "total_cost_usd": round(cost, 4),
        "cost_per_answer_usd": round(cost / len(ok), 5) if ok else None,
        "latency_p50_s": round(statistics.median(r["latency_s"] for r in ok), 2) if ok else None,
    }
    return {"metrics": metrics, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["retrieval", "e2e"], default="retrieval")
    parser.add_argument("--k", type=int, default=settings.top_k)
    parser.add_argument("--limit", type=int, help="only run the first N questions")
    parser.add_argument("--questions", type=Path, default=EVAL_DIR / "questions.jsonl")
    parser.add_argument("--resume", action="store_true", help="e2e: continue from the checkpoint")
    parser.add_argument("--variant", help="retrieval: score one variant instead of comparing all")
    parser.add_argument(
        "--min-hit",
        type=float,
        help="retrieval: exit non-zero if hit@k for --variant is below this (CI gate)",
    )
    args = parser.parse_args()
    if args.min_hit is not None and not args.variant:
        parser.error("--min-hit requires --variant (pick the one variant to gate on)")

    questions = load_questions(args.questions)
    if args.limit:
        questions = questions[: args.limit]

    t0 = time.perf_counter()
    if args.mode == "retrieval":
        result = run_retrieval(questions, args.k, variant=args.variant)
    else:
        result = run_e2e(questions, args.k, resume=args.resume)
        CHECKPOINT.unlink(missing_ok=True)  # finished cleanly: next run starts fresh
    result["metrics"]["seconds"] = round(time.perf_counter() - t0, 1)

    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"{args.mode}-{stamp}.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(json.dumps(result["metrics"], indent=2))
    if args.mode == "retrieval" and "rows" in result:  # single variant
        misses = [r for r in result["rows"] if not r["rank"]]
        if misses:
            print(f"\nMisses ({len(misses)}):")
            for r in misses:
                print(f"  {r['id']} -> got {r['retrieved'][:3]}")
    print(f"\nSaved {out.relative_to(EVAL_DIR.parent)}")

    if args.min_hit is not None:
        hit = result["metrics"][f"hit@{args.k}"]
        ok = hit >= args.min_hit
        print(f"\nGate: hit@{args.k}={hit} vs min {args.min_hit} -> {'PASS' if ok else 'FAIL'}")
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
