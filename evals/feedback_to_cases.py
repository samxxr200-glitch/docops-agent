"""Turn user feedback into eval cases.

  uv run python evals/feedback_to_cases.py            # write, don't touch questions.jsonl
  uv run python evals/feedback_to_cases.py --apply    # also append the confident cases

Rules (per distinct question, latest feedback wins):
  - thumbs up on a cited answer   -> answerable case, expected_docs = the cited pages
  - thumbs up on a refusal        -> out-of-scope case (should_refuse)
  - thumbs down                   -> goes to a review queue: we know the answer was
                                     wrong, not what the right page is, so a human
                                     fills in expected_docs before it joins the suite

Confident cases are appended to questions.jsonl with ids fb001, fb002, ... only with
--apply; the review queue lands in evals/results/feedback-review.jsonl.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from docops.config import settings
from docops.feedback import doc_path_from_url

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS = EVAL_DIR / "questions.jsonl"
REVIEW = EVAL_DIR / "results" / "feedback-review.jsonl"


def _norm(q: str) -> str:
    return " ".join(q.lower().split())


def build_cases(
    feedback: list[dict], known_questions: set[str], docs_dir: Path | None, start_id: int = 1
) -> tuple[list[dict], list[dict]]:
    """Return (confident cases, review queue). Questions already in the suite are skipped."""
    latest: dict[str, dict] = {}
    for row in feedback:  # later rows overwrite earlier ones
        latest[_norm(row["question"])] = row

    cases: list[dict] = []
    review: list[dict] = []
    n = start_id
    for key, row in latest.items():
        if key in known_questions:
            continue
        if row["rating"] == "down":
            review.append(
                {
                    "question": row["question"],
                    "comment": row.get("comment", ""),
                    "was_refused": row.get("refused", False),
                    "cited_docs": _docs(row, docs_dir),
                    "expected_docs": [],
                    "ts": row.get("ts", ""),
                }
            )
        elif row.get("refused"):
            cases.append(
                {
                    "id": f"fb{n:03d}",
                    "question": row["question"],
                    "expected_docs": [],
                    "should_refuse": True,
                    "category": "feedback",
                }
            )
            n += 1
        else:
            docs = _docs(row, docs_dir)
            if docs:
                cases.append(
                    {"id": f"fb{n:03d}", "question": row["question"], "expected_docs": docs, "category": "feedback"}
                )
                n += 1
    return cases, review


def _docs(row: dict, docs_dir: Path | None) -> list[str]:
    docs = [doc_path_from_url(u, docs_dir) for u in row.get("cited_urls", [])]
    return sorted({d for d in docs if d})


def _next_id(existing: list[dict]) -> int:
    ids = [int(c["id"][2:]) for c in existing if c["id"].startswith("fb") and c["id"][2:].isdigit()]
    return max(ids, default=0) + 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feedback", type=Path, default=settings.feedback_path)
    ap.add_argument("--apply", action="store_true", help="append confident cases to questions.jsonl")
    args = ap.parse_args()

    if not args.feedback.exists():
        print(f"No feedback yet at {args.feedback}")
        return 0
    feedback = [json.loads(line) for line in args.feedback.read_text(encoding="utf-8").splitlines() if line.strip()]
    existing = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    docs_dir = settings.docs_dir if settings.docs_dir.exists() else None

    cases, review = build_cases(feedback, {_norm(c["question"]) for c in existing}, docs_dir, _next_id(existing))

    REVIEW.parent.mkdir(parents=True, exist_ok=True)
    REVIEW.write_text("".join(json.dumps(r) + "\n" for r in review), encoding="utf-8")
    print(f"{len(feedback)} feedback rows -> {len(cases)} confident cases, {len(review)} to review ({REVIEW})")
    for c in cases:
        print(f"  + {c['id']}  {c['question']}")

    if args.apply and cases:
        with QUESTIONS.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(c) + "\n" for c in cases)
        print(f"Appended {len(cases)} cases to {QUESTIONS.name}")
    elif cases:
        print("Re-run with --apply to add them to questions.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
