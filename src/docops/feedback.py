"""User feedback (thumbs up/down on an answer), stored as JSONL.

Feedback is the raw material for new eval cases: `evals/feedback_to_cases.py`
turns it into questions the eval suite can score, so what real users hit
becomes a regression test.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

DOCS_HOST = "fastapi.tiangolo.com"


def doc_path_from_url(url: str, docs_dir: Path | None = None) -> str | None:
    """Invert chunking.page_url: https://fastapi.tiangolo.com/tutorial/cors/#x -> tutorial/cors.md.

    A section URL like /tutorial/ could be tutorial.md or tutorial/index.md; pass the
    docs directory to resolve it by which file exists (index.md wins when neither does).
    """
    parsed = urlparse(url)
    if parsed.netloc != DOCS_HOST:
        return None
    path = parsed.path.strip("/")
    if not path:
        return "index.md"
    if docs_dir is not None and (docs_dir / f"{path}.md").exists():
        return f"{path}.md"
    return f"{path}/index.md" if docs_dir is not None else f"{path}.md"


@dataclass
class Feedback:
    question: str
    rating: str  # "up" or "down"
    answer: str = ""
    refused: bool = False
    cited_urls: list[str] = field(default_factory=list)
    comment: str = ""
    backend: str = ""
    ts: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    def to_dict(self) -> dict:
        return asdict(self)


class FeedbackStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def record(self, fb: Feedback) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(fb.to_dict()) + "\n")

    def all(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self._lock:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]
