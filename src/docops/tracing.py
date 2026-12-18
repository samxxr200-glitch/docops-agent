"""Per-request tracing: latency, tokens, and cost for every /ask and /agent call.

Each call is appended to a JSONL file (durable) and kept in an in-memory ring
buffer (fast to aggregate for the /metrics dashboard). Stdlib only, thread-safe:
FastAPI runs these sync endpoints in a worker thread pool.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

# Model output/input price per 1M tokens (USD). Local models cost nothing and are
# simply absent here. Keep in step with evals/run_eval.py.
PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    rate = PRICES.get(model)
    if rate is None:
        return 0.0
    return round(input_tokens / 1e6 * rate[0] + output_tokens / 1e6 * rate[1], 6)


@dataclass
class Trace:
    endpoint: str  # "ask" or "agent"
    question: str
    backend: str = ""
    model: str = ""
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    n_citations: int = 0
    refused: bool = False
    escalated: bool = False
    steps: int = 0
    error: str | None = None
    ts: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    def to_dict(self) -> dict:
        return asdict(self)


def _pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    i = min(len(s) - 1, int(round((p / 100) * (len(s) - 1))))
    return round(s[i], 3)


class TraceStore:
    def __init__(self, path: Path, buffer: int = 500) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._buf: deque[dict] = deque(maxlen=buffer)
        self._load_tail()

    def _load_tail(self) -> None:
        # Warm the buffer from the tail of the file so the dashboard survives a restart.
        if not self.path.exists():
            return
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for line in lines[-self._buf.maxlen :]:
            if line.strip():
                try:
                    self._buf.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    def record(self, trace: Trace) -> None:
        row = trace.to_dict()
        with self._lock:
            self._buf.append(row)
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
            except OSError:
                pass  # tracing must never break the request

    def recent(self, n: int = 20) -> list[dict]:
        with self._lock:
            return list(self._buf)[-n:][::-1]

    def metrics(self) -> dict:
        with self._lock:
            rows = list(self._buf)
        ask = [r for r in rows if r["endpoint"] == "ask"]
        agent = [r for r in rows if r["endpoint"] == "agent"]
        ok = [r for r in rows if not r["error"]]
        lat = [r["latency_s"] for r in ok]

        def ratio(items: list[dict], pred) -> float | None:
            good = [r for r in items if not r["error"]]
            return round(sum(1 for r in good if pred(r)) / len(good), 3) if good else None

        return {
            "requests": len(rows),
            "by_endpoint": {"ask": len(ask), "agent": len(agent)},
            "errors": sum(1 for r in rows if r["error"]),
            "latency_p50_s": _pct(lat, 50),
            "latency_p95_s": _pct(lat, 95),
            "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 4),
            "avg_cost_usd": round(sum(r["cost_usd"] for r in rows) / len(ok), 6) if ok else None,
            "total_tokens": sum(r["input_tokens"] + r["output_tokens"] for r in rows),
            "refusal_rate": ratio(ask, lambda r: r["refused"]),
            "escalation_rate": ratio(agent, lambda r: r["escalated"]),
            "recent": rows[-20:][::-1],  # newest first; rows already copied under the lock
        }
