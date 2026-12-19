"""Answer generation, grounded in retrieved chunks.

Two backends share one `Answer` shape so the eval and the API don't care which ran:

- ClaudeAnswerer sends chunks as `search_result` blocks with citations enabled,
  so each claim comes back linked to the chunk it used (no marker parsing).
- OllamaAnswerer (see ollama_backend.py) runs a local model with no native
  citations, so it numbers the sources in the prompt and we map the model's
  "[n]" markers back to chunks here.

Pick one with DOCOPS_BACKEND=claude|ollama; build_answerer() reads it.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field

import anthropic

from docops.config import Settings, settings
from docops.retrieval import Hit

SYSTEM_PROMPT = """\
You are DocOps, a support assistant for developers using the FastAPI web framework.

Answer only from the search results provided with each question. They are \
excerpts from the official FastAPI documentation. Cite the results you rely on.

If the search results do not contain the answer, reply exactly with:
"I couldn't find this in the FastAPI docs." Then, in one sentence, say what \
the results do cover, if anything relevant. Do not answer from general \
knowledge, even if you know the answer.

Keep answers short and practical: lead with the answer, then a minimal code \
example only if it helps. Use the same names and APIs the docs use."""

# Extra rules for backends that cite with numeric markers instead of native citations.
MARKER_RULES = """\

CITATIONS ARE REQUIRED. The search results are numbered [1], [2], and so on. \
After every sentence that uses a result, write that result's number in square \
brackets, for example: "Use the status_code parameter [1]." Every factual \
sentence of your answer must end with at least one such [n] marker. Only use \
numbers that appear in the results. Do not list the sources separately."""

# Appended to the user message so a small local model can't lose the rule in a long system prompt.
MARKER_REMINDER = "\n\nRemember: end each factual sentence with its source number in brackets, like [1]."

NOT_FOUND = "I couldn't find this in the FastAPI docs."

_MARKER_RE = re.compile(r"\[(\d+)\]")


@dataclass
class Citation:
    url: str
    title: str
    cited_text: str


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    refused: bool = False
    backend: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    stop_reason: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def sources_payload(hits: list[Hit]) -> list[dict]:
    return [{"url": h.url, "title": h.breadcrumb, "score": round(h.score, 4)} for h in hits]


def numbered_sources(hits: list[Hit]) -> str:
    """Render hits as a numbered block for a prompt (used by marker-citing backends)."""
    return "\n\n".join(f"[{i}] {h.breadcrumb}\n{h.text}" for i, h in enumerate(hits, start=1))


def citations_from_markers(text: str, hits: list[Hit]) -> list[Citation]:
    """Map the distinct [n] markers in `text` to the hits they point at, in order."""
    citations: list[Citation] = []
    seen: set[int] = set()
    for match in _MARKER_RE.finditer(text):
        n = int(match.group(1))
        if n in seen or not (1 <= n <= len(hits)):
            continue
        seen.add(n)
        h = hits[n - 1]
        citations.append(Citation(url=h.url, title=h.breadcrumb, cited_text=h.text))
    return citations


def _search_result_block(hit: Hit) -> dict:
    return {
        "type": "search_result",
        "source": hit.url,
        "title": hit.breadcrumb,
        "content": [{"type": "text", "text": hit.text}],
        "citations": {"enabled": True},
    }


class ClaudeAnswerer:
    backend = "claude"

    def __init__(self, cfg: Settings = settings, client: anthropic.Anthropic | None = None) -> None:
        self.cfg = cfg
        # Zero-arg client: picks up ANTHROPIC_API_KEY or an `ant auth login` profile.
        self.client = client or anthropic.Anthropic()

    def _request(self, question: str, hits: list[Hit]) -> dict:
        return {
            "model": self.cfg.claude_model,
            "max_tokens": 4096,
            "system": SYSTEM_PROMPT,
            "output_config": {"effort": self.cfg.claude_effort},
            # If a safety classifier declines, the API retries on a fallback model.
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        *(_search_result_block(h) for h in hits),
                        {"type": "text", "text": question},
                    ],
                }
            ],
        }

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        t0 = time.perf_counter()
        response = self.client.beta.messages.create(**self._request(question, hits))
        return self._to_answer(question, hits, response, time.perf_counter() - t0)

    def stream(self, question: str, hits: list[Hit]) -> Iterator[tuple[str, str | Answer]]:
        """Yield ("delta", text) as tokens arrive, then ("done", Answer) with citations."""
        t0 = time.perf_counter()
        with self.client.beta.messages.stream(**self._request(question, hits)) as s:
            for text in s.text_stream:
                yield "delta", text
            response = s.get_final_message()
        yield "done", self._to_answer(question, hits, response, time.perf_counter() - t0)

    def _to_answer(self, question: str, hits: list[Hit], response, latency: float) -> Answer:
        parts: list[str] = []
        citations: list[Citation] = []
        seen: set[tuple[str, str]] = set()
        for block in response.content:
            if block.type != "text":
                continue
            parts.append(block.text)
            for c in block.citations or []:
                url = getattr(c, "source", "") or ""
                cited = getattr(c, "cited_text", "") or ""
                if (url, cited) in seen:
                    continue
                seen.add((url, cited))
                citations.append(Citation(url=url, title=getattr(c, "title", "") or "", cited_text=cited))

        text = "".join(parts).strip()
        if response.stop_reason == "refusal":
            text = text or "The request was declined."

        return Answer(
            question=question,
            text=text,
            citations=citations,
            sources=sources_payload(hits),
            refused=NOT_FOUND.lower() in text.lower(),
            backend=self.backend,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_s=round(latency, 3),
            stop_reason=response.stop_reason,
        )


def build_answerer(cfg: Settings = settings):
    """Return the answerer for cfg.backend. Imports the backend lazily."""
    if cfg.backend == "ollama":
        from docops.ollama_backend import OllamaAnswerer

        return OllamaAnswerer(cfg)
    if cfg.backend == "claude":
        return ClaudeAnswerer(cfg)
    raise ValueError(f"Unknown DOCOPS_BACKEND: {cfg.backend!r} (expected 'claude' or 'ollama')")
