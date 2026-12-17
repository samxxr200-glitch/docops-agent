"""Answer generation with Claude, grounded in retrieved chunks.

Retrieved chunks are sent as `search_result` content blocks with citations
enabled, so every claim in the answer comes back linked to the chunk it came
from: no prompt-parsing of "[1]" markers needed.
"""

from __future__ import annotations

import time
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

NOT_FOUND = "I couldn't find this in the FastAPI docs."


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
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    stop_reason: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _search_result_block(hit: Hit) -> dict:
    return {
        "type": "search_result",
        "source": hit.url,
        "title": hit.breadcrumb,
        "content": [{"type": "text", "text": hit.text}],
        "citations": {"enabled": True},
    }


class Answerer:
    def __init__(self, cfg: Settings = settings, client: anthropic.Anthropic | None = None) -> None:
        self.cfg = cfg
        # Zero-arg client: picks up ANTHROPIC_API_KEY or an `ant auth login` profile.
        self.client = client or anthropic.Anthropic()

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        t0 = time.perf_counter()
        response = self.client.beta.messages.create(
            model=self.cfg.claude_model,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            output_config={"effort": self.cfg.claude_effort},
            # If a safety classifier declines, the API retries on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[
                {
                    "role": "user",
                    "content": [
                        *(_search_result_block(h) for h in hits),
                        {"type": "text", "text": question},
                    ],
                }
            ],
        )
        latency = time.perf_counter() - t0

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
            sources=[{"url": h.url, "title": h.breadcrumb, "score": round(h.score, 4)} for h in hits],
            refused=NOT_FOUND.lower() in text.lower(),
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_s=round(latency, 3),
            stop_reason=response.stop_reason,
        )
