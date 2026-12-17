"""Local, free answer backend using Ollama.

Ollama models have no native citation feature, so we number the retrieved
chunks in the prompt and map the model's "[n]" markers back to those chunks
(see answer.citations_from_markers). Cost is always zero.
"""

from __future__ import annotations

import time

import ollama

from docops.answer import (
    MARKER_REMINDER,
    MARKER_RULES,
    NOT_FOUND,
    SYSTEM_PROMPT,
    Answer,
    citations_from_markers,
    numbered_sources,
    sources_payload,
)
from docops.config import Settings, settings
from docops.retrieval import Hit


class OllamaAnswerer:
    backend = "ollama"

    def __init__(self, cfg: Settings = settings, client: ollama.Client | None = None) -> None:
        self.cfg = cfg
        # A timeout stops one stuck generation from blocking the whole run forever.
        self.client = client or ollama.Client(host=cfg.ollama_host, timeout=cfg.ollama_timeout_s)

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        user = f"Search results:\n\n{numbered_sources(hits)}\n\nQuestion: {question}{MARKER_REMINDER}"
        t0 = time.perf_counter()
        response = self.client.chat(
            model=self.cfg.ollama_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT + MARKER_RULES},
                {"role": "user", "content": user},
            ],
            options={
                "temperature": 0,
                "num_ctx": self.cfg.ollama_num_ctx,
                "num_predict": self.cfg.ollama_num_predict,
            },
        )
        latency = time.perf_counter() - t0

        text = (response.message.content or "").strip()
        refused = NOT_FOUND.lower() in text.lower()
        citations = [] if refused else citations_from_markers(text, hits)

        return Answer(
            question=question,
            text=text,
            citations=citations,
            sources=sources_payload(hits),
            refused=refused,
            backend=self.backend,
            model=response.model or self.cfg.ollama_model,
            input_tokens=response.prompt_eval_count or 0,
            output_tokens=response.eval_count or 0,
            latency_s=round(latency, 3),
            stop_reason=response.done_reason,
        )
