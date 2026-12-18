"""A small tool-using agent over the local Ollama backend.

The model drives: it decides when to search the docs, when to check GitHub
issues, and when to escalate. Code enforces the boundaries:

  - a hard step cap (no infinite tool loops),
  - answers must be grounded: the agent has to call search_docs before it may
    give a final answer; if it tries to answer first, it gets one nudge,
  - citations are taken from the doc chunks the tools surfaced, via [n] markers,
  - escalation is code-governed, not left to the model: the agent escalates when
    the best retrieved chunk scores below a relevance floor and GitHub issues
    turned up nothing; a small model otherwise both under- and over-escalates.

The same loop shape works for Claude's tool use; this ships the free local path.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import ollama

from docops.answer import Citation, citations_from_markers, sources_payload
from docops.config import Settings, settings
from docops.retrieval import Retriever
from docops.tools import SCHEMAS, ToolBox

SYSTEM_PROMPT = """\
You are DocOps, a support agent for developers using the FastAPI web framework.

You have three tools:
- search_docs: the official FastAPI documentation. Call this FIRST for any question.
- search_github_issues: the FastAPI issue tracker, for suspected bugs or missing features.
- escalate_to_human: hand off when the docs and issues do not answer the question.

Rules:
- Always call search_docs before you answer. Answer only from what the tools return.
- The doc excerpts are numbered [1], [2], .... End each factual sentence with the
  number of the excerpt it came from, like [1]. Only cite numbers you have seen.
- If the docs do not cover the question, check GitHub issues. If neither settles it,
  call escalate_to_human instead of guessing.
- Keep answers short and practical. Use the names and APIs the docs use."""

# Shown to the model after the code force-grounds a premature answer.
FORCED_GROUNDING_NOTE = (
    "You answered before searching the docs. Here are documentation excerpts for "
    "the question; use them, cite them with [n], and answer again."
)

# Shown to the model when it escalates a question the docs or issues actually cover.
UNWARRANTED_ESCALATION_NOTE = (
    "Do not escalate: the documentation and issues above are relevant to this "
    "question. Answer from them and cite with [n]."
)


@dataclass
class AgentStep:
    tool: str
    args: dict
    result_preview: str


@dataclass
class AgentAnswer:
    question: str
    text: str
    citations: list[Citation] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    trace: list[AgentStep] = field(default_factory=list)
    steps: int = 0
    searched_docs: bool = False
    escalated: bool = False
    model: str = ""
    latency_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class Agent:
    def __init__(
        self,
        retriever: Retriever,
        cfg: Settings = settings,
        client: ollama.Client | None = None,
        max_steps: int = 6,
    ) -> None:
        self.cfg = cfg
        self.retriever = retriever
        self.max_steps = max_steps
        self.client = client or ollama.Client(host=cfg.ollama_host, timeout=cfg.ollama_timeout_s)

    def run(self, question: str) -> AgentAnswer:
        tools = ToolBox(self.retriever, k=self.cfg.top_k)
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        trace: list[AgentStep] = []
        escalated = False
        forced = False
        escalation_rejected = False
        answer_text = ""
        t0 = time.perf_counter()

        def question_coverage() -> float:
            # How well the retrieved chunks cover the user's ACTUAL question, not the
            # model's paraphrase of it — a weak search query shouldn't trigger a
            # handoff when the docs do in fact cover what was asked.
            if not tools.doc_hits:
                return float("-inf")
            rels = self.retriever.relevance(question, [h.text for h in tools.doc_hits])
            return max(rels) if rels else float("-inf")

        def should_escalate() -> bool:
            # The docs were searched, nothing covers the question above the relevance
            # floor, and GitHub issues didn't surface anything either.
            return (
                bool(tools.doc_hits) and question_coverage() < self.cfg.escalate_threshold and not tools.github_helped
            )

        def escalate() -> str:
            result = tools.run(
                "escalate_to_human",
                {"summary": question, "reason": "The FastAPI docs do not cover this question."},
            )
            trace.append(AgentStep(tool="escalate_to_human", args={"auto": True}, result_preview=result.content[:160]))
            return "This isn't covered by the FastAPI documentation, so I've escalated it to a human maintainer."

        for _step in range(self.max_steps):
            resp = self.client.chat(
                model=self.cfg.ollama_model,
                messages=messages,
                tools=SCHEMAS,
                options={
                    "temperature": 0,
                    "num_ctx": self.cfg.ollama_num_ctx,
                    "num_predict": self.cfg.ollama_num_predict,
                },
            )
            msg = resp.message
            messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": msg.tool_calls or []})

            if not msg.tool_calls:
                # Guardrail: never answer ungrounded. If the model skipped the docs,
                # run search_docs ourselves once and make it answer from the result.
                if not tools.doc_hits and not forced:
                    forced = True
                    result = tools.run("search_docs", {"query": question})
                    trace.append(
                        AgentStep(
                            tool="search_docs",
                            args={"query": question},
                            result_preview="(forced) " + result.content[:140],
                        )
                    )
                    # Gate: if the forced search shows nothing covers it, escalate.
                    if should_escalate():
                        escalated = True
                        answer_text = escalate()
                        break
                    messages.append({"role": "tool", "name": "search_docs", "content": result.content})
                    messages.append({"role": "system", "content": FORCED_GROUNDING_NOTE})
                    continue
                answer_text = (msg.content or "").strip()
                break

            for call in msg.tool_calls:
                name = call.function.name
                args = dict(call.function.arguments or {})
                # Escalation is code-governed: accept it only when nothing covers the
                # question. If the docs or issues do, reject it once and make the model
                # answer — the small model otherwise escalates documented questions.
                if name == "escalate_to_human" and not should_escalate() and not escalation_rejected:
                    escalation_rejected = True
                    trace.append(AgentStep(tool=name, args=args, result_preview="(rejected: covered by docs/issues)"))
                    messages.append({"role": "tool", "name": name, "content": UNWARRANTED_ESCALATION_NOTE})
                    continue
                result = tools.run(name, args)
                escalated = escalated or result.data.get("escalated", False)
                trace.append(AgentStep(tool=name, args=args, result_preview=result.content[:160]))
                messages.append({"role": "tool", "name": name, "content": result.content})
            if escalated:
                answer_text = answer_text or "I've escalated this to a human maintainer."
                break

            # Guardrail: once the docs have been searched and nothing covers the
            # question, escalate instead of answering from weak chunks.
            if should_escalate():
                escalated = True
                answer_text = escalate()
                break
        else:
            answer_text = answer_text or "I couldn't resolve this within the step limit."

        latency = time.perf_counter() - t0
        # llama3.2 sometimes prefixes its reply with a stray role token.
        answer_text = answer_text.removeprefix("assistant").lstrip()
        citations = citations_from_markers(answer_text, tools.doc_hits)
        # Dedup the surfaced doc chunks by URL for a clean "sources" list.
        seen: set[str] = set()
        unique_hits = [h for h in tools.doc_hits if not (h.url in seen or seen.add(h.url))]
        searched = bool(tools.doc_hits)
        tools.close()

        return AgentAnswer(
            question=question,
            text=answer_text,
            citations=citations,
            sources=sources_payload(unique_hits),
            trace=trace,
            steps=len(trace),
            searched_docs=searched,
            escalated=escalated,
            model=self.cfg.ollama_model,
            latency_s=round(latency, 3),
        )
