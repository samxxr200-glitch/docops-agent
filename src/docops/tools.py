"""Tools the agent can call, with their JSON schemas and implementations.

Three tools, each with a clear boundary:
  - search_docs:          ground answers in the indexed FastAPI docs (read-only)
  - search_github_issues: check the public FastAPI issue tracker (read-only, no auth)
  - escalate_to_human:    hand off when the docs and issues don't settle it (no side effects)

None of them writes anything or needs a credential. search_github_issues is the
only one that reaches the network; it fails soft so the agent can carry on.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import httpx

from docops.retrieval import Hit, Retriever

GITHUB_SEARCH_URL = "https://api.github.com/search/issues"
GITHUB_REPO = "fastapi/fastapi"


@dataclass
class ToolResult:
    content: str  # text handed back to the model
    data: dict = field(default_factory=dict)  # structured payload for the caller


# --- JSON schemas advertised to the model (OpenAI/Ollama function-calling shape) ---

SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": (
                "Search the official FastAPI documentation. Use this first for any "
                "how-to or API question. Returns numbered excerpts with their URLs."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to look up"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_github_issues",
            "description": (
                "Search open and closed issues in the FastAPI GitHub repo. Use this "
                "when the docs don't cover something and it might be a known bug, "
                "limitation, or feature request."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Keywords to search issues for"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": (
                "Hand the question to a human maintainer. Use this only when the docs "
                "and issues do not answer the question and you should not guess."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "One-line summary of the question"},
                    "reason": {"type": "string", "description": "Why this needs a human"},
                },
                "required": ["summary", "reason"],
            },
        },
    },
]


class ToolBox:
    """Executes tool calls. Holds the retriever and records the sources it surfaced."""

    def __init__(self, retriever: Retriever, k: int = 5, http: httpx.Client | None = None) -> None:
        self.retriever = retriever
        self.k = k
        self.http = http or httpx.Client(timeout=10.0, headers={"Accept": "application/vnd.github+json"})
        self.doc_hits: list[Hit] = []  # accumulates doc chunks cited across the run
        self.best_relevance: float = float("-inf")  # top cross-encoder logit seen
        self.github_issue_count: int = 0  # issues surfaced across the run

    @property
    def github_helped(self) -> bool:
        return self.github_issue_count > 0

    @property
    def names(self) -> set[str]:
        return {s["function"]["name"] for s in SCHEMAS}

    def run(self, name: str, args: dict[str, Any]) -> ToolResult:
        if name == "search_docs":
            return self._search_docs(str(args.get("query", "")))
        if name == "search_github_issues":
            return self._search_issues(str(args.get("query", "")))
        if name == "escalate_to_human":
            return self._escalate(str(args.get("summary", "")), str(args.get("reason", "")))
        return ToolResult(content=f"Unknown tool: {name}")

    def _search_docs(self, query: str) -> ToolResult:
        hits = self.retriever.search(query, k=self.k)
        start = len(self.doc_hits)
        self.doc_hits.extend(hits)
        # Judge how well the best chunk actually matches: feeds the escalation gate.
        rel = self.retriever.relevance(query, [h.text for h in hits])
        if rel:
            self.best_relevance = max(self.best_relevance, max(rel))
        lines = [f"[{start + i + 1}] {h.breadcrumb}\n{h.text}\n(source: {h.url})" for i, h in enumerate(hits)]
        body = "\n\n".join(lines) if lines else "No matching documentation found."
        return ToolResult(content=body, data={"hits": len(hits), "best_relevance": self.best_relevance})

    def _search_issues(self, query: str) -> ToolResult:
        try:
            resp = self.http.get(
                GITHUB_SEARCH_URL,
                params={"q": f"repo:{GITHUB_REPO} {query}", "per_page": 5, "sort": "reactions"},
            )
            if resp.status_code == 403:
                return ToolResult(content="GitHub issue search is rate-limited right now; rely on the docs.")
            resp.raise_for_status()
            items = resp.json().get("items", [])
        except httpx.HTTPError as e:
            return ToolResult(content=f"Could not reach GitHub issue search ({type(e).__name__}).")

        if not items:
            return ToolResult(content=f"No FastAPI issues found for '{query}'.")
        self.github_issue_count += len(items)
        lines = [f"#{it['number']} [{it['state']}] {it['title']} ({it['html_url']})" for it in items]
        return ToolResult(content="\n".join(lines), data={"issues": len(items)})

    def _escalate(self, summary: str, reason: str) -> ToolResult:
        record = {"summary": summary, "reason": reason}
        return ToolResult(
            content="Escalated to a human maintainer. " + json.dumps(record),
            data={"escalated": True, **record},
        )

    def close(self) -> None:
        self.http.close()
