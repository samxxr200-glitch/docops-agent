"""Tool tests with a fake retriever and a fake HTTP client (no network)."""

import httpx

from docops.retrieval import Hit
from docops.tools import ToolBox


class FakeRetriever:
    def __init__(self, relevance=7.0):
        self._relevance = relevance

    def search(self, query, k=5, **kw):
        return [
            Hit(
                0.9,
                "tutorial/cors.md",
                "CORS",
                "CORS > Use CORSMiddleware",
                "https://fastapi.tiangolo.com/tutorial/cors/#use-corsmiddleware",
                "Add CORSMiddleware.",
            ),
        ]

    def relevance(self, query, texts):
        return [self._relevance] * len(texts)


def box(handler):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return ToolBox(FakeRetriever(), http=client)


def test_search_docs_numbers_results_and_records_hits():
    tb = ToolBox(FakeRetriever())
    r = tb.run("search_docs", {"query": "cors"})
    assert "[1]" in r.content and "CORSMiddleware" in r.content
    assert len(tb.doc_hits) == 1


def test_search_docs_numbering_continues_across_calls():
    tb = ToolBox(FakeRetriever())
    tb.run("search_docs", {"query": "a"})
    r2 = tb.run("search_docs", {"query": "b"})
    assert "[2]" in r2.content  # second call starts at 2
    assert len(tb.doc_hits) == 2


def test_search_docs_tracks_best_relevance():
    tb = ToolBox(FakeRetriever(relevance=6.5))
    r = tb.run("search_docs", {"query": "cors"})
    assert r.data["best_relevance"] == 6.5
    assert tb.best_relevance == 6.5


def test_github_issues_formats_items():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "items": [
                    {"number": 42, "state": "open", "title": "WebSocket leak", "html_url": "https://x/42"},
                ]
            },
        )

    tb = box(handler)
    r = tb.run("search_github_issues", {"query": "websocket leak"})
    assert "#42" in r.content and "open" in r.content
    assert r.data["issues"] == 1
    tb.close()


def test_github_issues_rate_limit_fails_soft():
    tb = box(lambda req: httpx.Response(403, json={}))
    r = tb.run("search_github_issues", {"query": "x"})
    assert "rate-limited" in r.content.lower()
    tb.close()


def test_github_issues_network_error_fails_soft():
    def handler(request):
        raise httpx.ConnectError("boom")

    tb = box(handler)
    r = tb.run("search_github_issues", {"query": "x"})
    assert "could not reach github" in r.content.lower()
    tb.close()


def test_escalate_returns_structured_record():
    tb = ToolBox(FakeRetriever())
    r = tb.run("escalate_to_human", {"summary": "s", "reason": "needs a human"})
    assert r.data["escalated"] is True
    assert r.data["reason"] == "needs a human"


def test_unknown_tool_is_handled():
    tb = ToolBox(FakeRetriever())
    assert "unknown tool" in tb.run("nope", {}).content.lower()
