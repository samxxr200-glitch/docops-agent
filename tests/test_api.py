"""API tests with fake retriever/answerer: no index, model download or API key needed."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from docops import api
from docops.answer import Answer, Citation
from docops.retrieval import Hit

HIT = Hit(
    score=0.9,
    doc_path="tutorial/cors.md",
    title="CORS",
    breadcrumb="CORS > Use CORSMiddleware",
    url="https://fastapi.tiangolo.com/tutorial/cors/#use-corsmiddleware",
    text="Import CORSMiddleware and add it with app.add_middleware(...).",
)


class FakeRetriever:
    def search(self, query, k=None):
        return [HIT][: k or 5]

    def close(self):
        pass


class FakeAnswerer:
    def __init__(self, exc=None):
        self.exc = exc

    def stream(self, question, hits):
        if self.exc:
            raise self.exc
        yield "delta", "Add "
        yield "delta", "CORSMiddleware."
        yield "done", self.answer(question, hits)

    def answer(self, question, hits):
        if self.exc:
            raise self.exc
        return Answer(
            question=question,
            text="Add CORSMiddleware.",
            citations=[Citation(url=hits[0].url, title=hits[0].breadcrumb, cited_text=hits[0].text)],
        )


@pytest.fixture
def client(monkeypatch, tmp_path):
    from docops.tracing import TraceStore

    monkeypatch.setattr(api, "Retriever", FakeRetriever)
    monkeypatch.setattr(api, "build_answerer", lambda: FakeAnswerer())
    # Keep traces out of the real data/ dir during tests.
    monkeypatch.setattr(api, "TraceStore", lambda path, buffer: TraceStore(tmp_path / "traces.jsonl", buffer))
    from docops.feedback import FeedbackStore

    monkeypatch.setattr(api, "FeedbackStore", lambda path: FeedbackStore(tmp_path / "feedback.jsonl"))
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert "backend" in body


def test_ui_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "<!doctype html>" in r.text.lower()
    assert client.get("/static/app.js").status_code == 200


def test_search_returns_hits(client):
    body = client.post("/search", json={"question": "cors?"}).json()
    assert body["hits"][0]["url"].endswith("#use-corsmiddleware")


def test_ask_returns_answer_with_citations(client):
    body = client.post("/ask", json={"question": "How do I enable CORS?"}).json()
    assert body["text"] == "Add CORSMiddleware."
    assert body["citations"][0]["url"] == HIT.url


def test_ask_validates_input(client):
    assert client.post("/ask", json={"question": "x"}).status_code == 422


def test_ask_without_credentials_returns_clear_error(client):
    api.state["answerer"] = FakeAnswerer(TypeError("Could not resolve authentication method."))
    r = client.post("/ask", json={"question": "How do I enable CORS?"})
    assert r.status_code == 500
    assert "ANTHROPIC_API_KEY" in r.json()["detail"]


def test_metrics_counts_traced_requests(client):
    client.post("/ask", json={"question": "How do I enable CORS?"})
    m = client.get("/metrics").json()
    assert m["requests"] >= 1
    assert m["by_endpoint"]["ask"] >= 1
    assert "recent" in m


def test_dashboard_is_served(client):
    r = client.get("/dashboard")
    assert r.status_code == 200
    assert "<!doctype html>" in r.text.lower()


def _events(body: str) -> list[tuple[str, dict | list]]:
    out = []
    for block in body.strip().split("\n\n"):
        event, data = block.split("\n", 1)
        out.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


def test_ask_stream_emits_sources_deltas_then_done(client):
    r = client.post("/ask/stream", json={"question": "How do I enable CORS?"})
    assert r.headers["content-type"].startswith("text/event-stream")
    events = _events(r.text)
    assert [e for e, _ in events] == ["sources", "delta", "delta", "done"]
    assert events[0][1][0]["url"] == HIT.url
    assert "".join(d["text"] for e, d in events if e == "delta") == "Add CORSMiddleware."
    assert events[-1][1]["citations"][0]["url"] == HIT.url


def test_ask_stream_reports_midstream_error_as_event(client, monkeypatch):
    monkeypatch.setitem(api.state, "answerer", FakeAnswerer(exc=httpx.ConnectError("down")))
    events = _events(client.post("/ask/stream", json={"question": "How do I enable CORS?"}).text)
    assert events[-1][0] == "error"
    assert "Ollama" in events[-1][1]["message"]


def test_feedback_is_recorded(client):
    body = {"question": "How do I enable CORS?", "rating": "up", "cited_urls": [HIT.url]}
    assert client.post("/feedback", json=body).status_code == 201
    rows = api.state["feedback"].all()
    assert rows[0]["rating"] == "up"
    assert rows[0]["cited_urls"] == [HIT.url]


def test_feedback_rejects_unknown_rating(client):
    r = client.post("/feedback", json={"question": "How do I enable CORS?", "rating": "meh"})
    assert r.status_code == 422


def test_cors_is_off_unless_configured(client):
    r = client.options(
        "/ask/stream", headers={"Origin": "http://localhost:8081", "Access-Control-Request-Method": "POST"}
    )
    assert "access-control-allow-origin" not in r.headers
