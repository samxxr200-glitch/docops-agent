"""Streaming answerers, driven by fake clients (no Ollama or API key needed)."""

from types import SimpleNamespace

from docops.config import settings
from docops.ollama_backend import OllamaAnswerer
from docops.retrieval import Hit

HIT = Hit(
    score=0.9,
    doc_path="tutorial/cors.md",
    title="CORS",
    breadcrumb="CORS > Use CORSMiddleware",
    url="https://fastapi.tiangolo.com/tutorial/cors/#use-corsmiddleware",
    text="Add it with app.add_middleware(...).",
)


def _chunk(text, **extra):
    msg = SimpleNamespace(content=text)
    return SimpleNamespace(
        message=msg, model="llama3.2", prompt_eval_count=None, eval_count=None, done_reason=None, **extra
    )


class FakeOllama:
    def chat(self, **kwargs):
        assert kwargs["stream"] is True
        last = _chunk("")
        last.prompt_eval_count, last.eval_count, last.done_reason = 40, 7, "stop"
        return iter([_chunk("Use the middleware "), _chunk("[1]."), last])


def test_ollama_stream_yields_deltas_then_final_answer_with_citation():
    events = list(OllamaAnswerer(settings, client=FakeOllama()).stream("How do I enable CORS?", [HIT]))
    assert [k for k, _ in events] == ["delta", "delta", "done"]
    ans = events[-1][1]
    assert ans.text == "Use the middleware [1]."
    assert [c.url for c in ans.citations] == [HIT.url]
    assert (ans.input_tokens, ans.output_tokens, ans.stop_reason) == (40, 7, "stop")
