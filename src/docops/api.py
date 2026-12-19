"""HTTP API.

Run:  uv run uvicorn docops.api:app --reload
Try:  curl -X POST localhost:8000/ask -H "content-type: application/json" \
           -d '{"question": "How do I declare a request body?"}'
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import anthropic
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from docops.answer import Answer, build_answerer, sources_payload
from docops.config import settings
from docops.feedback import Feedback, FeedbackStore
from docops.retrieval import Retriever
from docops.tracing import Trace, TraceStore, cost_usd

STATIC_DIR = Path(__file__).parent / "static"
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["retriever"] = Retriever()
    state["answerer"] = build_answerer()
    state["traces"] = TraceStore(settings.trace_path, settings.trace_buffer)
    state["feedback"] = FeedbackStore(settings.feedback_path)
    yield
    state["retriever"].close()


app = FastAPI(title="DocOps Agent", version="0.1.0", lifespan=lifespan)
if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
        allow_methods=["GET", "POST"],
        allow_headers=["content-type"],
    )
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/dashboard", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "dashboard.html")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=settings.top_k, ge=1, le=20)


class SearchRequest(AskRequest):
    pass


class FeedbackRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    rating: Literal["up", "down"]
    answer: str = Field(default="", max_length=20000)
    refused: bool = False
    cited_urls: list[str] = Field(default_factory=list, max_length=20)
    comment: str = Field(default="", max_length=1000)


@app.get("/health")
def health() -> dict:
    model = settings.claude_model if settings.backend == "claude" else settings.ollama_model
    return {"status": "ok", "collection": settings.collection, "backend": settings.backend, "model": model}


@app.get("/metrics")
def metrics() -> dict:
    """Aggregates over recent traced requests: feeds the /dashboard page."""
    return state["traces"].metrics()


@app.post("/feedback", status_code=201)
def feedback(req: FeedbackRequest) -> dict:
    """Record a thumbs up/down on an answer; feeds `evals/feedback_to_cases.py`."""
    state["feedback"].record(Feedback(**req.model_dump(), backend=settings.backend))
    return {"status": "recorded"}


@app.post("/search")
def search(req: SearchRequest) -> dict:
    """Retrieval only: no LLM call, free to run."""
    hits = state["retriever"].search(req.question, k=req.top_k)
    return {"question": req.question, "hits": [h.__dict__ for h in hits]}


def _map_answer_error(e: Exception) -> HTTPException | None:
    """Translate backend errors to HTTP status codes; None means 'not ours, re-raise'."""
    if isinstance(e, anthropic.AuthenticationError):
        return HTTPException(500, "Anthropic credentials are invalid")
    if isinstance(e, TypeError):
        # The SDK raises TypeError at request time when no credentials resolve at all.
        if "authentication" not in str(e).lower():
            return None
        return HTTPException(500, "No Anthropic credentials: set ANTHROPIC_API_KEY or run `ant auth login`")
    if isinstance(e, anthropic.RateLimitError):
        return HTTPException(429, "Rate limited by the model provider, retry shortly")
    if isinstance(e, anthropic.APIStatusError):
        return HTTPException(502, f"Model provider error ({e.status_code})")
    if isinstance(e, anthropic.APIConnectionError):
        return HTTPException(503, "Could not reach the model provider")
    if isinstance(e, httpx.ConnectError):
        return HTTPException(503, "Could not reach Ollama: is `ollama serve` running?")
    return None


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    hits = state["retriever"].search(req.question, k=req.top_k)
    try:
        ans = state["answerer"].answer(req.question, hits)
    except Exception as e:
        state["traces"].record(
            Trace(endpoint="ask", question=req.question, backend=settings.backend, error=f"{type(e).__name__}: {e}")
        )
        http = _map_answer_error(e)
        raise (http or e) from e

    state["traces"].record(
        Trace(
            endpoint="ask",
            question=req.question,
            backend=ans.backend,
            model=ans.model,
            latency_s=ans.latency_s,
            input_tokens=ans.input_tokens,
            output_tokens=ans.output_tokens,
            cost_usd=cost_usd(ans.model, ans.input_tokens, ans.output_tokens),
            n_citations=len(ans.citations),
            refused=ans.refused,
        )
    )
    return ans.to_dict()


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _trace_answer(endpoint: str, question: str, ans: Answer) -> None:
    state["traces"].record(
        Trace(
            endpoint=endpoint,
            question=question,
            backend=ans.backend,
            model=ans.model,
            latency_s=ans.latency_s,
            input_tokens=ans.input_tokens,
            output_tokens=ans.output_tokens,
            cost_usd=cost_usd(ans.model, ans.input_tokens, ans.output_tokens),
            n_citations=len(ans.citations),
            refused=ans.refused,
        )
    )


@app.post("/ask/stream")
def ask_stream(req: AskRequest) -> StreamingResponse:
    """Server-sent events: `sources`, then many `delta` tokens, then `done` (full answer).

    Mid-stream failures arrive as an `error` event, since the 200 status is already sent.
    """
    hits = state["retriever"].search(req.question, k=req.top_k)

    def events():
        yield _sse("sources", sources_payload(hits))
        try:
            for kind, payload in state["answerer"].stream(req.question, hits):
                if kind == "delta":
                    yield _sse("delta", {"text": payload})
                else:
                    _trace_answer("ask", req.question, payload)
                    yield _sse("done", payload.to_dict())
        except Exception as e:
            state["traces"].record(
                Trace(endpoint="ask", question=req.question, backend=settings.backend, error=f"{type(e).__name__}: {e}")
            )
            http = _map_answer_error(e)
            yield _sse("error", {"message": http.detail if http else f"{type(e).__name__}: {e}"})

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/agent")
def agent(req: AskRequest) -> dict:
    """Agentic answer: the model chooses tools (docs, GitHub issues, escalate).

    Runs on the local Ollama backend; needs `ollama serve` and a tool-capable model.
    """
    from docops.agent import Agent

    try:
        ans = Agent(state["retriever"]).run(req.question)
    except Exception as e:
        state["traces"].record(
            Trace(endpoint="agent", question=req.question, backend="ollama", error=f"{type(e).__name__}: {e}")
        )
        if isinstance(e, httpx.ConnectError):
            raise HTTPException(503, "Could not reach Ollama: is `ollama serve` running?") from e
        raise

    state["traces"].record(
        Trace(
            endpoint="agent",
            question=req.question,
            backend="ollama",
            model=ans.model,
            latency_s=ans.latency_s,
            n_citations=len(ans.citations),
            escalated=ans.escalated,
            steps=ans.steps,
        )
    )
    return ans.to_dict()
