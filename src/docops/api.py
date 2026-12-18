"""HTTP API.

Run:  uv run uvicorn docops.api:app --reload
Try:  curl -X POST localhost:8000/ask -H "content-type: application/json" \
           -d '{"question": "How do I declare a request body?"}'
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import anthropic
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from docops.answer import build_answerer
from docops.config import settings
from docops.retrieval import Retriever

STATIC_DIR = Path(__file__).parent / "static"
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["retriever"] = Retriever()
    state["answerer"] = build_answerer()
    yield
    state["retriever"].close()


app = FastAPI(title="DocOps Agent", version="0.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=settings.top_k, ge=1, le=20)


class SearchRequest(AskRequest):
    pass


@app.get("/health")
def health() -> dict:
    model = settings.claude_model if settings.backend == "claude" else settings.ollama_model
    return {"status": "ok", "collection": settings.collection, "backend": settings.backend, "model": model}


@app.post("/search")
def search(req: SearchRequest) -> dict:
    """Retrieval only: no LLM call, free to run."""
    hits = state["retriever"].search(req.question, k=req.top_k)
    return {"question": req.question, "hits": [h.__dict__ for h in hits]}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    hits = state["retriever"].search(req.question, k=req.top_k)
    try:
        return state["answerer"].answer(req.question, hits).to_dict()
    except anthropic.AuthenticationError as e:
        raise HTTPException(500, "Anthropic credentials are invalid") from e
    except TypeError as e:
        # The SDK raises TypeError at request time when no credentials resolve at all.
        if "authentication" not in str(e).lower():
            raise
        raise HTTPException(500, "No Anthropic credentials: set ANTHROPIC_API_KEY or run `ant auth login`") from e
    except anthropic.RateLimitError as e:
        raise HTTPException(429, "Rate limited by the model provider, retry shortly") from e
    except anthropic.APIStatusError as e:
        raise HTTPException(502, f"Model provider error ({e.status_code})") from e
    except anthropic.APIConnectionError as e:
        raise HTTPException(503, "Could not reach the model provider") from e
    except httpx.ConnectError as e:
        # Ollama backend selected but the local server isn't running.
        raise HTTPException(503, "Could not reach Ollama: is `ollama serve` running?") from e


@app.post("/agent")
def agent(req: AskRequest) -> dict:
    """Agentic answer: the model chooses tools (docs, GitHub issues, escalate).

    Runs on the local Ollama backend; needs `ollama serve` and a tool-capable model.
    """
    from docops.agent import Agent

    try:
        return Agent(state["retriever"]).run(req.question).to_dict()
    except httpx.ConnectError as e:
        raise HTTPException(503, "Could not reach Ollama: is `ollama serve` running?") from e
