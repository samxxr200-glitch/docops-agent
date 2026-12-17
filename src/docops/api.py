"""HTTP API.

Run:  uv run uvicorn docops.api:app --reload
Try:  curl -X POST localhost:8000/ask -H "content-type: application/json" \
           -d '{"question": "How do I declare a request body?"}'
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import anthropic
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from docops.answer import Answerer
from docops.config import settings
from docops.retrieval import Retriever

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["retriever"] = Retriever()
    state["answerer"] = Answerer()
    yield
    state["retriever"].close()


app = FastAPI(title="DocOps Agent", version="0.1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=settings.top_k, ge=1, le=20)


class SearchRequest(AskRequest):
    pass


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "collection": settings.collection, "model": settings.claude_model}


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
