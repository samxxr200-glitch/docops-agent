# docops-agent

A support agent for developers using FastAPI. It answers questions from the official FastAPI docs, cites the section each claim comes from, and says so when the docs don't cover a question instead of guessing. An eval suite measures how often it gets this right, so every change to retrieval or prompting shows up as a number.

> **Status: week 1 of 6.** Ingestion, retrieval, cited answers, HTTP API and the first eval baseline are done. See the [roadmap](#roadmap).

## How it works

```
FastAPI docs (pinned tag 0.168.1, 148 pages)
        │  sparse git clone: only docs/en/docs
        ▼
Heading-aware chunker ──► 1,001 chunks, each with a breadcrumb and a deep link
        │                  e.g. "CORS > Use CORSMiddleware" → /tutorial/cors/#use-corsmiddleware
        ▼
bge-small-en-v1.5 embeddings (fastembed, ONNX, runs on CPU)
        ▼
Qdrant (embedded local mode)
        ▼
POST /ask ──► top-k chunks ──► Claude (search_result blocks, citations on)
                                   └─► answer + citations, or "I couldn't find this in the FastAPI docs."
```

Design choices:

- **Citations come from the API, not the prompt.** Retrieved chunks are sent as `search_result` content blocks with citations enabled, so each part of the answer comes back linked to the exact chunk and URL it used. No parsing of `[1]`-style markers.
- **Refusing is part of the job.** The system prompt requires a fixed "not found" sentence when the sources don't cover the question. The eval counts both wrong refusals and missed refusals.
- **Reproducible corpus.** The docs are pinned to a release tag, so eval scores are comparable across runs.
- **Chunks follow the doc structure.** Chunks split on headings (never inside code fences), very short sections merge forward, long ones split by paragraph, and `{* include *}` directives are removed.

## Results

### Retrieval baseline (week 1)

60 answerable questions written by hand from the docs, phrased the way a developer would ask them (e.g. *"My React frontend on localhost:3000 gets CORS errors calling my API. How do I allow it?"*). A hit means the right doc page is in the top-k results.

| Retriever | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| Dense only (bge-small, k=5) | 0.867 | 0.900 | 0.933 | 0.891 |

The 4 misses, which week 2 targets:

| Question | What went wrong |
|---|---|
| Two pydantic models in one body | Matched "form models" and "dataclasses" instead of *multiple body params* |
| Body as a plain list of objects | Matched the general *request body* page, not *bodies of pure lists* |
| Run a dependency for every endpoint | Matched *frontend* and *lifespan* |
| Load an ML model at startup | Top 5 filled with chunks from one page (*deployment concepts*) |

These point at two fixes: hybrid keyword + vector search for exact terms like `lifespan` and `Depends`, and removing duplicate pages from the results.

### End-to-end (Claude answers)

`uv run python evals/run_eval.py --mode e2e` reports the following. The baseline is filled in once it has been run.

| Metric | Value |
|---|---|
| Answered with a citation to the right page | _pending_ |
| False refusal rate (answerable questions) | _pending_ |
| Correct refusal rate (10 out-of-scope questions) | _pending_ |
| Cost per answer / p50 latency | _pending_ |

## Run it

Requires [uv](https://docs.astral.sh/uv/) and git.

```bash
uv sync
uv run python -m docops.ingest          # fetch docs + build the index (~5 min on CPU)
uv run python evals/run_eval.py         # retrieval eval: free, no API key

# Claude answers need credentials:
ant auth login                          # or: cp .env.example .env and set ANTHROPIC_API_KEY
uv run uvicorn docops.api:app --reload
```

```bash
curl -X POST localhost:8000/ask -H "content-type: application/json" \
     -d '{"question": "How do I return status 201 when an item is created?"}'
```

| Endpoint | What it does |
|---|---|
| `GET /health` | Liveness and config |
| `POST /search` | Retrieval only, no LLM call |
| `POST /ask` | Answer with citations, token usage and latency |

Tests and lint: `uv run pytest` and `uv run ruff check src tests evals` (also run in CI).

## Project layout

```
src/docops/
  chunking.py    markdown → chunks with breadcrumbs and deep links
  ingest.py      fetch → chunk → embed → index
  retrieval.py   vector search
  answer.py      Claude call with search_result citations
  api.py         FastAPI app
evals/
  questions.jsonl   60 answerable + 10 out-of-scope questions
  run_eval.py       retrieval and end-to-end metrics
  results/          saved runs (JSON)
tests/              unit and API tests (no network, no API key)
```

## Roadmap

- [x] **Week 1:** ingestion, dense retrieval, cited answers, API, eval set and retrieval baseline
- [ ] **Week 2:** hybrid search (BM25 + vectors), reranking, result de-duplication; before/after table
- [ ] **Week 3:** agent tools (search docs, search GitHub issues, draft an issue, hand off to a human) with guardrails
- [ ] **Week 4:** tracing, a cost and latency dashboard, Docker, deployment, evals required to pass in CI
- [ ] **Weeks 5–6:** Expo mobile client with streaming answers, feedback that turns into new eval cases, demo video
