# docops-agent

**An eval-driven support agent over the FastAPI docs, and what the numbers taught me:** hybrid search beat dense on recall (hit@5 0.942 → 0.975 on 121 questions, confirmed on a held-out 61), a cross-encoder reranker made top-1 worse (0.80 → 0.68) so I left it off, and the three real retrieval misses all trace to a developer's wording differing from the docs'. See the [error analysis](docs/error-analysis.md).

A support agent for developers using FastAPI. It answers questions from the official FastAPI docs, cites the section each claim comes from, and says so when the docs don't cover a question instead of guessing. An eval suite measures how often it gets this right, so every change to retrieval or prompting shows up as a number.

> **Status: week 6 of 6.** Retrieval, cited answers, an agent with guardrails, tracing, Docker + CI, and now a mobile client with streaming answers and a feedback loop into the eval suite. See the [demo video](docs/demo.mp4) and the [roadmap](#roadmap).

![The web UI answering a question, with a code example and a citation to the exact doc section](docs/screenshot.png)

## How it works

```
FastAPI docs (pinned tag 0.168.1, 148 pages)
        │  sparse git clone: only docs/en/docs
        ▼
Heading-aware chunker ──► 1,001 chunks, each with a breadcrumb and a deep link
        │                  e.g. "CORS > Use CORSMiddleware" → /tutorial/cors/#use-corsmiddleware
        ▼
bge-small dense embeddings + BM25 sparse vectors (fastembed, ONNX, CPU)
        ▼
Qdrant (embedded local mode)
        ▼
POST /ask ──► hybrid search (RRF) + page dedup ──► top-k chunks ──► answer backend (swappable)
                                   ├─ Claude: search_result blocks, native citations
                                   └─ Ollama (local, free): numbered sources, [n] markers
                                   └─► answer + citations, or "I couldn't find this in the FastAPI docs."
```

A small web UI at `/` sits on top of the same `/ask` endpoint.

Design choices:

- **Two swappable backends behind one `Answer` shape.** `DOCOPS_BACKEND=claude` uses a hosted model; `ollama` runs a model locally for free. The eval and UI don't care which is active.
- **Citations, two ways.** Claude returns them natively via `search_result` blocks (no marker parsing). Local models have no such feature, so sources are numbered in the prompt and the model's `[n]` markers are mapped back to chunks.
- **Refusing is part of the job.** The system prompt requires a fixed "not found" sentence when the sources don't cover the question. The eval counts both wrong refusals and missed refusals.
- **Hybrid retrieval, chosen by measurement.** Dense embeddings and BM25 keyword search are fused with Reciprocal Rank Fusion, with one chunk per page. The eval drove the config — including turning the reranker off because it hurt (see [Retrieval](#retrieval)).
- **Reproducible corpus.** The docs are pinned to a release tag, so eval scores are comparable across runs.
- **Chunks follow the doc structure.** Chunks split on headings (never inside code fences), very short sections merge forward, long ones split by paragraph, and `{* include *}` directives are removed.

## Results

### Retrieval

121 answerable questions written by hand from the docs, phrased the way a developer would ask them (e.g. *"My React frontend on localhost:3000 gets CORS errors calling my API. How do I allow it?"*). A hit means the right doc page is in the top-k results. `run_eval.py --mode retrieval` scores every variant in one pass.

The set grew in two steps. The first 60 questions were used to choose the config. I then wrote 61 more, covering pages the first set never touched, *after* the config was fixed, so they act as a held-out check:

| Retriever | hit@1 | hit@3 | hit@5 | MRR | hit@5, first 60 | hit@5, held-out 61 |
|---|---|---|---|---|---|---|
| Dense only (bge-small), week-1 baseline | **0.843** | 0.909 | 0.942 | **0.882** | 0.933 | 0.951 |
| Hybrid (BM25 + dense, RRF fusion) | 0.802 | 0.934 | 0.967 | 0.871 | 0.950 | 0.984 |
| Hybrid + page de-duplication | 0.802 | **0.950** | **0.975** | 0.876 | **0.967** | 0.984 |
| Hybrid + cross-encoder rerank + dedup | 0.678 | 0.901 | 0.959 | 0.796 | 0.950 | 0.967 |

**What the numbers say, and the decision they drove.** Hybrid search raises recall: the right page lands in the top 5 more often (0.942 → **0.975**) and in the top 3 more often (0.909 → 0.950), because BM25 catches exact terms like `lifespan` and `Depends` that embeddings alone ranked lower. But it *lowers* top-1 (0.843 → 0.802): BM25 also pulls up pages that merely share keywords. Adding a cross-encoder reranker made top-1 clearly worse (0.678) on this corpus, so **I measured it and left it off** (it stays behind `DOCOPS_RERANK=1` to re-check on a bigger corpus). All of this replicated on the held-out 61, not just the questions the config was tuned on.

How much to trust it: 121 questions is small. A 3-point gap in hit@5 is about 4 questions, so treat hit@5 differences under ~3 points as noise. The hit@1 drop from hybrid (0.843 → 0.802) and the rerank drop (→ 0.678) are bigger than that. Where the misses come from is in [docs/error-analysis.md](docs/error-analysis.md).

The answer step reads the top 5 chunks, so recall@5 matters more than rank@1 for answer quality. **Default: hybrid + dedup.** This is a deliberate precision-for-recall trade, backed by the table, not a guess.

Page de-duplication fixed the clearest week-1 miss directly — *"load an ML model at startup"*, where the top 5 had been filled with five chunks of one wrong page; collapsing to one chunk per page let other pages surface.

These point at two fixes: hybrid keyword + vector search for exact terms like `lifespan` and `Depends`, and removing duplicate pages from the results.

### End-to-end answers

Full answers over all 70 questions, scored by `evals/run_eval.py --mode e2e`. The
first baseline uses the **free local backend** (`llama3.2` via Ollama), so the whole
run costs nothing. The columns are backend-agnostic, so a hosted model (Claude)
drops straight into the empty column. (This baseline was taken with dense retrieval;
re-running it under the new hybrid default is a quick follow-up.)

| Metric | llama3.2 (local, free) | Claude (hosted) |
|---|---|---|
| Answered with a citation to the right page (of 60) | **0.77** (46/60) | _needs API credit_ |
| False refusal rate — answerable questions wrongly refused | **0.00** | _needs API credit_ |
| Correct refusal rate — out-of-scope questions refused (of 10) | **0.60** (6/10) | _needs API credit_ |
| Cost per answer | **$0.00** | _needs API credit_ |
| p50 latency (CPU, no GPU) | **48 s** | _needs API credit_ |

What this says about the local model:

- **It stays grounded and never bluffs a refusal.** Every answerable question got an
  answer, and 77% cited the exact page the docs put it on. It never refused a question
  it should have answered (0% false refusals).
- **It over-answers out-of-scope questions.** It correctly refused 6 of 10 questions the
  docs don't cover, but answered the other 4 (e.g. a CSS-grid and a Celery question) from
  the retrieved chunks instead of saying "not in the docs." This is the known weakness of
  a 3B local model and the clearest reason to (a) add a retrieval-score threshold that
  refuses when the top hit is weak, and (b) compare against a stronger hosted model — both
  on the roadmap. Measuring this gap is the point of the eval.

Run it yourself (free, no key, needs Ollama): `DOCOPS_BACKEND=ollama uv run python evals/run_eval.py --mode e2e`.

### Agent

The agent decides for itself when to search the docs, when to check the GitHub issue tracker, and when to hand a question to a human; code enforces the boundaries. `evals/run_agent.py` scores 12 cases: 6 answerable from the docs, 3 that need the issue tracker, 3 out-of-scope.

| Metric | llama3.2 (local, free) |
|---|---|
| Grounded — searched the docs before answering | **1.00** |
| Checked GitHub issues when the docs didn't cover it | **1.00** |
| Escalation recall — out-of-scope questions handed off (of 3) | **1.00** |
| False-escalation rate — answerable questions wrongly handed off | **0.00** |
| p50 latency (CPU, no GPU) | 45–75 s |

**Escalation is code-governed, and getting there took two measured fixes.** A 3B local model left to decide for itself escalated nothing: it answered every out-of-scope question from loosely related chunks, the same over-answering the end-to-end eval flagged. So escalation is no longer the model's call.

- After each search, a cross-encoder scores how well the best chunk matches the question. The logits separate cleanly: in-scope questions score positive (roughly +1 to +8), out-of-scope ones below 0 (down to about −11). Below a 0 floor the docs don't cover the question and the agent escalates. This is the retrieval-score threshold the end-to-end section called for, built from the reranker that week 2 measured and left off ranking.
- The first version measured only recall and hit 1.00, but adding a precision metric exposed the opposite failure: it also escalated answerable questions. Two causes, two fixes — skip escalation when the GitHub issue tracker already answered (the bug-report cases), and judge coverage against the user's actual question rather than the model's weaker search phrasing (an OAuth2 question). False escalation dropped from 0.11 to 0.00.

**The real limit is latency, and it's the local model.** Answering a doc question runs 40–150 s on CPU, and a slow generation occasionally stalls past the 180 s timeout — 0 to 2 of the 12 cases, varying by run. The eval records a timeout as a failed case and keeps going instead of dying. A hosted backend removes this; the agent loop is backend-agnostic, like the answer step.

Run it (free, needs Ollama): `uv run python evals/run_agent.py`.

## Run it

Requires [uv](https://docs.astral.sh/uv/) and git.

```bash
uv sync
uv run python -m docops.ingest          # fetch docs + build the index (~5 min on CPU)
uv run python evals/run_eval.py         # retrieval eval: free, no API key

# Answers, free and local (no key): install Ollama, then `ollama pull llama3.2`
echo "DOCOPS_BACKEND=ollama" >> .env
uv run uvicorn docops.api:app --reload  # open http://localhost:8000 for the web UI

# Or use a hosted model (Claude):
# set DOCOPS_BACKEND=claude, then `ant auth login` or set ANTHROPIC_API_KEY in .env
```

The web UI is a command-bar interface at `http://localhost:8000`: ask a question,
get the answer with clickable citations to the exact doc section, and expand the
retrieved sources with their scores. `Cmd/Ctrl+K` or `/` focuses the field.

> Note: by default the index runs in embedded (single-process) mode, so run either
> the eval or the server at a time, not both. Set `DOCOPS_QDRANT_URL` (or use Docker
> below) to run against a Qdrant server and lift that limit.

### With Docker

Qdrant runs as its own service, so the API and the eval can run at the same time
and the index survives restarts.

```bash
docker compose run --rm ingest   # one-off: fetch docs, embed, fill Qdrant
docker compose up app            # serve the API + UI at http://localhost:8000
```

Answers default to the local Ollama backend reached on the host (run `ollama serve`
+ `ollama pull llama3.2`); set `DOCOPS_BACKEND=claude` and `ANTHROPIC_API_KEY` for
the hosted backend.

```bash
curl -X POST localhost:8000/ask -H "content-type: application/json" \
     -d '{"question": "How do I return status 201 when an item is created?"}'
```

| Endpoint | What it does |
|---|---|
| `GET /health` | Liveness and config |
| `POST /search` | Retrieval only, no LLM call |
| `POST /ask` | Answer with citations, token usage and latency |
| `POST /agent` | Agent loop: searches docs, checks GitHub issues, escalates when unsure |
| `GET /metrics` | Aggregated latency, cost and refusal/escalation rates over recent requests |
| `GET /dashboard` | A page rendering `/metrics`: stat tiles, latency bars, recent requests |

Every `/ask` and `/agent` call is traced — latency, tokens and cost — to a JSONL
file and an in-memory ring buffer that `/dashboard` reads.

Tests and lint: `uv run pytest` and `uv run ruff check src tests evals`. CI runs
both on every push, builds the Docker image, and **gates on retrieval quality**:
the build fails if the default retriever's hit@5 drops below 0.90.

## Mobile app

`mobile/` is an Expo (SDK 58) client: ask a question, watch the answer stream in token by
token, tap a source to open the exact doc section, and rate the answer.

```bash
# 1. Serve the API so the phone can reach it (not just localhost)
uv run uvicorn docops.api:app --host 0.0.0.0

# 2. Run the app (Expo Go works: no native modules beyond the SDK's own)
cd mobile && npm install
EXPO_PUBLIC_API_URL=http://<your-computer-LAN-IP>:8000 npx expo start
```

The Android emulator reaches the host at `http://10.0.2.2:8000` (the default there). The
server URL can also be edited in the app under **Server**.

**Streaming.** `POST /ask/stream` returns server-sent events: `sources` (the retrieved
sections, sent immediately), many `delta` tokens, then `done` with the full answer and its
citations. Failures after the stream starts arrive as an `error` event, because the 200
status is already out. Both backends stream (Claude via the SDK's stream helper, Ollama
via `stream=True`); citations resolve at the end, when the whole answer is known. The app
reads the stream with `expo/fetch` and a small incremental SSE parser (`mobile/src/sse.ts`,
unit-tested for events split mid-line).

**Feedback becomes eval cases.** The app's Yes/No buttons call `POST /feedback`, which
appends to `data/feedback.jsonl`. Then:

```bash
uv run python evals/feedback_to_cases.py          # preview
uv run python evals/feedback_to_cases.py --apply   # append confident cases to questions.jsonl
```

| Feedback | Becomes |
|---|---|
| 👍 on a cited answer | answerable case, `expected_docs` = the pages it cited |
| 👍 on a "not in the docs" refusal | out-of-scope case (`should_refuse`) |
| 👎 (with the user's reason) | a review queue, `evals/results/feedback-review.jsonl`: we know the answer was wrong, not which page is right, so a human fills in `expected_docs` before it joins the suite |

Questions already in the suite are skipped, and the latest rating per question wins. This
is deliberately not automatic for thumbs-down: auto-adding a guess as ground truth would
quietly corrupt the eval.

The demo is [docs/demo.mp4](docs/demo.mp4): the Expo web build in a phone-sized browser, with the
local `llama3.2` backend. A 3B local model is unreliable at code examples (it sometimes invents
APIs), so the demo uses a conceptual question it answers correctly; the hosted Claude backend is
the better choice when code quality matters.
For a browser client, set `DOCOPS_CORS_ORIGINS=http://localhost:8090` (comma-separated origins; off by default).

## Project layout

```
src/docops/
  chunking.py        markdown → chunks with breadcrumbs and deep links
  ingest.py          fetch → chunk → embed → index
  retrieval.py       vector search
  answer.py          shared Answer shape, Claude backend, citation helpers, factory
  ollama_backend.py  free local backend with marker-based citations
  tools.py           agent tools: doc search, GitHub issues, human escalation
  agent.py           agent loop with a deterministic grounding guardrail
  feedback.py        thumbs up/down store + URL-to-doc mapping
  tracing.py         per-request latency/token/cost traces for the dashboard
  vectorstore.py     Qdrant client: embedded by default, server via DOCOPS_QDRANT_URL
  api.py             FastAPI app + web UI routes
  static/            the web UI + metrics dashboard
evals/
  questions.jsonl   121 answerable + 30 out-of-scope questions
  run_eval.py       retrieval and end-to-end metrics (--resume safe)
  agent_cases.jsonl 12 agent cases (docs, known bugs, out-of-scope)
  run_agent.py      agent metrics: grounding, tool use, escalation (--resume safe)
  feedback_to_cases.py  user feedback → new eval cases / review queue
  results/          saved runs (JSON)
tests/              unit and API tests (no network, no API key)
mobile/             Expo app: streaming answers, sources, feedback (node tests + tsc in CI)
```

## Roadmap

- [x] **Week 1:** ingestion, dense retrieval, cited answers, API, a web UI, two swappable backends (free local + hosted), eval set and both baselines
- [ ] **Week 1.5:** retrieval-score threshold so weak hits refuse (lifts the 0.60 refusal rate); run the Claude column of the e2e table
- [x] **Week 2:** hybrid search (BM25 + vectors), reranking, result de-duplication; before/after table (reranker measured and left off)
- [x] **Week 3:** agent with tools (search docs, search GitHub issues, hand off to a human) and code-governed guardrails — grounding, a cross-encoder escalation gate, and an eval scoring recall and false-escalation
- [x] **Week 4:** per-request tracing, a cost/latency dashboard, a Qdrant-server option, Docker + compose, and CI that gates on retrieval quality and builds the image
- [x] **Weeks 5–6:** Expo mobile client with streaming answers (`/ask/stream`), feedback that turns into new eval cases, CI for the app
- [x] [Demo video](docs/demo.mp4): a question streaming in, two cited sources, and a thumbs-up (recorded from the Expo web build in a phone-sized browser against the local llama3.2 backend; a real-device recording is still worth adding)
