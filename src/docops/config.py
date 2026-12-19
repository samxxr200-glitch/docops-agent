"""Settings, read from environment variables (and a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    # Source docs: FastAPI repo, pinned to a tag so evals are reproducible.
    docs_repo: str = os.getenv("DOCOPS_DOCS_REPO", "https://github.com/fastapi/fastapi.git")
    docs_ref: str = os.getenv("DOCOPS_DOCS_REF", "0.168.1")
    docs_subdir: str = "docs/en/docs"
    raw_dir: Path = ROOT / "data" / "raw"

    # Vector store. Embedded/local mode by default (no server, single-process).
    # Set DOCOPS_QDRANT_URL to point at a Qdrant server (Docker/production), which
    # also lets the eval and the API run at the same time.
    qdrant_path: Path = Path(os.getenv("DOCOPS_QDRANT_PATH", str(ROOT / "data" / "qdrant")))
    qdrant_url: str = os.getenv("DOCOPS_QDRANT_URL", "")
    collection: str = os.getenv("DOCOPS_COLLECTION", "fastapi_docs")
    embedding_model: str = os.getenv("DOCOPS_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    sparse_model: str = os.getenv("DOCOPS_SPARSE_MODEL", "Qdrant/bm25")
    rerank_model: str = os.getenv("DOCOPS_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
    model_cache: Path = ROOT / "data" / "models"

    # Retrieval.
    top_k: int = int(os.getenv("DOCOPS_TOP_K", "5"))
    # "hybrid" fuses dense + BM25 (keyword); "dense" is the week-1 baseline.
    retrieval_mode: str = os.getenv("DOCOPS_RETRIEVAL_MODE", "hybrid")
    # Reranking is off by default: the eval showed the cross-encoder lowered
    # hit@1 (0.80 -> 0.68) on this corpus. Kept behind a flag to re-measure.
    rerank: bool = os.getenv("DOCOPS_RERANK", "0") not in {"0", "false", "False"}
    dedup_by_page: bool = os.getenv("DOCOPS_DEDUP", "1") not in {"0", "false", "False"}
    # Candidates pulled before reranking / de-duplication trims to top_k.
    prefetch: int = int(os.getenv("DOCOPS_PREFETCH", "30"))
    # Agent escalation gate: the cross-encoder's relevance logit for the best
    # retrieved chunk. Below this, the docs don't cover the question, so the
    # agent escalates instead of answering (logits run ~+7 relevant, ~-11 not).
    escalate_threshold: float = float(os.getenv("DOCOPS_ESCALATE_THRESHOLD", "0"))

    # Generation backend: "claude" (paid, native citations) or "ollama" (free, local).
    backend: str = os.getenv("DOCOPS_BACKEND", "claude")
    claude_model: str = os.getenv("DOCOPS_CLAUDE_MODEL", "claude-opus-5-5")
    claude_effort: str = os.getenv("DOCOPS_CLAUDE_EFFORT", "medium")
    ollama_model: str = os.getenv("DOCOPS_OLLAMA_MODEL", "llama3.2")
    ollama_host: str = os.getenv("DOCOPS_OLLAMA_HOST", "http://localhost:11434")
    # Context must fit the system prompt + numbered sources + question (the 2048
    # default truncates them); num_predict caps a runaway generation.
    ollama_num_ctx: int = int(os.getenv("DOCOPS_OLLAMA_NUM_CTX", "4096"))
    ollama_num_predict: int = int(os.getenv("DOCOPS_OLLAMA_NUM_PREDICT", "640"))
    ollama_timeout_s: float = float(os.getenv("DOCOPS_OLLAMA_TIMEOUT_S", "180"))

    # Observability: every /ask and /agent call is appended here as one JSON line,
    # and the last `trace_buffer` are kept in memory for the /metrics dashboard.
    trace_path: Path = Path(os.getenv("DOCOPS_TRACE_PATH", str(ROOT / "data" / "traces.jsonl")))
    trace_buffer: int = int(os.getenv("DOCOPS_TRACE_BUFFER", "500"))

    # Browsers (the Expo web build) need CORS to call the API from another origin. Comma-separated
    # origins; empty (default) means no CORS headers, which native apps don't need.
    cors_origins: str = os.getenv("DOCOPS_CORS_ORIGINS", "")

    # User thumbs up/down, one JSON line each; turned into eval cases by evals/feedback_to_cases.py.
    feedback_path: Path = Path(os.getenv("DOCOPS_FEEDBACK_PATH", str(ROOT / "data" / "feedback.jsonl")))

    @property
    def docs_dir(self) -> Path:
        return self.raw_dir / "fastapi" / self.docs_subdir


settings = Settings()
