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

    # Vector store (Qdrant in embedded/local mode: no server needed in week 1).
    qdrant_path: Path = Path(os.getenv("DOCOPS_QDRANT_PATH", str(ROOT / "data" / "qdrant")))
    collection: str = os.getenv("DOCOPS_COLLECTION", "fastapi_docs")
    embedding_model: str = os.getenv("DOCOPS_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    model_cache: Path = ROOT / "data" / "models"

    # Retrieval.
    top_k: int = int(os.getenv("DOCOPS_TOP_K", "5"))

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
    ollama_timeout_s: float = float(os.getenv("DOCOPS_OLLAMA_TIMEOUT_S", "120"))

    @property
    def docs_dir(self) -> Path:
        return self.raw_dir / "fastapi" / self.docs_subdir


settings = Settings()
