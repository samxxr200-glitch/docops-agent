"""Dense retrieval over the indexed docs (week 1 baseline: embeddings only)."""

from __future__ import annotations

from dataclasses import dataclass

from fastembed import TextEmbedding
from qdrant_client import QdrantClient

from docops.config import Settings, settings


@dataclass
class Hit:
    score: float
    doc_path: str
    title: str
    breadcrumb: str
    url: str
    text: str


class Retriever:
    def __init__(self, cfg: Settings = settings) -> None:
        self.cfg = cfg
        self.embedder = TextEmbedding(cfg.embedding_model, cache_dir=str(cfg.model_cache))
        self.client = QdrantClient(path=str(cfg.qdrant_path))
        if not self.client.collection_exists(cfg.collection):
            raise RuntimeError(f"Collection '{cfg.collection}' not found. Run: uv run python -m docops.ingest")

    def search(self, query: str, k: int | None = None) -> list[Hit]:
        # query_embed applies the model's query prefix (bge models expect one).
        vector = next(iter(self.embedder.query_embed(query))).tolist()
        result = self.client.query_points(
            self.cfg.collection, query=vector, limit=k or self.cfg.top_k, with_payload=True
        )
        return [Hit(score=p.score, **(p.payload or {})) for p in result.points]

    def close(self) -> None:
        self.client.close()
