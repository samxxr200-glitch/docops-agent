"""Retrieval over the indexed docs.

Pipeline (each stage optional, set in config or per call):
  1. candidates  — dense vectors, BM25 keyword, or both fused with RRF
  2. rerank      — a cross-encoder reorders the candidates by the actual query
  3. dedup       — keep the best chunk per page, so results span more pages
  4. top_k       — trim

`dense` mode with rerank and dedup off reproduces the week-1 baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import models

from docops.config import Settings, settings
from docops.vectorstore import make_client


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
        self.dense = TextEmbedding(cfg.embedding_model, cache_dir=str(cfg.model_cache))
        self.client = make_client(cfg)
        if not self.client.collection_exists(cfg.collection):
            raise RuntimeError(f"Collection '{cfg.collection}' not found. Run: uv run python -m docops.ingest")
        # Sparse + reranker are loaded lazily so a dense-only run stays light.
        self._sparse: SparseTextEmbedding | None = None
        self._reranker: TextCrossEncoder | None = None

    @property
    def sparse(self) -> SparseTextEmbedding:
        if self._sparse is None:
            self._sparse = SparseTextEmbedding(self.cfg.sparse_model, cache_dir=str(self.cfg.model_cache))
        return self._sparse

    @property
    def reranker(self) -> TextCrossEncoder:
        if self._reranker is None:
            self._reranker = TextCrossEncoder(self.cfg.rerank_model, cache_dir=str(self.cfg.model_cache))
        return self._reranker

    def _candidates(self, query: str, mode: str, limit: int) -> list:
        dense_vec = next(iter(self.dense.query_embed(query))).tolist()
        if mode == "dense":
            return self.client.query_points(
                self.cfg.collection, query=dense_vec, using="dense", limit=limit, with_payload=True
            ).points
        if mode == "sparse":
            sv = next(iter(self.sparse.query_embed(query)))
            return self.client.query_points(
                self.cfg.collection,
                query=models.SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist()),
                using="bm25",
                limit=limit,
                with_payload=True,
            ).points
        if mode == "hybrid":
            sv = next(iter(self.sparse.query_embed(query)))
            return self.client.query_points(
                self.cfg.collection,
                prefetch=[
                    models.Prefetch(query=dense_vec, using="dense", limit=limit),
                    models.Prefetch(
                        query=models.SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist()),
                        using="bm25",
                        limit=limit,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
            ).points
        raise ValueError(f"Unknown retrieval mode: {mode!r}")

    def search(
        self,
        query: str,
        k: int | None = None,
        *,
        mode: str | None = None,
        rerank: bool | None = None,
        dedup: bool | None = None,
    ) -> list[Hit]:
        k = k or self.cfg.top_k
        mode = mode or self.cfg.retrieval_mode
        rerank = self.cfg.rerank if rerank is None else rerank
        dedup = self.cfg.dedup_by_page if dedup is None else dedup

        points = self._candidates(query, mode, self.cfg.prefetch)
        hits = [Hit(score=p.score, **(p.payload or {})) for p in points]

        if rerank and hits:
            scores = list(self.reranker.rerank(query, [h.text for h in hits]))
            for h, s in zip(hits, scores, strict=True):
                h.score = float(s)
            hits.sort(key=lambda h: h.score, reverse=True)

        if dedup:
            seen: set[str] = set()
            deduped = []
            for h in hits:
                if h.doc_path in seen:
                    continue
                seen.add(h.doc_path)
                deduped.append(h)
            hits = deduped

        return hits[:k]

    def relevance(self, query: str, texts: list[str]) -> list[float]:
        """Cross-encoder relevance logits for query vs each text (higher = more relevant)."""
        if not texts:
            return []
        return [float(s) for s in self.reranker.rerank(query, texts)]

    def close(self) -> None:
        self.client.close()
