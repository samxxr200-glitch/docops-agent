"""One place that decides how to connect to Qdrant.

Embedded mode (`path=`) keeps the local `uv run` flow dependency-free: the index
lives in a folder and one process holds it at a time. Setting DOCOPS_QDRANT_URL
switches to a Qdrant server, so the API and the eval can run at once and the
store survives a container restart.
"""

from __future__ import annotations

from qdrant_client import QdrantClient

from docops.config import Settings, settings


def make_client(cfg: Settings = settings) -> QdrantClient:
    if cfg.qdrant_url:
        return QdrantClient(url=cfg.qdrant_url)
    return QdrantClient(path=str(cfg.qdrant_path))
