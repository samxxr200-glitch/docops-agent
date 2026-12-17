"""Ingestion pipeline: fetch docs -> chunk -> embed -> upsert into Qdrant.

Usage:
    uv run python -m docops.ingest            # fetch (if needed) and index
    uv run python -m docops.ingest --refetch  # re-download the docs first
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from docops.chunking import Chunk, chunk_markdown
from docops.config import Settings, settings

BATCH = 64

# Release notes, contributor/community pages and doc-site banners are noise
# for "how do I..." questions.
SKIP_PAGES = {
    "release-notes.md",
    "contributing.md",
    "management.md",
    "management-tasks.md",
    "_llm-test.md",
    "agent-banner.md",
    "translation-banner.md",
    "translations.md",
    "fastapi-people.md",
    "external-links.md",
    "newsletter.md",
    "help-fastapi.md",
}


def fetch_docs(cfg: Settings, refetch: bool = False) -> Path:
    """Sparse, shallow clone of only the English docs folder at a pinned tag."""
    repo_dir = cfg.raw_dir / "fastapi"
    if refetch and repo_dir.exists():
        shutil.rmtree(repo_dir)
    if cfg.docs_dir.exists():
        return cfg.docs_dir

    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    git = ["git", "-c", "core.longpaths=true"]
    subprocess.run(
        [
            *git,
            "clone",
            "--depth",
            "1",
            "--branch",
            cfg.docs_ref,
            "--filter=blob:none",
            "--sparse",
            cfg.docs_repo,
            str(repo_dir),
        ],
        check=True,
    )
    subprocess.run([*git, "-C", str(repo_dir), "sparse-checkout", "set", cfg.docs_subdir], check=True)
    return cfg.docs_dir


def load_chunks(docs_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for md in sorted(docs_dir.rglob("*.md")):
        rel = md.relative_to(docs_dir).as_posix()
        if rel in SKIP_PAGES:
            continue
        chunks.extend(chunk_markdown(rel, md.read_text(encoding="utf-8")))
    return chunks


def build_index(cfg: Settings, chunks: list[Chunk]) -> None:
    embedder = TextEmbedding(cfg.embedding_model, cache_dir=str(cfg.model_cache))
    client = QdrantClient(path=str(cfg.qdrant_path))
    try:
        dim = len(next(iter(embedder.embed(["probe"]))))
        if client.collection_exists(cfg.collection):
            client.delete_collection(cfg.collection)
        client.create_collection(
            cfg.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        for start in range(0, len(chunks), BATCH):
            batch = chunks[start : start + BATCH]
            vectors = embedder.embed([c.embedding_text() for c in batch])
            client.upsert(
                cfg.collection,
                points=[
                    models.PointStruct(
                        id=c.id,
                        vector=v.tolist(),
                        payload={
                            "doc_path": c.doc_path,
                            "title": c.title,
                            "breadcrumb": c.breadcrumb,
                            "url": c.url,
                            "text": c.text,
                        },
                    )
                    for c, v in zip(batch, vectors, strict=True)
                ],
            )
            print(f"  indexed {min(start + BATCH, len(chunks))}/{len(chunks)}")
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refetch", action="store_true", help="re-download the docs")
    args = parser.parse_args()

    t0 = time.perf_counter()
    docs_dir = fetch_docs(settings, refetch=args.refetch)
    chunks = load_chunks(docs_dir)
    pages = len({c.doc_path for c in chunks})
    print(f"{pages} pages -> {len(chunks)} chunks (docs ref {settings.docs_ref})")
    build_index(settings, chunks)
    print(f"done in {time.perf_counter() - t0:.1f}s -> {settings.qdrant_path}")


if __name__ == "__main__":
    main()
