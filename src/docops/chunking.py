"""Heading-aware markdown chunking for the FastAPI docs.

Each chunk keeps its heading path ("Body > Request body > Import Pydantic")
and a deep link to the section, so answers can cite the exact page anchor.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from pathlib import PurePosixPath

DOCS_BASE_URL = "https://fastapi.tiangolo.com"

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_ANCHOR_RE = re.compile(r"\s*\{\s*#([\w-]+)\s*\}\s*$")
_CODE_INCLUDE_RE = re.compile(r"^\{\*.*\*\}\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


@dataclass
class Chunk:
    doc_path: str  # e.g. "tutorial/body.md"
    title: str  # page title (first H1)
    heading_path: list[str]
    url: str
    text: str
    index: int = 0
    id: str = field(default="")

    def __post_init__(self) -> None:
        if not self.id:
            self.id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{self.doc_path}#{self.index}"))

    @property
    def breadcrumb(self) -> str:
        return " > ".join(self.heading_path)

    def embedding_text(self) -> str:
        """Text sent to the embedding model: breadcrumb gives the chunk its context."""
        return f"{self.breadcrumb}\n\n{self.text}"


def page_url(doc_path: str, anchor: str | None = None) -> str:
    """Map 'tutorial/body.md' -> https://fastapi.tiangolo.com/tutorial/body/."""
    p = PurePosixPath(doc_path)
    parts = list(p.parent.parts) if p.stem == "index" else [*p.parent.parts, p.stem]
    path = "/".join(parts)
    url = f"{DOCS_BASE_URL}/{path}/" if path else f"{DOCS_BASE_URL}/"
    return f"{url}#{anchor}" if anchor else url


def _split_heading(raw: str) -> tuple[str, str | None]:
    m = _ANCHOR_RE.search(raw)
    if m:
        return raw[: m.start()].strip(), m.group(1)
    return raw.strip(), None


def _sections(markdown: str) -> list[tuple[int, str, str | None, list[str]]]:
    """Split into (level, heading, anchor, body_lines), ignoring '#' inside code fences."""
    sections: list[tuple[int, str, str | None, list[str]]] = [(0, "", None, [])]
    in_fence = False
    for line in markdown.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        if not in_fence:
            m = _HEADING_RE.match(line)
            if m:
                heading, anchor = _split_heading(m.group(2))
                sections.append((len(m.group(1)), heading, anchor, []))
                continue
            if _CODE_INCLUDE_RE.match(line.strip()):
                # `{* ../../docs_src/x.py hl[3] *}` includes code from another file;
                # the raw directive is noise for retrieval.
                continue
        sections[-1][3].append(line)
    return sections


def _pack(paragraphs: list[str], max_chars: int) -> list[str]:
    out: list[str] = []
    buf = ""
    for para in paragraphs:
        if buf and len(buf) + len(para) + 2 > max_chars:
            out.append(buf)
            buf = para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    if buf:
        out.append(buf)
    return out


def _paragraphs(text: str) -> list[str]:
    """Split on blank lines, but never inside a code fence."""
    paras: list[str] = []
    cur: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        if not line.strip() and not in_fence:
            if cur:
                paras.append("\n".join(cur))
                cur = []
            continue
        cur.append(line)
    if cur:
        paras.append("\n".join(cur))
    return paras


def chunk_markdown(
    doc_path: str,
    markdown: str,
    max_chars: int = 1800,
    min_chars: int = 200,
) -> list[Chunk]:
    """Chunk one markdown page by headings; long sections are split by paragraph."""
    sections = _sections(markdown)
    title = next((h for lvl, h, _, _ in sections if lvl == 1), PurePosixPath(doc_path).stem)

    chunks: list[Chunk] = []
    stack: list[tuple[int, str]] = []  # (level, heading)
    pending = ""  # short section text carried into the next chunk
    pending_path: list[str] | None = None
    pending_anchor: str | None = None

    for level, heading, anchor, lines in sections:
        if level:
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
        path = [h for _, h in stack] or [title]
        body = "\n".join(lines).strip()
        if not body:
            continue

        if pending:
            body = f"{pending}\n\n{body}"
            path, anchor = pending_path or path, pending_anchor
            pending, pending_path, pending_anchor = "", None, None

        if len(body) < min_chars:
            pending, pending_path, pending_anchor = body, path, anchor
            continue

        for piece in _pack(_paragraphs(body), max_chars):
            chunks.append(
                Chunk(
                    doc_path=doc_path,
                    title=title,
                    heading_path=path,
                    url=page_url(doc_path, anchor),
                    text=piece,
                    index=len(chunks),
                )
            )

    if pending:
        if chunks:
            chunks[-1].text = f"{chunks[-1].text}\n\n{pending}"
        else:
            chunks.append(
                Chunk(
                    doc_path=doc_path,
                    title=title,
                    heading_path=pending_path or [title],
                    url=page_url(doc_path, pending_anchor),
                    text=pending,
                    index=0,
                )
            )
    return chunks
