"""Markdown-aware chunking with heading paths and contextual headers."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from atlas.common.text import split_sentences

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    url: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    url: str
    section: str
    text: str
    position: int
    metadata: dict = field(default_factory=dict)

    @property
    def embed_text(self) -> str:
        """Prefix chunks with where they came from. Cheap, and it measurably helps
        retrieval for short chunks that never repeat the document's subject."""
        head = f"{self.title} > {self.section}" if self.section else self.title
        return f"{head}\n{self.text}"


def _sections(text: str) -> list[tuple[str, str]]:
    path: list[str] = []
    current: list[str] = []
    out: list[tuple[str, str]] = []
    in_code = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else _HEADING_RE.match(line)
        if m:
            if "".join(current).strip():
                out.append((" > ".join(path), "\n".join(current).strip()))
            level = len(m.group(1))
            path = path[: level - 1] + [m.group(2).strip()]
            current = []
        else:
            current.append(line)
    if "".join(current).strip():
        out.append((" > ".join(path), "\n".join(current).strip()))
    return out


def _words(s: str) -> int:
    return len(s.split())


def chunk_document(doc: Document, max_words: int = 160, overlap_sentences: int = 1) -> list[Chunk]:
    chunks: list[Chunk] = []

    def emit(section: str, body: str) -> None:
        body = body.strip()
        if not body:
            return
        pos = len(chunks)
        cid = hashlib.sha1(f"{doc.doc_id}:{pos}:{body[:64]}".encode()).hexdigest()[:16]
        chunks.append(Chunk(cid, doc.doc_id, doc.title, doc.url, section, body, pos, dict(doc.metadata)))

    for section, body in _sections(doc.text):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        units: list[str] = []
        for p in paragraphs:
            units.extend([p] if _words(p) <= max_words else split_sentences(p))
        buf: list[str] = []
        for unit in units:
            if buf and _words(" ".join(buf + [unit])) > max_words:
                emit(section, "\n\n".join(buf))
                tail = split_sentences(buf[-1])[-overlap_sentences:] if overlap_sentences else []
                buf = [" ".join(tail)] if tail and _words(" ".join(tail)) < max_words // 2 else []
            buf.append(unit)
        if buf:
            emit(section, "\n\n".join(buf))
    return chunks
