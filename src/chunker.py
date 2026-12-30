"""Deterministic section-aware chunker preserving source metadata."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re

HEADING_RE = re.compile(r"^#{1,3}\s+(.*)$")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    section: str
    page: int
    text: str


def _make_id(doc_id: str, index: int, text: str) -> str:
    digest = hashlib.sha256(f"{doc_id}:{index}:{text[:80]}".encode("utf-8")).hexdigest()[:16]
    return f"{doc_id}_{index}_{digest}"


def chunk_markdown(
    doc_id: str,
    source: str,
    content: str,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
) -> list[Chunk]:
    """Split markdown text into overlapping chunks tagged with heading and page estimate."""
    lines = content.splitlines()
    sections: list[tuple[str, str]] = []
    current_section = "Overview"
    buf: list[str] = []

    for line in lines:
        m = HEADING_RE.match(line.strip())
        if m:
            if buf and "\n".join(buf).strip():
                sections.append((current_section, "\n".join(buf).strip()))
            current_section = m.group(1).strip()
            buf = []
        else:
            buf.append(line)
    if buf and "\n".join(buf).strip():
        sections.append((current_section, "\n".join(buf).strip()))

    chunks: list[Chunk] = []
    step = max(chunk_size - chunk_overlap, 1)
    idx = 0
    char_cursor = 0

    for section_name, body in sections:
        if len(body) <= chunk_size:
            page = (char_cursor // 1800) + 1
            text = f"[{section_name}] {body}"
            chunks.append(
                Chunk(
                    chunk_id=_make_id(doc_id, idx, text),
                    doc_id=doc_id,
                    source=source,
                    section=section_name,
                    page=page,
                    text=text,
                )
            )
            idx += 1
            char_cursor += len(body)
        else:
            start = 0
            while start < len(body):
                slice_text = body[start : start + chunk_size].strip()
                if slice_text:
                    page = ((char_cursor + start) // 1800) + 1
                    text = f"[{section_name}] {slice_text}"
                    chunks.append(
                        Chunk(
                            chunk_id=_make_id(doc_id, idx, text),
                            doc_id=doc_id,
                            source=source,
                            section=section_name,
                            page=page,
                            text=text,
                        )
                    )
                    idx += 1
                start += step
            char_cursor += len(body)

    return chunks
