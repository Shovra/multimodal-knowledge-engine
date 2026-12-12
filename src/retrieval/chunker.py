from __future__ import annotations

import re
import uuid
from typing import Literal

from pydantic import BaseModel, Field

from src.ingestion.models import ParsedDocument

ChunkType = Literal["text", "table"]


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    chunk_type: ChunkType
    section_title: str = ""
    doc_context: str = ""
    page_numbers: list[int] = Field(default_factory=list)
    text: str


def make_chunk_id(doc_id: str, strategy: str, index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{strategy}:{index}"))


def extract_doc_context(doc: ParsedDocument, max_chars: int = 600) -> str:
    cleaned = re.sub(r"<!--.*?-->", " ", doc.markdown)
    title = doc.doc_id
    for line in cleaned.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            candidate = stripped.lstrip("#").strip()
            if candidate and candidate.lower() != "abstract":
                title = candidate
                break

    abstract_match = re.search(
        r"(?im)^(?:#{1,6}\s*)?abstract\s*$([\s\S]*?)(?=^#{1,6}\s+|\Z)",
        cleaned,
    )
    body = abstract_match.group(1) if abstract_match else cleaned
    prose_lines = [
        ln.strip()
        for ln in body.splitlines()
        if ln.strip()
        and not ln.lstrip().startswith("|")
        and not ln.lstrip().startswith("#")
    ]
    prose = re.sub(r"\s+", " ", " ".join(prose_lines)).strip()
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", prose)
        if len(s.strip()) >= 15
    ]
    lead = " ".join(sentences[:4])
    combined = f"Document: {title}. {lead}".strip()
    return combined[:max_chars].strip()


def naive_chunk_document(
    doc: ParsedDocument,
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[Chunk]:
    text = doc.markdown.strip()
    if not text:
        return []

    chunks: list[Chunk] = []
    step = max(chunk_size - overlap, 1)
    for idx, start in enumerate(range(0, len(text), step)):
        segment = text[start : start + chunk_size].strip()
        if not segment:
            continue
        chunks.append(
            Chunk(
                chunk_id=make_chunk_id(doc.doc_id, "naive", idx),
                doc_id=doc.doc_id,
                chunk_type="text",
                text=segment,
            )
        )
    return chunks


def _strip_markdown_tables(text: str) -> str:
    lines = [
        line
        for line in text.splitlines()
        if not line.lstrip().startswith("|")
    ]
    return "\n".join(lines).strip()


def _split_section(heading: str, body: str, max_chars: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", body) if p.strip()]
    grouped: list[str] = []
    current = heading

    for para in paragraphs:
        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current and current != heading:
                grouped.append(current)
            prefix = f"{heading}\n\n" if heading else ""
            current = f"{prefix}{para}"[:max_chars]

    if current and current != heading:
        grouped.append(current)
    return grouped


def structure_aware_chunk_document(
    doc: ParsedDocument,
    max_chars: int = 1100,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    doc_context = extract_doc_context(doc)
    idx = 0

    sections = re.split(r"(?m)(?=^#{1,6}\s+)", doc.markdown)
    for raw_section in sections:
        cleaned = raw_section.strip()
        if not cleaned:
            continue

        lines = cleaned.splitlines()
        if lines[0].startswith("#"):
            heading = lines[0].lstrip("#").strip()
            body = "\n".join(lines[1:])
        else:
            heading = "Document Overview"
            body = cleaned

        prose = _strip_markdown_tables(body) if doc.tables else body
        for piece in _split_section(heading, prose, max_chars=max_chars):
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(doc.doc_id, "structured", idx),
                    doc_id=doc.doc_id,
                    chunk_type="text",
                    section_title=heading,
                    doc_context=doc_context,
                    text=piece,
                )
            )
            idx += 1

    for table in doc.tables:
        table_text = (
            f"Document: {doc.doc_id} | Table: {table.table_id} | "
            f"Pages: {table.page_numbers}\n{table.markdown}"
        )
        chunks.append(
            Chunk(
                chunk_id=make_chunk_id(doc.doc_id, "structured", idx),
                doc_id=doc.doc_id,
                chunk_type="table",
                section_title=table.table_id,
                doc_context=doc_context,
                page_numbers=table.page_numbers,
                text=table_text,
            )
        )
        idx += 1

    return chunks
