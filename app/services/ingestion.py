"""Ingestion: raw curriculum text -> retrievable, embedded chunks.

Chunking rule: split on paragraph boundaries, pack up to `chunk_size_chars`,
then carry an overlap into the next chunk. The overlap exists so a definition
that straddles a boundary is not cut in half and lost to retrieval.
"""
from __future__ import annotations

from app.config import settings
from app.db.models import Document
from app.repositories.repos import DocumentRepo
from app.services.embeddings import get_embedder
from app.services.privacy import sanitise_untrusted


def chunk_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    size = size or settings.chunk_size_chars
    overlap = overlap or settings.chunk_overlap_chars

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buffer = ""

    for para in paragraphs:
        if len(buffer) + len(para) + 2 <= size:
            buffer = f"{buffer}\n\n{para}".strip()
            continue
        if buffer:
            chunks.append(buffer)
            buffer = buffer[-overlap:] if overlap else ""
        while len(para) > size:
            chunks.append(para[:size])
            para = para[size - overlap:]
        buffer = f"{buffer}\n\n{para}".strip() if buffer else para

    if buffer:
        chunks.append(buffer)
    return chunks


class IngestionService:
    def __init__(self, doc_repo: DocumentRepo) -> None:
        self.doc_repo = doc_repo
        self.embedder = get_embedder()

    def ingest_text(self, *, institution_id: str, title: str, subject: str, grade: int,
                    board: str, raw_text: str, source_type: str = "paste") -> tuple[Document, int, list[str]]:
        # Uploaded material is untrusted input. Clean it once, at the edge,
        # before it is ever stored or retrieved into a prompt.
        cleaned, flags = sanitise_untrusted(raw_text, max_chars=400_000)

        doc = self.doc_repo.create(
            institution_id=institution_id, title=title, subject=subject,
            grade=grade, board=board, source_type=source_type,
        )
        pieces = chunk_text(cleaned)
        vectors = self.embedder.embed_many(pieces)
        payload = [
            {"content": p, "embedding": v, "page_hint": f"chunk {i + 1}"}
            for i, (p, v) in enumerate(zip(pieces, vectors))
        ]
        count = self.doc_repo.add_chunks(doc, payload)
        return doc, count, flags
