"""Retrieval: pick the few passages worth spending tokens on, and fence them.

Returns both the prompt-ready context string and a structured citation list, so
the UI can show the teacher exactly which pages the plan was built from. Grounded
output that cannot be traced back is only half useful -- teachers check.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.config import settings
from app.repositories.repos import DocumentRepo
from app.services.embeddings import get_embedder
from app.services.privacy import wrap_untrusted


@dataclass
class GroundedContext:
    text: str
    citations: list[dict]
    hit_count: int

    @property
    def is_grounded(self) -> bool:
        return self.hit_count > 0


NO_CONTEXT_NOTE = (
    "<SOURCE>\nNo curriculum material has been uploaded for this subject and grade. "
    "Write from standard board syllabus knowledge, keep it conservative, and list "
    "anything you are unsure about under coverage_gaps.\n</SOURCE>"
)


class RetrievalService:
    def __init__(self, doc_repo: DocumentRepo) -> None:
        self.doc_repo = doc_repo
        self.embedder = get_embedder()

    def build_context(self, *, institution_id: str, query: str, subject: str | None = None,
                      grade: int | None = None, top_k: int | None = None) -> GroundedContext:
        top_k = top_k or settings.retrieval_top_k
        query_vec = self.embedder.embed(query)
        hits = self.doc_repo.search(
            institution_id=institution_id, query_vec=query_vec,
            subject=subject, grade=grade, top_k=top_k,
        )
        if not hits:
            return GroundedContext(text=NO_CONTEXT_NOTE, citations=[], hit_count=0)

        blocks, citations = [], []
        for chunk, score in hits:
            ref = f"{chunk.document.title} · {chunk.page_hint}"
            blocks.append(wrap_untrusted(f"[{ref}]\n{chunk.content}", label="SOURCE"))
            citations.append({
                "document_id": chunk.document_id,
                "document_title": chunk.document.title,
                "page_hint": chunk.page_hint,
                "similarity": round(score, 3),
                "ref": ref,
            })
        return GroundedContext(text="\n\n".join(blocks), citations=citations, hit_count=len(hits))
