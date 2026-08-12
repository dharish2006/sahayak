"""Repository layer.

Services never write SQL and never touch a Session directly. Every method here
takes the tenant id first, so the filter cannot be forgotten. This is also the
seam that makes services unit-testable with a fake repository.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.db.models import (
    AuditLog, ClassSection, ConceptMastery, DocChunk, Document, LessonPlan,
    Option, PromptVersion, Question, Quiz, QuizAttempt, Student, Teacher,
)
from app.services.embeddings import cosine


class BaseRepo:
    def __init__(self, db: Session) -> None:
        self.db = db


class DocumentRepo(BaseRepo):
    def create(self, *, institution_id: str, title: str, subject: str, grade: int,
               board: str, source_type: str) -> Document:
        doc = Document(
            institution_id=institution_id, title=title, subject=subject,
            grade=grade, board=board, source_type=source_type,
        )
        self.db.add(doc)
        self.db.flush()
        return doc

    def add_chunks(self, doc: Document, chunks: list[dict]) -> int:
        for i, c in enumerate(chunks):
            self.db.add(DocChunk(
                document_id=doc.id, institution_id=doc.institution_id,
                subject=doc.subject, grade=doc.grade, ordinal=i,
                page_hint=c.get("page_hint", ""), content=c["content"],
                embedding=c["embedding"],
            ))
        self.db.flush()
        return len(chunks)

    def list_for_tenant(self, institution_id: str) -> list[Document]:
        return list(self.db.scalars(
            select(Document).where(Document.institution_id == institution_id)
            .order_by(Document.created_at.desc())
        ))

    def search(self, *, institution_id: str, query_vec: list[float], subject: str | None,
               grade: int | None, top_k: int) -> list[tuple[DocChunk, float]]:
        """Hybrid search: hard metadata filters first, then vector similarity.

        The filter is not an optimisation, it is a correctness requirement --
        pure semantic search happily pulls Grade 11 material into a Grade 9 lesson.

        On Postgres the ORDER BY moves into SQL via pgvector's `<=>` operator;
        the signature of this method does not change.
        """
        stmt = select(DocChunk).where(DocChunk.institution_id == institution_id)
        if subject:
            stmt = stmt.where(DocChunk.subject == subject)
        if grade is not None:
            stmt = stmt.where(DocChunk.grade == grade)
        candidates = list(self.db.scalars(stmt))
        scored = [(c, cosine(query_vec, c.embedding)) for c in candidates]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [pair for pair in scored[:top_k] if pair[1] > 0.01]


class LessonRepo(BaseRepo):
    def create(self, **kwargs) -> LessonPlan:
        plan = LessonPlan(**kwargs)
        self.db.add(plan)
        self.db.flush()
        return plan

    def get(self, institution_id: str, lesson_id: str) -> LessonPlan | None:
        return self.db.scalar(
            select(LessonPlan).where(
                LessonPlan.id == lesson_id, LessonPlan.institution_id == institution_id
            )
        )

    def list_for_teacher(self, institution_id: str, teacher_id: str, limit: int = 25):
        return list(self.db.scalars(
            select(LessonPlan)
            .where(LessonPlan.institution_id == institution_id,
                   LessonPlan.teacher_id == teacher_id)
            .order_by(LessonPlan.created_at.desc()).limit(limit)
        ))


class QuizRepo(BaseRepo):
    def create_with_questions(self, *, quiz_kwargs: dict, questions: list[dict]) -> Quiz:
        quiz = Quiz(**quiz_kwargs)
        self.db.add(quiz)
        self.db.flush()
        for i, q in enumerate(questions):
            question = Question(
                quiz_id=quiz.id, ordinal=i, stem=q["stem"], qtype=q.get("qtype", "mcq"),
                difficulty=q.get("difficulty", "medium"),
                bloom_level=q.get("bloom_level", "Understand"),
                concept=q.get("concept", "")[:160], marks=int(q.get("marks", 1)),
                explanation=q.get("explanation", ""), source_ref=q.get("source_ref", "")[:200],
            )
            self.db.add(question)
            self.db.flush()
            for j, opt in enumerate(q.get("options", [])):
                self.db.add(Option(
                    question_id=question.id, ordinal=j, text=opt["text"],
                    is_correct=bool(opt.get("is_correct")),
                    distractor_rationale=opt.get("distractor_rationale", "")[:400],
                ))
        self.db.flush()
        return quiz

    def get(self, institution_id: str, quiz_id: str) -> Quiz | None:
        return self.db.scalar(
            select(Quiz)
            .options(selectinload(Quiz.questions).selectinload(Question.options))
            .where(Quiz.id == quiz_id, Quiz.institution_id == institution_id)
        )

    def list_for_teacher(self, institution_id: str, teacher_id: str, limit: int = 25):
        return list(self.db.scalars(
            select(Quiz).where(Quiz.institution_id == institution_id,
                               Quiz.teacher_id == teacher_id)
            .order_by(Quiz.created_at.desc()).limit(limit)
        ))


class AnalyticsRepo(BaseRepo):
    def record_attempts(self, institution_id: str, quiz_id: str, rows: list[dict]) -> int:
        for row in rows:
            self.db.add(QuizAttempt(
                institution_id=institution_id, quiz_id=quiz_id,
                question_id=row["question_id"],
                student_pseudo_id=row["student_pseudo_id"],
                is_correct=bool(row["is_correct"]),
            ))
        self.db.flush()
        return len(rows)

    def concept_scores(self, institution_id: str, quiz_id: str) -> dict[str, dict]:
        """Correct-answer rate per concept, plus how many students are below 50%."""
        rows = self.db.execute(
            select(Question.concept, QuizAttempt.student_pseudo_id, QuizAttempt.is_correct)
            .join(Question, Question.id == QuizAttempt.question_id)
            .where(QuizAttempt.quiz_id == quiz_id,
                   QuizAttempt.institution_id == institution_id)
        ).all()

        per_concept: dict[str, list[bool]] = defaultdict(list)
        per_student: dict[tuple[str, str], list[bool]] = defaultdict(list)
        for concept, pseudo, correct in rows:
            per_concept[concept].append(correct)
            per_student[(concept, pseudo)].append(correct)

        struggling: dict[str, int] = defaultdict(int)
        assessed: dict[str, set] = defaultdict(set)
        for (concept, pseudo), results in per_student.items():
            assessed[concept].add(pseudo)
            if sum(results) / len(results) < 0.5:
                struggling[concept] += 1

        return {
            concept: {
                "mastery_pct": round(100 * sum(vals) / len(vals), 1),
                "students_assessed": len(assessed[concept]),
                "students_struggling": struggling[concept],
            }
            for concept, vals in per_concept.items()
        }

    def upsert_mastery(self, institution_id: str, class_section_id: str,
                       scores: dict[str, dict]) -> list[ConceptMastery]:
        created = []
        for concept, s in scores.items():
            row = ConceptMastery(
                institution_id=institution_id, class_section_id=class_section_id,
                concept=concept, mastery_pct=s["mastery_pct"],
                students_assessed=s["students_assessed"],
                students_struggling=s["students_struggling"],
                computed_at=datetime.now(timezone.utc),
            )
            self.db.add(row)
            created.append(row)
        self.db.flush()
        return created

    def latest_mastery(self, institution_id: str, class_section_id: str) -> list[ConceptMastery]:
        subq = (
            select(ConceptMastery.concept,
                   func.max(ConceptMastery.computed_at).label("latest"))
            .where(ConceptMastery.institution_id == institution_id,
                   ConceptMastery.class_section_id == class_section_id)
            .group_by(ConceptMastery.concept).subquery()
        )
        rows = self.db.scalars(
            select(ConceptMastery).join(
                subq,
                (ConceptMastery.concept == subq.c.concept)
                & (ConceptMastery.computed_at == subq.c.latest),
            ).where(ConceptMastery.institution_id == institution_id,
                    ConceptMastery.class_section_id == class_section_id)
        )
        return sorted(rows, key=lambda r: r.mastery_pct)


class StudentRepo(BaseRepo):
    def get_or_create(self, *, institution_id: str, class_section_id: str,
                      pseudo_id: str) -> Student:
        existing = self.db.scalar(
            select(Student).where(Student.institution_id == institution_id,
                                  Student.pseudo_id == pseudo_id)
        )
        if existing:
            return existing
        student = Student(institution_id=institution_id,
                          class_section_id=class_section_id, pseudo_id=pseudo_id)
        self.db.add(student)
        self.db.flush()
        return student


class PromptRepo(BaseRepo):
    def active(self, name: str) -> PromptVersion | None:
        return self.db.scalar(
            select(PromptVersion)
            .where(PromptVersion.name == name, PromptVersion.is_active.is_(True))
            .order_by(PromptVersion.version.desc())
        )

    def upsert(self, name: str, template: str, version: int = 1, notes: str = "") -> PromptVersion:
        existing = self.db.scalar(
            select(PromptVersion).where(PromptVersion.name == name,
                                        PromptVersion.version == version)
        )
        if existing:
            existing.template = template
            self.db.flush()
            return existing
        pv = PromptVersion(name=name, version=version, template=template, notes=notes)
        self.db.add(pv)
        self.db.flush()
        return pv


class AuditRepo(BaseRepo):
    def log(self, *, institution_id: str, actor_id: str, action: str,
            resource_type: str, resource_id: str = "", detail: dict | None = None) -> None:
        self.db.add(AuditLog(
            institution_id=institution_id, actor_id=actor_id, action=action,
            resource_type=resource_type, resource_id=resource_id, detail=detail or {},
        ))
        self.db.flush()


class ClassRepo(BaseRepo):
    def get(self, institution_id: str, class_id: str) -> ClassSection | None:
        return self.db.scalar(
            select(ClassSection).where(ClassSection.id == class_id,
                                       ClassSection.institution_id == institution_id)
        )

    def list_for_teacher(self, institution_id: str, teacher_id: str) -> list[ClassSection]:
        return list(self.db.scalars(
            select(ClassSection).where(ClassSection.institution_id == institution_id,
                                       ClassSection.teacher_id == teacher_id)
        ))
