"""Data model.

Design notes worth defending in a review:

1. `institution_id` is on every tenant-owned table. Every query goes through a
   repository that injects it, so School A can never read School B's rows.
2. Students are stored as a pseudonym (`pseudo_id`) plus an encrypted-at-rest
   display name. Only `pseudo_id` is ever allowed near an LLM call.
3. Generated artefacts (LessonPlan, Quiz) record which prompt version produced
   them, so a bad prompt release can be traced to its output.
4. `ConceptMastery` is the join between "what we taught" and "what they learned".
   It is the table the whole feedback loop hangs off.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text, UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now, onupdate=_now)


# --------------------------------------------------------------------------
# Tenancy and identity
# --------------------------------------------------------------------------

class Institution(Base, TimestampMixin):
    __tablename__ = "institutions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(200))
    board: Mapped[str] = mapped_column(String(50), default="CBSE")

    teachers: Mapped[list[Teacher]] = relationship(back_populates="institution")


class Teacher(Base, TimestampMixin):
    __tablename__ = "teachers"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    institution_id: Mapped[str] = mapped_column(ForeignKey("institutions.id"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    email: Mapped[str] = mapped_column(String(200), unique=True)
    # "admin" | "teacher" | "viewer" -- drives RBAC dependencies in app/core/security.py
    role: Mapped[str] = mapped_column(String(20), default="teacher")
    api_key_hash: Mapped[str] = mapped_column(String(128), index=True)
    # Learned formatting preferences, built up from drafts the teacher accepts.
    style_profile: Mapped[dict] = mapped_column(JSON, default=dict)

    institution: Mapped[Institution] = relationship(back_populates="teachers")


class ClassSection(Base, TimestampMixin):
    __tablename__ = "class_sections"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    institution_id: Mapped[str] = mapped_column(ForeignKey("institutions.id"), index=True)
    teacher_id: Mapped[str] = mapped_column(ForeignKey("teachers.id"), index=True)
    grade: Mapped[int] = mapped_column(Integer)
    section: Mapped[str] = mapped_column(String(10), default="A")
    subject: Mapped[str] = mapped_column(String(80))
    language: Mapped[str] = mapped_column(String(40), default="English")


class Student(Base, TimestampMixin):
    """PII boundary.

    `pseudo_id` is a salted hash of (institution_id, roll_number). It is stable,
    so analytics work over time, but it is meaningless outside this deployment
    and is the only identifier that leaves the database layer.
    """
    __tablename__ = "students"
    __table_args__ = (UniqueConstraint("institution_id", "pseudo_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    institution_id: Mapped[str] = mapped_column(ForeignKey("institutions.id"), index=True)
    class_section_id: Mapped[str] = mapped_column(ForeignKey("class_sections.id"), index=True)
    pseudo_id: Mapped[str] = mapped_column(String(64), index=True)
    # Restricted column. Never selected by the generation or analytics services.
    display_name_enc: Mapped[str] = mapped_column(String(400), default="")


# --------------------------------------------------------------------------
# Curriculum grounding (RAG corpus)
# --------------------------------------------------------------------------

class Document(Base, TimestampMixin):
    """A syllabus extract, textbook chapter or teacher's own notes."""
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    institution_id: Mapped[str] = mapped_column(ForeignKey("institutions.id"), index=True)
    title: Mapped[str] = mapped_column(String(300))
    subject: Mapped[str] = mapped_column(String(80), index=True)
    grade: Mapped[int] = mapped_column(Integer, index=True)
    board: Mapped[str] = mapped_column(String(50), default="CBSE")
    source_type: Mapped[str] = mapped_column(String(40), default="paste")

    chunks: Mapped[list[DocChunk]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class DocChunk(Base):
    """One retrievable passage.

    `embedding` is a JSON float array here because SQLite has no vector type.
    On Postgres this column becomes `vector(512)` from pgvector and the
    similarity search moves from Python into an indexed SQL query. The
    repository interface stays identical.
    """
    __tablename__ = "doc_chunks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"), index=True)
    institution_id: Mapped[str] = mapped_column(String(36), index=True)
    subject: Mapped[str] = mapped_column(String(80), index=True)
    grade: Mapped[int] = mapped_column(Integer, index=True)
    ordinal: Mapped[int] = mapped_column(Integer)
    page_hint: Mapped[str] = mapped_column(String(40), default="")
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list] = mapped_column(JSON)

    document: Mapped[Document] = relationship(back_populates="chunks")


# --------------------------------------------------------------------------
# Generated artefacts
# --------------------------------------------------------------------------

class PromptVersion(Base, TimestampMixin):
    """Prompts are versioned data, not string literals buried in code.

    Lets you A/B a prompt change, attribute a bad output to a release, and roll
    back without a deploy.
    """
    __tablename__ = "prompt_versions"
    __table_args__ = (UniqueConstraint("name", "version"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(80), index=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    template: Mapped[str] = mapped_column(Text)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    notes: Mapped[str] = mapped_column(String(400), default="")


class LessonPlan(Base, TimestampMixin):
    __tablename__ = "lesson_plans"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    institution_id: Mapped[str] = mapped_column(ForeignKey("institutions.id"), index=True)
    teacher_id: Mapped[str] = mapped_column(ForeignKey("teachers.id"), index=True)
    class_section_id: Mapped[str | None] = mapped_column(
        ForeignKey("class_sections.id"), nullable=True
    )
    topic: Mapped[str] = mapped_column(String(300))
    grade: Mapped[int] = mapped_column(Integer)
    subject: Mapped[str] = mapped_column(String(80))
    duration_minutes: Mapped[int] = mapped_column(Integer, default=40)
    reading_level: Mapped[str] = mapped_column(String(20), default="standard")
    language: Mapped[str] = mapped_column(String(40), default="English")
    # Full structured plan: objectives, sections, activities, homework, citations.
    body: Mapped[dict] = mapped_column(JSON, default=dict)
    grounding_sources: Mapped[list] = mapped_column(JSON, default=list)
    prompt_version_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="draft")
    origin: Mapped[str] = mapped_column(String(30), default="manual")  # or "remediation"


class Quiz(Base, TimestampMixin):
    __tablename__ = "quizzes"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    institution_id: Mapped[str] = mapped_column(ForeignKey("institutions.id"), index=True)
    teacher_id: Mapped[str] = mapped_column(ForeignKey("teachers.id"), index=True)
    class_section_id: Mapped[str | None] = mapped_column(
        ForeignKey("class_sections.id"), nullable=True
    )
    lesson_plan_id: Mapped[str | None] = mapped_column(
        ForeignKey("lesson_plans.id"), nullable=True
    )
    title: Mapped[str] = mapped_column(String(300))
    grade: Mapped[int] = mapped_column(Integer)
    subject: Mapped[str] = mapped_column(String(80))
    prompt_version_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    critic_report: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(20), default="draft")

    questions: Mapped[list[Question]] = relationship(
        back_populates="quiz", cascade="all, delete-orphan", order_by="Question.ordinal"
    )


class Question(Base):
    __tablename__ = "questions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    quiz_id: Mapped[str] = mapped_column(ForeignKey("quizzes.id"), index=True)
    ordinal: Mapped[int] = mapped_column(Integer)
    stem: Mapped[str] = mapped_column(Text)
    qtype: Mapped[str] = mapped_column(String(20), default="mcq")
    difficulty: Mapped[str] = mapped_column(String(20), default="medium")
    # Remember | Understand | Apply | Analyse | Evaluate | Create
    bloom_level: Mapped[str] = mapped_column(String(20), default="Understand")
    concept: Mapped[str] = mapped_column(String(160), index=True)
    marks: Mapped[int] = mapped_column(Integer, default=1)
    explanation: Mapped[str] = mapped_column(Text, default="")
    source_ref: Mapped[str] = mapped_column(String(200), default="")

    quiz: Mapped[Quiz] = relationship(back_populates="questions")
    options: Mapped[list[Option]] = relationship(
        back_populates="question", cascade="all, delete-orphan", order_by="Option.ordinal"
    )


class Option(Base):
    __tablename__ = "options"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    question_id: Mapped[str] = mapped_column(ForeignKey("questions.id"), index=True)
    ordinal: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    is_correct: Mapped[bool] = mapped_column(Boolean, default=False)
    # Why a wrong option is tempting -- tells the teacher what misconception it catches.
    distractor_rationale: Mapped[str] = mapped_column(String(400), default="")

    question: Mapped[Question] = relationship(back_populates="options")


# --------------------------------------------------------------------------
# The feedback loop
# --------------------------------------------------------------------------

class QuizAttempt(Base):
    """One student's answer to one question. Keyed by pseudonym only."""
    __tablename__ = "quiz_attempts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    institution_id: Mapped[str] = mapped_column(String(36), index=True)
    quiz_id: Mapped[str] = mapped_column(ForeignKey("quizzes.id"), index=True)
    question_id: Mapped[str] = mapped_column(ForeignKey("questions.id"), index=True)
    student_pseudo_id: Mapped[str] = mapped_column(String(64), index=True)
    is_correct: Mapped[bool] = mapped_column(Boolean)
    recorded_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class ConceptMastery(Base):
    """Rolled-up class performance per concept. Drives the gap dashboard and
    triggers remedial lesson generation."""
    __tablename__ = "concept_mastery"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    institution_id: Mapped[str] = mapped_column(String(36), index=True)
    class_section_id: Mapped[str] = mapped_column(String(36), index=True)
    concept: Mapped[str] = mapped_column(String(160), index=True)
    mastery_pct: Mapped[float] = mapped_column(Float)
    students_assessed: Mapped[int] = mapped_column(Integer)
    students_struggling: Mapped[int] = mapped_column(Integer)
    computed_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class AuditLog(Base):
    """Append-only. Who did what, to what, when."""
    __tablename__ = "audit_log"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    institution_id: Mapped[str] = mapped_column(String(36), index=True)
    actor_id: Mapped[str] = mapped_column(String(36), index=True)
    action: Mapped[str] = mapped_column(String(60))
    resource_type: Mapped[str] = mapped_column(String(60))
    resource_id: Mapped[str] = mapped_column(String(36), default="")
    detail: Mapped[dict] = mapped_column(JSON, default=dict)
    at: Mapped[datetime] = mapped_column(DateTime, default=_now)
