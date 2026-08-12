"""API contracts.

Validation lives at the edge: a bad grade or a 500-question request is rejected
before it costs a token. Response models keep internal columns out of the wire
format -- note that no student-facing field ever appears here.
"""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class DocumentIn(BaseModel):
    title: str = Field(min_length=2, max_length=300)
    subject: str = Field(min_length=2, max_length=80)
    grade: int = Field(ge=1, le=12)
    board: str = "CBSE"
    text: str = Field(min_length=50, description="Pasted syllabus or chapter text")


class DocumentOut(BaseModel):
    id: str
    title: str
    subject: str
    grade: int
    chunks: int
    injection_flags: list[str] = []


class LessonIn(BaseModel):
    topic: str = Field(min_length=2, max_length=300)
    grade: int = Field(ge=1, le=12)
    subject: str = Field(min_length=2, max_length=80)
    board: str = "CBSE"
    duration_minutes: int = Field(default=40, ge=10, le=180)
    reading_level: str = "standard"
    language: str = "English"
    teacher_notes: str = ""
    class_section_id: str | None = None

    @field_validator("reading_level")
    @classmethod
    def _level(cls, v: str) -> str:
        allowed = {"support", "standard", "stretch"}
        if v not in allowed:
            raise ValueError(f"reading_level must be one of {sorted(allowed)}")
        return v


class LessonOut(BaseModel):
    id: str
    topic: str
    grade: int
    subject: str
    duration_minutes: int
    reading_level: str
    origin: str
    body: dict
    grounding_sources: list


class QuizIn(BaseModel):
    topic: str = Field(min_length=2, max_length=300)
    grade: int = Field(ge=1, le=12)
    subject: str = Field(min_length=2, max_length=80)
    board: str = "CBSE"
    count: int = Field(default=8, ge=1, le=30)
    difficulty_mix: str = "40% easy, 40% medium, 20% hard"
    concepts: list[str] | None = None
    class_section_id: str | None = None
    lesson_plan_id: str | None = None
    run_critic: bool = True


class OptionOut(BaseModel):
    text: str
    is_correct: bool
    distractor_rationale: str = ""


class QuestionOut(BaseModel):
    id: str
    ordinal: int
    stem: str
    difficulty: str
    bloom_level: str
    concept: str
    marks: int
    explanation: str
    options: list[OptionOut]


class QuizOut(BaseModel):
    id: str
    title: str
    grade: int
    subject: str
    critic_report: dict
    questions: list[QuestionOut]


class StudentResultIn(BaseModel):
    """Roll number is accepted once, hashed immediately, never stored raw."""
    roll_number: str = Field(min_length=1, max_length=40)
    answers: dict[str, bool]


class ResultsIn(BaseModel):
    class_section_id: str
    results: list[StudentResultIn] = Field(min_length=1)


class GapOut(BaseModel):
    concept: str
    mastery_pct: float
    students_assessed: int
    students_struggling: int
    severity: str


class SimplifyIn(BaseModel):
    topic: str = Field(min_length=2, max_length=200)
    grade: int = Field(ge=1, le=12)
    subject: str = Field(min_length=2, max_length=80)
    misconception: str = ""
