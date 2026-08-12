"""HTTP layer.

Routes do three things and nothing else: validate input, call one service,
shape the response. No business logic, no SQL. That is what keeps the services
testable without a running web server.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.security import CurrentUser, require_teacher, resolve_current_user
from app.db.session import get_db
from app.repositories.repos import (
    AuditRepo, ClassRepo, DocumentRepo, LessonRepo, QuizRepo,
)
from app.schemas.api import (
    DocumentIn, DocumentOut, GapOut, LessonIn, LessonOut, QuizIn, QuizOut,
    ResultsIn, SimplifyIn,
)
from app.services.analytics import AnalyticsService
from app.services.generation import GenerationService, LessonRequest, QuizRequest
from app.services.ingestion import IngestionService

router = APIRouter(prefix="/api/v1")


def _gen_service(db: Session, user: CurrentUser) -> GenerationService:
    from app.db.models import Teacher

    teacher = db.get(Teacher, user.id)
    return GenerationService(db, user.institution_id, user.id, teacher.style_profile if teacher else {})


def _quiz_payload(quiz) -> dict:
    return {
        "id": quiz.id, "title": quiz.title, "grade": quiz.grade,
        "subject": quiz.subject, "critic_report": quiz.critic_report,
        "questions": [
            {
                "id": q.id, "ordinal": q.ordinal, "stem": q.stem,
                "difficulty": q.difficulty, "bloom_level": q.bloom_level,
                "concept": q.concept, "marks": q.marks, "explanation": q.explanation,
                "options": [
                    {"text": o.text, "is_correct": o.is_correct,
                     "distractor_rationale": o.distractor_rationale}
                    for o in q.options
                ],
            }
            for q in quiz.questions
        ],
    }


# --------------------------------------------------------------------------
# Session
# --------------------------------------------------------------------------

@router.get("/me")
def whoami(user: CurrentUser = Depends(resolve_current_user), db: Session = Depends(get_db)):
    classes = ClassRepo(db).list_for_teacher(user.institution_id, user.id)
    return {
        "teacher": {"id": user.id, "name": user.name, "role": user.role},
        "institution_id": user.institution_id,
        "classes": [
            {"id": c.id, "label": f"Grade {c.grade}{c.section} · {c.subject}",
             "grade": c.grade, "subject": c.subject}
            for c in classes
        ],
    }


# --------------------------------------------------------------------------
# Curriculum
# --------------------------------------------------------------------------

@router.post("/documents", response_model=DocumentOut, status_code=201)
def add_document(payload: DocumentIn, db: Session = Depends(get_db),
                 user: CurrentUser = Depends(require_teacher)):
    service = IngestionService(DocumentRepo(db))
    doc, count, flags = service.ingest_text(
        institution_id=user.institution_id, title=payload.title,
        subject=payload.subject, grade=payload.grade, board=payload.board,
        raw_text=payload.text,
    )
    AuditRepo(db).log(
        institution_id=user.institution_id, actor_id=user.id,
        action="document.ingest", resource_type="document", resource_id=doc.id,
        detail={"chunks": count, "injection_flags": flags},
    )
    db.commit()
    return DocumentOut(id=doc.id, title=doc.title, subject=doc.subject,
                       grade=doc.grade, chunks=count, injection_flags=flags)


@router.get("/documents")
def list_documents(db: Session = Depends(get_db),
                   user: CurrentUser = Depends(resolve_current_user)):
    docs = DocumentRepo(db).list_for_tenant(user.institution_id)
    return [{"id": d.id, "title": d.title, "subject": d.subject,
             "grade": d.grade, "chunks": len(d.chunks)} for d in docs]


# --------------------------------------------------------------------------
# Lesson plans
# --------------------------------------------------------------------------

@router.post("/lessons", response_model=LessonOut, status_code=201)
def create_lesson(payload: LessonIn, db: Session = Depends(get_db),
                  user: CurrentUser = Depends(require_teacher)):
    service = _gen_service(db, user)
    plan = service.generate_lesson_plan(LessonRequest(**payload.model_dump()))
    AuditRepo(db).log(institution_id=user.institution_id, actor_id=user.id,
                      action="lesson.generate", resource_type="lesson_plan",
                      resource_id=plan.id, detail={"topic": payload.topic})
    db.commit()
    return LessonOut(
        id=plan.id, topic=plan.topic, grade=plan.grade, subject=plan.subject,
        duration_minutes=plan.duration_minutes, reading_level=plan.reading_level,
        origin=plan.origin, body=plan.body, grounding_sources=plan.grounding_sources,
    )


@router.get("/lessons")
def list_lessons(db: Session = Depends(get_db),
                 user: CurrentUser = Depends(resolve_current_user)):
    plans = LessonRepo(db).list_for_teacher(user.institution_id, user.id)
    return [{"id": p.id, "topic": p.topic, "grade": p.grade, "subject": p.subject,
             "origin": p.origin, "created_at": p.created_at.isoformat()} for p in plans]


@router.get("/lessons/{lesson_id}", response_model=LessonOut)
def get_lesson(lesson_id: str, db: Session = Depends(get_db),
               user: CurrentUser = Depends(resolve_current_user)):
    plan = LessonRepo(db).get(user.institution_id, lesson_id)
    if plan is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No lesson plan with that id.")
    return LessonOut(
        id=plan.id, topic=plan.topic, grade=plan.grade, subject=plan.subject,
        duration_minutes=plan.duration_minutes, reading_level=plan.reading_level,
        origin=plan.origin, body=plan.body, grounding_sources=plan.grounding_sources,
    )


# --------------------------------------------------------------------------
# Quizzes
# --------------------------------------------------------------------------

@router.post("/quizzes", response_model=QuizOut, status_code=201)
def create_quiz(payload: QuizIn, db: Session = Depends(get_db),
                user: CurrentUser = Depends(require_teacher)):
    service = _gen_service(db, user)
    quiz = service.generate_quiz(QuizRequest(**payload.model_dump()))
    AuditRepo(db).log(institution_id=user.institution_id, actor_id=user.id,
                      action="quiz.generate", resource_type="quiz",
                      resource_id=quiz.id,
                      detail={"requested": payload.count,
                              "delivered": len(quiz.questions)})
    db.commit()
    return QuizOut(**_quiz_payload(quiz))


@router.get("/quizzes")
def list_quizzes(db: Session = Depends(get_db),
                 user: CurrentUser = Depends(resolve_current_user)):
    quizzes = QuizRepo(db).list_for_teacher(user.institution_id, user.id)
    return [{"id": q.id, "title": q.title, "grade": q.grade, "subject": q.subject,
             "created_at": q.created_at.isoformat()} for q in quizzes]


@router.get("/quizzes/{quiz_id}", response_model=QuizOut)
def get_quiz(quiz_id: str, db: Session = Depends(get_db),
             user: CurrentUser = Depends(resolve_current_user)):
    quiz = QuizRepo(db).get(user.institution_id, quiz_id)
    if quiz is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No quiz with that id.")
    return QuizOut(**_quiz_payload(quiz))


# --------------------------------------------------------------------------
# Results and the feedback loop
# --------------------------------------------------------------------------

@router.post("/quizzes/{quiz_id}/results")
def upload_results(quiz_id: str, payload: ResultsIn, db: Session = Depends(get_db),
                   user: CurrentUser = Depends(require_teacher)):
    service = AnalyticsService(db, user.institution_id)
    try:
        summary = service.record_results(
            quiz_id=quiz_id, class_section_id=payload.class_section_id,
            results=[r.model_dump() for r in payload.results],
        )
    except ValueError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc

    AuditRepo(db).log(institution_id=user.institution_id, actor_id=user.id,
                      action="results.upload", resource_type="quiz",
                      resource_id=quiz_id,
                      detail={"students": summary["students"]})
    db.commit()
    return summary


@router.get("/analytics/gaps/{class_section_id}", response_model=list[GapOut])
def concept_gaps(class_section_id: str, db: Session = Depends(get_db),
                 user: CurrentUser = Depends(resolve_current_user)):
    gaps = AnalyticsService(db, user.institution_id).gaps(class_section_id)
    return [GapOut(concept=g.concept, mastery_pct=g.mastery_pct,
                   students_assessed=g.students_assessed,
                   students_struggling=g.students_struggling,
                   severity=g.severity) for g in gaps]


@router.post("/analytics/remediation/{class_section_id}", response_model=LessonOut)
def build_remediation(class_section_id: str, duration_minutes: int = 25,
                      db: Session = Depends(get_db),
                      user: CurrentUser = Depends(require_teacher)):
    service = AnalyticsService(db, user.institution_id)
    try:
        plan, weak = service.build_remediation(
            class_section_id=class_section_id, teacher_id=user.id,
            duration_minutes=duration_minutes,
        )
    except ValueError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc

    if plan is None:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "No concept is below the re-teaching threshold. Upload quiz results first.",
        )
    AuditRepo(db).log(institution_id=user.institution_id, actor_id=user.id,
                      action="lesson.remediation", resource_type="lesson_plan",
                      resource_id=plan.id,
                      detail={"weak_concepts": [g.concept for g in weak]})
    db.commit()
    return LessonOut(
        id=plan.id, topic=plan.topic, grade=plan.grade, subject=plan.subject,
        duration_minutes=plan.duration_minutes, reading_level=plan.reading_level,
        origin=plan.origin, body=plan.body, grounding_sources=plan.grounding_sources,
    )


# --------------------------------------------------------------------------
# Explain it differently
# --------------------------------------------------------------------------

@router.post("/simplify")
def simplify(payload: SimplifyIn, db: Session = Depends(get_db),
             user: CurrentUser = Depends(require_teacher)):
    service = _gen_service(db, user)
    return service.simplify(
        topic=payload.topic, grade=payload.grade,
        subject=payload.subject, misconception=payload.misconception,
    )
