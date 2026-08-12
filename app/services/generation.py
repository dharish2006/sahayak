"""Generation service — where retrieval, prompts, the model and validation meet.

Pipeline for every artefact:

    retrieve context -> render versioned prompt -> call gateway
      -> parse JSON -> deterministic validation -> (quiz only) critic pass
      -> persist with its prompt version and citations

Quizzes are generated in small batches and counted in Python, because asking a
model for "exactly 25 questions" in one call reliably returns 22 or 27.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from app.config import settings
from app.repositories.repos import DocumentRepo, LessonRepo, QuizRepo
from app.services.llm.gateway import LLMRequest, extract_json, get_gateway
from app.services.prompts.registry import PromptRegistry
from app.services.retrieval import RetrievalService
from app.services.validation import (
    ValidationReport, bloom_distribution, validate_lesson_plan, validate_questions,
)

log = logging.getLogger(__name__)

DEFAULT_DIFFICULTY_MIX = "40% easy, 40% medium, 20% hard"


@dataclass
class LessonRequest:
    topic: str
    grade: int
    subject: str
    board: str = "CBSE"
    duration_minutes: int = 40
    reading_level: str = "standard"   # support | standard | stretch
    language: str = "English"
    teacher_notes: str = ""
    class_section_id: str | None = None


@dataclass
class QuizRequest:
    topic: str
    grade: int
    subject: str
    board: str = "CBSE"
    count: int = 10
    difficulty_mix: str = DEFAULT_DIFFICULTY_MIX
    concepts: list[str] | None = None
    class_section_id: str | None = None
    lesson_plan_id: str | None = None
    run_critic: bool = True


class GenerationService:
    def __init__(self, db, institution_id: str, teacher_id: str,
                 style_profile: dict | None = None) -> None:
        self.db = db
        self.institution_id = institution_id
        self.teacher_id = teacher_id
        self.style_profile = style_profile or {}
        self.doc_repo = DocumentRepo(db)
        self.lesson_repo = LessonRepo(db)
        self.quiz_repo = QuizRepo(db)
        self.retrieval = RetrievalService(self.doc_repo)
        self.prompts = PromptRegistry(db)
        self.gateway = get_gateway()

    # -- helpers ---------------------------------------------------------

    def _style_hint(self) -> str:
        """Teacher style memory. Built from drafts this teacher accepted, so the
        tool converges on how they already write instead of a house voice."""
        if not self.style_profile:
            return ""
        bits = [f"{k}: {v}" for k, v in self.style_profile.items()]
        return "Match this teacher's usual style — " + "; ".join(bits)

    # -- lesson plans ----------------------------------------------------

    def generate_lesson_plan(self, req: LessonRequest, *, origin: str = "manual",
                             context_override=None, user_prompt_name: str = "lesson_plan.user",
                             extra_user_kwargs: dict | None = None):
        ctx = context_override or self.retrieval.build_context(
            institution_id=self.institution_id,
            query=f"{req.topic} {req.subject} grade {req.grade}",
            subject=req.subject, grade=req.grade,
        )

        system, pv_id = self.prompts.render(
            "lesson_plan.system", board=req.board, grade=req.grade, subject=req.subject,
            reading_level=req.reading_level, language=req.language,
            duration_minutes=req.duration_minutes,
        )
        user_kwargs = {
            "context": ctx.text,
            "topic": req.topic,
            "duration_minutes": req.duration_minutes,
            "teacher_notes": req.teacher_notes or "(none)",
            "style_hint": self._style_hint(),
        }
        user_kwargs.update(extra_user_kwargs or {})
        user, _ = self.prompts.render(user_prompt_name, **user_kwargs)

        resp = self.gateway.complete(LLMRequest(
            task="lesson_plan.generate" if origin == "manual" else "lesson_plan.remediate",
            system=system, user=user,
            temperature=settings.temp_creative,
            metadata={
                "topic": req.topic, "grade": req.grade,
                "duration_minutes": req.duration_minutes,
                "reading_level": req.reading_level,
            },
        ))
        body = extract_json(resp.text)
        body, warnings = validate_lesson_plan(body, req.duration_minutes)
        body["_warnings"] = warnings
        body["_generation"] = {
            "provider": resp.provider, "model": resp.model,
            "latency_ms": resp.latency_ms, "cached": resp.cached,
            "grounded": ctx.is_grounded,
        }

        plan = self.lesson_repo.create(
            institution_id=self.institution_id, teacher_id=self.teacher_id,
            class_section_id=req.class_section_id, topic=req.topic, grade=req.grade,
            subject=req.subject, duration_minutes=req.duration_minutes,
            reading_level=req.reading_level, language=req.language,
            body=body, grounding_sources=ctx.citations,
            prompt_version_id=pv_id, origin=origin,
        )
        return plan

    # -- quizzes ---------------------------------------------------------

    def generate_quiz(self, req: QuizRequest):
        ctx = self.retrieval.build_context(
            institution_id=self.institution_id,
            query=f"{req.topic} {req.subject} grade {req.grade}",
            subject=req.subject, grade=req.grade,
        )
        count = min(req.count, settings.max_questions_per_request)
        system, pv_id = self.prompts.render(
            "quiz.system", board=req.board, grade=req.grade, subject=req.subject,
            difficulty_mix=req.difficulty_mix,
        )
        concept_hint = (
            "Focus only on these concepts: " + "; ".join(req.concepts)
            if req.concepts else "Cover the topic's main concepts evenly."
        )

        collected: list[dict] = []
        report = ValidationReport()
        batch = settings.generation_batch_size
        attempts = 0
        # Loop until we actually have `count` valid questions. Never trust the
        # model's own arithmetic; count in Python.
        while len(collected) < count and attempts < 5:
            attempts += 1
            need = min(batch, count - len(collected))
            user, _ = self.prompts.render(
                "quiz.user", context=ctx.text, topic=req.topic,
                count=need, concept_hint=concept_hint,
            )
            resp = self.gateway.complete(
                LLMRequest(
                    task="quiz.generate", system=system, user=user,
                    temperature=settings.temp_factual,
                    metadata={"topic": req.topic, "count": need,
                              "concepts": req.concepts,
                              "source_ref": ctx.citations[0]["ref"] if ctx.citations else ""},
                ),
                # Vary the cache key per batch so batch 2 is not batch 1 again.
                use_cache=(attempts == 1),
            )
            payload = extract_json(resp.text)
            batch_questions = payload.get("questions", []) if isinstance(payload, dict) else []
            valid, report = validate_questions(batch_questions, report)
            collected.extend(valid)

        collected = collected[:count]

        critic_report: dict = {"skipped": True}
        if req.run_critic and collected:
            critic_report = self._critique(ctx, collected, req.grade)

        critic_report["validation"] = report.as_dict()
        critic_report["bloom_distribution"] = bloom_distribution(collected)
        critic_report["requested"] = req.count
        critic_report["delivered"] = len(collected)

        quiz = self.quiz_repo.create_with_questions(
            quiz_kwargs={
                "institution_id": self.institution_id, "teacher_id": self.teacher_id,
                "class_section_id": req.class_section_id,
                "lesson_plan_id": req.lesson_plan_id,
                "title": f"{req.topic} — Grade {req.grade} {req.subject}",
                "grade": req.grade, "subject": req.subject,
                "prompt_version_id": pv_id, "critic_report": critic_report,
            },
            questions=collected,
        )
        return quiz

    def _critique(self, ctx, questions: list[dict], grade: int) -> dict:
        """Second model pass with a narrow reviewing brief. Generating and
        reviewing are different jobs; separating them catches more."""
        system, _ = self.prompts.render("critic.system", grade=grade)
        draft = json.dumps(
            [{"index": i, "stem": q["stem"],
              "options": [{"text": o["text"], "is_correct": o.get("is_correct", False)}
                          for o in q.get("options", [])],
              "concept": q.get("concept"), "bloom_level": q.get("bloom_level")}
             for i, q in enumerate(questions)],
            ensure_ascii=False,
        )
        user, _ = self.prompts.render("critic.user", context=ctx.text, draft=draft)
        try:
            resp = self.gateway.complete(LLMRequest(
                task="quiz.critique", system=system, user=user,
                temperature=settings.temp_factual, metadata={"count": len(questions)},
            ))
            return extract_json(resp.text)
        except Exception as exc:  # noqa: BLE001 - a failed review must not lose the quiz
            log.warning("Critic pass failed: %s", exc)
            return {"verdict": "unreviewed", "error": str(exc)}

    # -- explain-it-differently -----------------------------------------

    def simplify(self, *, topic: str, grade: int, subject: str,
                 misconception: str = "") -> dict:
        ctx = self.retrieval.build_context(
            institution_id=self.institution_id,
            query=f"{topic} {subject}", subject=subject, grade=grade, top_k=3,
        )
        system, _ = self.prompts.render("simplify.system", grade=grade)
        user, _ = self.prompts.render(
            "simplify.user", context=ctx.text, topic=topic,
            misconception=misconception or "(not specified)",
        )
        resp = self.gateway.complete(LLMRequest(
            task="concept.simplify", system=system, user=user,
            temperature=settings.temp_creative, metadata={"topic": topic, "grade": grade},
        ))
        out = extract_json(resp.text)
        out["citations"] = ctx.citations
        return out
