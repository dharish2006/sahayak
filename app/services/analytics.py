"""Analytics — the loop that turns a content generator into a teaching partner.

    marks upload -> per-concept mastery -> weak concepts -> targeted re-teach plan

Every student identifier is pseudonymised at the door. The LLM that writes the
remedial lesson sees concept names and percentages, never a person.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.repositories.repos import AnalyticsRepo, ClassRepo, QuizRepo, StudentRepo
from app.services.generation import GenerationService, LessonRequest
from app.services.privacy import pseudonymise


@dataclass
class GapSummary:
    concept: str
    mastery_pct: float
    students_assessed: int
    students_struggling: int

    @property
    def severity(self) -> str:
        if self.mastery_pct < 50:
            return "critical"
        if self.mastery_pct < 70:
            return "watch"
        return "secure"


class AnalyticsService:
    # A concept below this is worth re-teaching to the whole class.
    REMEDIATION_THRESHOLD = 60.0

    def __init__(self, db, institution_id: str) -> None:
        self.db = db
        self.institution_id = institution_id
        self.repo = AnalyticsRepo(db)
        self.quiz_repo = QuizRepo(db)
        self.class_repo = ClassRepo(db)
        self.student_repo = StudentRepo(db)

    def record_results(self, *, quiz_id: str, class_section_id: str,
                       results: list[dict]) -> dict:
        """`results` come in as [{roll_number, answers: {question_id: bool}}].

        The roll number is hashed here and immediately discarded. Nothing
        downstream of this method can recover it.
        """
        quiz = self.quiz_repo.get(self.institution_id, quiz_id)
        if quiz is None:
            raise ValueError("That quiz does not exist for your institution.")
        valid_question_ids = {q.id for q in quiz.questions}

        rows, skipped = [], 0
        for entry in results:
            pseudo = pseudonymise(self.institution_id, str(entry["roll_number"]))
            self.student_repo.get_or_create(
                institution_id=self.institution_id,
                class_section_id=class_section_id, pseudo_id=pseudo,
            )
            for question_id, correct in entry.get("answers", {}).items():
                if question_id not in valid_question_ids:
                    skipped += 1
                    continue
                rows.append({
                    "question_id": question_id,
                    "student_pseudo_id": pseudo,
                    "is_correct": bool(correct),
                })

        recorded = self.repo.record_attempts(self.institution_id, quiz_id, rows)
        scores = self.repo.concept_scores(self.institution_id, quiz_id)
        self.repo.upsert_mastery(self.institution_id, class_section_id, scores)

        return {
            "attempts_recorded": recorded,
            "unknown_question_ids_skipped": skipped,
            "students": len({r["student_pseudo_id"] for r in rows}),
            "concepts": scores,
        }

    def gaps(self, class_section_id: str) -> list[GapSummary]:
        return [
            GapSummary(
                concept=row.concept, mastery_pct=row.mastery_pct,
                students_assessed=row.students_assessed,
                students_struggling=row.students_struggling,
            )
            for row in self.repo.latest_mastery(self.institution_id, class_section_id)
        ]

    def build_remediation(self, *, class_section_id: str, teacher_id: str,
                          duration_minutes: int = 25,
                          style_profile: dict | None = None):
        """Generate a re-teaching plan aimed only at the concepts the class failed."""
        # Order matters: a wrong class id is a different failure from a class
        # with no gaps, and the teacher needs to be told which one it is.
        section = self.class_repo.get(self.institution_id, class_section_id)
        if section is None:
            raise ValueError("That class does not exist for your institution.")

        weak = [g for g in self.gaps(class_section_id)
                if g.mastery_pct < self.REMEDIATION_THRESHOLD]
        if not weak:
            return None, []

        gen = GenerationService(self.db, self.institution_id, teacher_id, style_profile)
        weak_lines = "\n".join(
            f"- {g.concept}: {g.mastery_pct}% of answers correct, "
            f"{g.students_struggling} of {g.students_assessed} students below half marks"
            for g in weak
        )
        topic = "Re-teach: " + ", ".join(g.concept for g in weak[:3])
        ctx = gen.retrieval.build_context(
            institution_id=self.institution_id,
            query=" ".join(g.concept for g in weak),
            subject=section.subject, grade=section.grade,
        )
        plan = gen.generate_lesson_plan(
            LessonRequest(
                topic=topic, grade=section.grade, subject=section.subject,
                duration_minutes=duration_minutes, language=section.language,
                class_section_id=class_section_id,
            ),
            origin="remediation",
            context_override=ctx,
            user_prompt_name="remediation.user",
            extra_user_kwargs={"weak_concepts": weak_lines},
        )
        return plan, weak
