"""Offline stand-in for a real model.

It reads the same metadata the real prompt gets and returns schema-valid output,
so every downstream layer (validation, critic, persistence, analytics) is
exercised exactly as it would be in production. Only the wording is canned.
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.services.llm.gateway import LLMRequest

BLOOM_CYCLE = ["Remember", "Understand", "Apply", "Analyse"]
DIFFICULTY_CYCLE = ["easy", "medium", "medium", "hard"]


def _concepts(topic: str, count: int = 4) -> list[str]:
    base = [
        f"Definition and scope of {topic}",
        f"Key mechanism behind {topic}",
        f"Worked application of {topic}",
        f"Common misconceptions about {topic}",
        f"Real-world significance of {topic}",
    ]
    return base[:count]


def _lesson_plan(meta: dict) -> dict:
    topic = meta.get("topic", "the topic")
    grade = meta.get("grade", 9)
    minutes = meta.get("duration_minutes", 40)
    level = meta.get("reading_level", "standard")
    concepts = _concepts(topic)
    warmup = max(5, minutes // 8)
    core = max(10, minutes // 2)
    practice = max(5, minutes // 4)
    wrap = max(5, minutes - warmup - core - practice)
    return {
        "title": f"{topic} — Grade {grade} ({level} level)",
        "learning_objectives": [
            f"State what {topic} means in the student's own words.",
            f"Explain the main mechanism behind {topic} using a diagram.",
            f"Apply {topic} to one unfamiliar everyday situation.",
        ],
        "prerequisites": [f"Prior chapter vocabulary related to {topic}"],
        "materials": ["Blackboard or chart paper", "Printed worksheet", "Coloured chalk"],
        "sections": [
            {
                "name": "Hook",
                "minutes": warmup,
                "teacher_does": f"Open with a question students already have an opinion on: where have they seen {topic} outside class?",
                "students_do": "Call out answers; two are written on the board.",
            },
            {
                "name": "Core explanation",
                "minutes": core,
                "teacher_does": f"Build {topic} up in three steps, checking understanding after each.",
                "students_do": "Copy the labelled diagram and annotate it in their own words.",
            },
            {
                "name": "Guided practice",
                "minutes": practice,
                "teacher_does": "Work one problem aloud, then release two for pairs.",
                "students_do": "Solve in pairs, swap notebooks, mark each other.",
            },
            {
                "name": "Close",
                "minutes": wrap,
                "teacher_does": "Exit ticket: one question on the board.",
                "students_do": "Write one line answer on a slip before leaving.",
            },
        ],
        "activities": [
            {
                "name": f"Two-minute {topic} debate",
                "grouping": "pairs",
                "minutes": 5,
                "instructions": f"One student argues {topic} matters daily, the other disagrees. Swap after a minute.",
            }
        ],
        "differentiation": {
            "support": "Give the diagram pre-labelled; students only add arrows.",
            "stretch": f"Ask for a second example of {topic} that was not discussed in class.",
        },
        "assessment_checkpoints": [
            f"Exit ticket answer shows the core mechanism of {topic}",
        ],
        "homework": f"Write five lines on where you noticed {topic} at home this week.",
        "concepts": concepts,
    }


def _quiz(meta: dict) -> dict:
    topic = meta.get("topic", "the topic")
    n = int(meta.get("count", 5))
    concepts = meta.get("concepts") or _concepts(topic)
    questions = []
    for i in range(n):
        concept = concepts[i % len(concepts)]
        bloom = BLOOM_CYCLE[i % len(BLOOM_CYCLE)]
        diff = DIFFICULTY_CYCLE[i % len(DIFFICULTY_CYCLE)]
        questions.append(
            {
                "stem": f"({bloom}) Which statement best describes {concept.lower()}?",
                "qtype": "mcq",
                "difficulty": diff,
                "bloom_level": bloom,
                "concept": concept,
                "marks": 1 if diff != "hard" else 2,
                "explanation": f"The correct option restates {concept.lower()} without adding a claim the chapter never makes.",
                "source_ref": meta.get("source_ref", ""),
                "options": [
                    {
                        "text": f"It is the accepted description of {concept.lower()}.",
                        "is_correct": True,
                        "distractor_rationale": "",
                    },
                    {
                        "text": f"It only applies when {topic} is at rest.",
                        "is_correct": False,
                        "distractor_rationale": "Catches students who over-generalise a special case.",
                    },
                    {
                        "text": f"It is another name for the chapter before {topic}.",
                        "is_correct": False,
                        "distractor_rationale": "Catches confusion between adjacent chapters.",
                    },
                    {
                        "text": f"It has no measurable effect on {topic}.",
                        "is_correct": False,
                        "distractor_rationale": "Catches students who skipped the mechanism section.",
                    },
                ],
            }
        )
    return {"title": f"{topic} — class assessment", "questions": questions}


def _critic(meta: dict) -> dict:
    return {
        "verdict": "pass_with_notes",
        "issues": [],
        "bloom_balance_note": "Recall-heavy items are within the requested share.",
        "score": 4,
    }


def _simplify(meta: dict) -> dict:
    topic = meta.get("topic", "the topic")
    return {
        "explanation": (
            f"Think of {topic} like a queue at a ration shop. Everyone wants the same thing, "
            f"but only one person is served at a time, and the order decides who gets what. "
            f"That ordering rule is the heart of {topic}."
        ),
        "analogy": "queue at a ration shop",
        "check_question": f"If two people arrive together, what does {topic} say happens next?",
    }


_ROUTES = {
    "lesson_plan.generate": _lesson_plan,
    "lesson_plan.remediate": _lesson_plan,
    "quiz.generate": _quiz,
    "quiz.critique": _critic,
    "concept.simplify": _simplify,
}


def build_mock_payload(req: "LLMRequest") -> str:
    builder = _ROUTES.get(req.task)
    if builder is None:
        return json.dumps({"note": f"No mock configured for task {req.task}"})
    return json.dumps(builder(req.metadata), ensure_ascii=False)
