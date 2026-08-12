"""Deterministic checks on model output.

This is the cheap layer of the testing strategy: no LLM involved, runs in
microseconds, and catches most of what actually goes wrong (missing correct
option, wrong question count, empty stem). The critic pass handles the
judgement calls that code cannot make.

Nothing reaches the database without passing through here.
"""
from __future__ import annotations

VALID_BLOOM = {"Remember", "Understand", "Apply", "Analyse", "Evaluate", "Create"}
VALID_DIFFICULTY = {"easy", "medium", "hard"}


class ValidationReport:
    def __init__(self) -> None:
        self.dropped: list[dict] = []
        self.repaired: list[dict] = []

    def drop(self, index: int, reason: str) -> None:
        self.dropped.append({"index": index, "reason": reason})

    def repair(self, index: int, field: str, reason: str) -> None:
        self.repaired.append({"index": index, "field": field, "reason": reason})

    def as_dict(self) -> dict:
        return {"dropped": self.dropped, "repaired": self.repaired}


def validate_questions(raw: list[dict], report: ValidationReport | None = None) -> tuple[list[dict], ValidationReport]:
    report = report or ValidationReport()
    clean: list[dict] = []

    for i, q in enumerate(raw):
        stem = (q.get("stem") or "").strip()
        options = q.get("options") or []

        if not stem:
            report.drop(i, "empty question stem")
            continue
        if q.get("qtype", "mcq") == "mcq":
            if len(options) < 3:
                report.drop(i, f"only {len(options)} options, need at least 3")
                continue
            correct = [o for o in options if o.get("is_correct")]
            if len(correct) != 1:
                report.drop(i, f"{len(correct)} options marked correct, need exactly 1")
                continue
            if len({(o.get("text") or "").strip().lower() for o in options}) != len(options):
                report.drop(i, "duplicate option text")
                continue
            # Classic leakage tell: the correct option is far longer than the rest.
            lengths = [len(o.get("text", "")) for o in options]
            correct_len = len(correct[0].get("text", ""))
            if lengths and correct_len > 2.2 * (sum(lengths) - correct_len) / max(len(lengths) - 1, 1):
                report.repair(i, "options", "correct option much longer than distractors")

        if q.get("bloom_level") not in VALID_BLOOM:
            report.repair(i, "bloom_level", f"unknown value {q.get('bloom_level')!r}")
            q["bloom_level"] = "Understand"
        if q.get("difficulty") not in VALID_DIFFICULTY:
            report.repair(i, "difficulty", f"unknown value {q.get('difficulty')!r}")
            q["difficulty"] = "medium"
        if not (q.get("concept") or "").strip():
            report.repair(i, "concept", "missing concept tag; gap analysis needs it")
            q["concept"] = "Unclassified"
        try:
            q["marks"] = max(1, int(q.get("marks", 1)))
        except (TypeError, ValueError):
            report.repair(i, "marks", "non-numeric marks")
            q["marks"] = 1

        clean.append(q)

    return clean, report


def validate_lesson_plan(plan: dict, expected_minutes: int) -> tuple[dict, list[str]]:
    warnings: list[str] = []
    sections = plan.get("sections") or []

    if not sections:
        warnings.append("Plan came back with no timed sections.")
        return plan, warnings

    total = sum(int(s.get("minutes", 0) or 0) for s in sections)
    if total != expected_minutes:
        warnings.append(f"Section timings summed to {total} min; rescaled to {expected_minutes} min.")
        # Rescale proportionally, then push any rounding remainder into the last section.
        if total > 0:
            running = 0
            for s in sections[:-1]:
                s["minutes"] = max(1, round(int(s.get("minutes", 0)) * expected_minutes / total))
                running += s["minutes"]
            sections[-1]["minutes"] = max(1, expected_minutes - running)

    if not plan.get("learning_objectives"):
        warnings.append("No learning objectives returned.")
    if not plan.get("concepts"):
        warnings.append("No concept tags returned; quiz gap analysis will be weaker.")
    return plan, warnings


def bloom_distribution(questions: list[dict]) -> dict[str, float]:
    if not questions:
        return {}
    counts: dict[str, int] = {}
    for q in questions:
        counts[q.get("bloom_level", "Understand")] = counts.get(q.get("bloom_level", "Understand"), 0) + 1
    return {k: round(100 * v / len(questions), 1) for k, v in sorted(counts.items())}
