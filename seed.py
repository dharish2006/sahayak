"""Seed a demo tenant so the app is usable the moment it starts.

Creates two institutions on purpose -- the second one exists so you can show a
judge that School B's API key returns nothing belonging to School A.

Run:  python seed.py
"""
from __future__ import annotations

from sqlalchemy import select

from app.core.security import hash_api_key
from app.db.models import ClassSection, Institution, Teacher
from app.db.session import SessionLocal, init_db
from app.repositories.repos import DocumentRepo
from app.services.ingestion import IngestionService
from app.services.prompts.registry import PromptRegistry

DEMO_KEY = "demo-teacher-key"
OTHER_KEY = "other-school-key"

SAMPLE_CHAPTER = """\
Photosynthesis is the process by which green plants prepare their own food using
sunlight, water and carbon dioxide. Because plants make their own food, they are
called autotrophs. Animals, which depend on plants or on other animals, are called
heterotrophs.

The green pigment chlorophyll, present in structures called chloroplasts, absorbs
light energy. Chlorophyll is what makes leaves appear green. A leaf without
chlorophyll cannot carry out photosynthesis, which is why variegated leaves show
starch only in their green regions.

Photosynthesis happens in two connected stages. In the light-dependent stage,
absorbed light energy splits water molecules into hydrogen and oxygen. The oxygen
is released into the air through tiny pores called stomata. The hydrogen is
carried forward to the next stage.

In the light-independent stage, carbon dioxide taken in through the stomata
combines with the hydrogen to form glucose. This stage does not need light
directly, but it cannot proceed without the products of the light-dependent
stage. Glucose is then converted to starch and stored in the leaf.

The overall word equation is: carbon dioxide plus water, in the presence of
sunlight and chlorophyll, gives glucose plus oxygen. A common error is to state
that plants take in oxygen and release carbon dioxide during photosynthesis;
that describes respiration, which happens at all times, including at night.

The rate of photosynthesis depends on light intensity, carbon dioxide
concentration and temperature. If any one of these is in short supply it becomes
the limiting factor, and increasing the others will not raise the rate further.
"""


def run() -> None:
    init_db()
    with SessionLocal() as db:
        PromptRegistry(db).seed()

        if db.scalar(select(Teacher).where(Teacher.email == "meera@vidyalaya.edu")):
            print("Already seeded. Nothing to do.")
            db.commit()
            return

        school = Institution(name="Vidyalaya Public School", board="CBSE")
        rival = Institution(name="St. Aloysius High School", board="ICSE")
        db.add_all([school, rival])
        db.flush()

        teacher = Teacher(
            institution_id=school.id, name="Meera Krishnan",
            email="meera@vidyalaya.edu", role="teacher",
            api_key_hash=hash_api_key(DEMO_KEY),
            style_profile={
                "tone": "direct, no filler",
                "format": "bullet points over paragraphs",
                "examples": "prefers everyday Indian examples over textbook ones",
            },
        )
        outsider = Teacher(
            institution_id=rival.id, name="Joseph Fernandes",
            email="joseph@aloysius.edu", role="teacher",
            api_key_hash=hash_api_key(OTHER_KEY),
        )
        db.add_all([teacher, outsider])
        db.flush()

        section = ClassSection(
            institution_id=school.id, teacher_id=teacher.id,
            grade=9, section="B", subject="Biology", language="English",
        )
        db.add(section)
        db.flush()

        doc, chunks, _ = IngestionService(DocumentRepo(db)).ingest_text(
            institution_id=school.id, title="NCERT Biology Ch. 6 — Photosynthesis",
            subject="Biology", grade=9, board="CBSE", raw_text=SAMPLE_CHAPTER,
        )
        db.commit()

        print("Seeded.")
        print(f"  Institution   {school.name}  ({school.id})")
        print(f"  Teacher       {teacher.name}")
        print(f"  Class         Grade {section.grade}{section.section} {section.subject}  ({section.id})")
        print(f"  Curriculum    {doc.title} -> {chunks} chunks")
        print()
        print(f"  Teacher API key      {DEMO_KEY}")
        print(f"  Other-school key     {OTHER_KEY}   (for the tenant isolation demo)")


if __name__ == "__main__":
    run()
