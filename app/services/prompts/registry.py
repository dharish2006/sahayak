"""Prompt registry.

Reads the active version of a prompt from the database and fills it. Falls back
to the file-based seed if the DB has not been seeded yet, so the app never dies
because of a missing row.
"""
from __future__ import annotations

from sqlalchemy.orm import Session

from app.repositories.repos import PromptRepo
from app.services.prompts.templates import SEED_PROMPTS


class PromptRegistry:
    def __init__(self, db: Session) -> None:
        self.repo = PromptRepo(db)

    def seed(self) -> None:
        for name, template in SEED_PROMPTS.items():
            self.repo.upsert(name, template, version=1, notes="initial seed")

    def render(self, name: str, **kwargs) -> tuple[str, str | None]:
        """Returns (filled_prompt, prompt_version_id)."""
        pv = self.repo.active(name)
        template = pv.template if pv else SEED_PROMPTS[name]
        try:
            return template.format(**kwargs), (pv.id if pv else None)
        except KeyError as exc:
            raise ValueError(f"Prompt '{name}' needs a value for {exc}.") from exc
