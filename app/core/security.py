"""Authentication, role checks and tenant scoping.

The important idea here is `CurrentUser`. Every protected route depends on it,
and every repository takes it as its first argument. There is no code path that
reads tenant-owned data without an institution_id in hand -- so a forgotten
`WHERE` clause cannot leak another school's data.

Prototype uses API keys in a header. Production swaps `resolve_current_user`
for OIDC/JWT verification; nothing downstream changes.
"""
from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import Teacher
from app.db.session import get_db

ROLE_RANK = {"viewer": 0, "teacher": 1, "admin": 2}


def hash_api_key(raw: str) -> str:
    return hashlib.sha256(f"{settings.pseudonym_salt}:{raw}".encode()).hexdigest()


def verify_api_key(raw: str, stored_hash: str) -> bool:
    return hmac.compare_digest(hash_api_key(raw), stored_hash)


@dataclass(frozen=True)
class CurrentUser:
    id: str
    institution_id: str
    name: str
    role: str

    def require(self, minimum: str) -> None:
        if ROLE_RANK.get(self.role, -1) < ROLE_RANK[minimum]:
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                detail=f"This action needs the {minimum} role.",
            )


def resolve_current_user(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    db: Session = Depends(get_db),
) -> CurrentUser:
    if not x_api_key:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, detail="Add your X-API-Key header to continue."
        )
    teacher = db.scalar(select(Teacher).where(Teacher.api_key_hash == hash_api_key(x_api_key)))
    if teacher is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="That API key is not recognised.")
    return CurrentUser(
        id=teacher.id,
        institution_id=teacher.institution_id,
        name=teacher.name,
        role=teacher.role,
    )


def require_teacher(user: CurrentUser = Depends(resolve_current_user)) -> CurrentUser:
    user.require("teacher")
    return user
