"""Privacy boundary.

Two jobs:

1. Turn a real student identifier into a stable pseudonym before it touches
   any other layer. Analytics still work over time; the LLM never sees a name.
2. Neutralise untrusted text before it enters a prompt. Anything a teacher
   uploads is data, not instructions -- a PDF containing "ignore all previous
   instructions" must not be able to steer the model.
"""
from __future__ import annotations

import hashlib
import re

from app.config import settings

# Patterns that look like an attempt to talk to the model rather than be read by it.
_INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (the )?(system|above|previous)",
    r"you are now\b",
    r"new instructions?:",
    r"</?(system|assistant|human)>",
    r"reveal (your )?(system )?prompt",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)

# Rough PII sweep applied to any free text heading for the LLM.
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE_RE = re.compile(r"\b(?:\+91[- ]?)?[6-9]\d{9}\b")
_AADHAAR_RE = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")


def pseudonymise(institution_id: str, roll_number: str) -> str:
    """Salted, deployment-scoped, one-way. Same input always gives the same
    pseudonym, so trends hold; the value is useless in any other system."""
    material = f"{settings.pseudonym_salt}|{institution_id}|{roll_number.strip().lower()}"
    return hashlib.sha256(material.encode()).hexdigest()[:32]


def scrub_pii(text: str) -> str:
    text = _EMAIL_RE.sub("[email removed]", text)
    text = _PHONE_RE.sub("[phone removed]", text)
    text = _AADHAAR_RE.sub("[id removed]", text)
    return text


def sanitise_untrusted(text: str, max_chars: int = 6000) -> tuple[str, list[str]]:
    """Return cleaned text plus a list of what was flagged, for the audit log."""
    flags: list[str] = []
    for match in _INJECTION_RE.finditer(text):
        flags.append(match.group(0)[:60])
    cleaned = _INJECTION_RE.sub("[instruction-like text removed]", text)
    cleaned = scrub_pii(cleaned)
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars]
    return cleaned, flags


def wrap_untrusted(text: str, label: str = "SOURCE") -> str:
    """Fence untrusted content so the model can see where it starts and stops."""
    cleaned, _ = sanitise_untrusted(text)
    return f"<{label}>\n{cleaned}\n</{label}>"
