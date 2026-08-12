"""LLM gateway.

No business-logic module ever imports a vendor SDK. They all call
`get_gateway().complete(...)`. That buys three things:

  * provider swap is a config change, not a refactor
  * retries, timeouts, caching and token accounting live in one place
  * an offline `mock` provider makes the whole app demoable with no network
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from app.config import settings

log = logging.getLogger(__name__)


@dataclass
class LLMRequest:
    task: str                 # e.g. "lesson_plan.generate" -- used for metrics and mocking
    system: str
    user: str
    temperature: float = 0.3
    max_tokens: int = 3000
    metadata: dict = field(default_factory=dict)


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    latency_ms: int
    cached: bool = False
    input_tokens: int = 0
    output_tokens: int = 0


class LLMProvider(ABC):
    name: str

    @abstractmethod
    def complete(self, req: LLMRequest) -> LLMResponse: ...


class MockProvider(LLMProvider):
    """Deterministic, offline, instant. Used for tests and for demoing on
    conference wifi. Returns realistic structured output per task."""

    name = "mock"

    def complete(self, req: LLMRequest) -> LLMResponse:
        from app.services.llm.mock_data import build_mock_payload

        started = time.time()
        text = build_mock_payload(req)
        return LLMResponse(
            text=text,
            provider=self.name,
            model="mock-1",
            latency_ms=int((time.time() - started) * 1000),
            input_tokens=len(req.user) // 4,
            output_tokens=len(text) // 4,
        )


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self) -> None:
        import httpx

        self._client = httpx.Client(
            base_url="https://api.anthropic.com",
            timeout=settings.llm_timeout_seconds,
            headers={
                "x-api-key": settings.anthropic_api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
        )

    def complete(self, req: LLMRequest) -> LLMResponse:
        started = time.time()
        payload = {
            "model": settings.llm_model,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "system": req.system,
            "messages": [{"role": "user", "content": req.user}],
        }
        resp = self._client.post("/v1/messages", json=payload)
        resp.raise_for_status()
        data = resp.json()
        text = "".join(block.get("text", "") for block in data.get("content", []))
        usage = data.get("usage", {})
        return LLMResponse(
            text=text,
            provider=self.name,
            model=data.get("model", settings.llm_model),
            latency_ms=int((time.time() - started) * 1000),
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
        )


class Gateway:
    """Adds a semantic cache and bounded retries around whichever provider is
    configured. The cache matters more than it looks: thousands of teachers ask
    for the same Class 9 CBSE chapters, so hit rates are high and cost drops."""

    def __init__(self, provider: LLMProvider, max_retries: int = 2) -> None:
        self.provider = provider
        self.max_retries = max_retries
        self._cache: dict[str, LLMResponse] = {}

    @staticmethod
    def _key(req: LLMRequest) -> str:
        blob = f"{req.task}|{req.system}|{req.user}|{req.temperature}"
        return hashlib.sha256(blob.encode()).hexdigest()

    def complete(self, req: LLMRequest, use_cache: bool = True) -> LLMResponse:
        key = self._key(req)
        if use_cache and key in self._cache:
            hit = self._cache[key]
            return LLMResponse(**{**hit.__dict__, "cached": True})

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.provider.complete(req)
                if use_cache:
                    self._cache[key] = resp
                return resp
            except Exception as exc:  # noqa: BLE001 - deliberate: retry any transport failure
                last_error = exc
                log.warning("LLM call failed (task=%s attempt=%s): %s", req.task, attempt + 1, exc)
                time.sleep(0.5 * (2 ** attempt))
        raise RuntimeError(f"LLM call failed after retries: {last_error}")


def _build_provider() -> LLMProvider:
    if settings.llm_provider == "anthropic" and settings.anthropic_api_key:
        return AnthropicProvider()
    if settings.llm_provider == "anthropic":
        log.warning("llm_provider=anthropic but no API key set; falling back to mock.")
    return MockProvider()


_gateway: Gateway | None = None


def get_gateway() -> Gateway:
    global _gateway
    if _gateway is None:
        _gateway = Gateway(_build_provider())
    return _gateway


def extract_json(text: str) -> dict | list:
    """Models sometimes wrap JSON in prose or fences. Strip and parse, and fail
    loudly with the raw text attached so the error is debuggable."""
    cleaned = text.strip()
    if "```" in cleaned:
        parts = cleaned.split("```")
        for part in parts:
            candidate = part.removeprefix("json").strip()
            if candidate.startswith(("{", "[")):
                cleaned = candidate
                break
    start = min(
        (i for i in (cleaned.find("{"), cleaned.find("[")) if i != -1), default=-1
    )
    if start > 0:
        cleaned = cleaned[start:]
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model did not return valid JSON: {exc}. Raw: {text[:400]}") from exc
