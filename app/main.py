"""Application entrypoint."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.v1.routes import router as v1_router
from app.config import settings
from app.db.session import SessionLocal, init_db
from app.services.prompts.registry import PromptRegistry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("sahayak")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    with SessionLocal() as db:
        PromptRegistry(db).seed()
        db.commit()
    log.info("Sahayak up. LLM provider=%s", settings.llm_provider)
    yield


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="AI teaching assistant: grounded lesson plans, tagged quizzes, "
                "and a marks-to-remediation feedback loop.",
    lifespan=lifespan,
)

app.include_router(v1_router)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    """Model returned something unusable, or a service rejected input. Either
    way the teacher gets a sentence they can act on, not a stack trace."""
    log.warning("ValueError on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(RuntimeError)
async def runtime_error_handler(request: Request, exc: RuntimeError):
    log.error("RuntimeError on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=503,
        content={"detail": "The model is not responding right now. Your draft was not saved — try again."},
    )


@app.get("/health")
def health():
    return {"status": "ok", "provider": settings.llm_provider, "env": settings.env}


app.mount("/", StaticFiles(directory="static", html=True), name="static")
