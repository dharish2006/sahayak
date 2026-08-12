"""Central configuration. Everything tunable lives here, nothing is hardcoded
deeper in the codebase. Values come from environment variables or a .env file.
"""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Sahayak AI Teaching Assistant"
    env: str = "dev"

    # --- Storage -------------------------------------------------------
    # SQLite for the prototype. Swap to postgresql+psycopg://... in prod;
    # nothing outside app/db/session.py needs to change.
    database_url: str = "sqlite:///./data/sahayak.db"

    # --- LLM -----------------------------------------------------------
    # "mock" runs the whole app with zero network calls (offline demo mode).
    llm_provider: str = "mock"
    anthropic_api_key: str = ""
    llm_model: str = "claude-sonnet-4-6"
    llm_timeout_seconds: int = 90

    # Task-specific sampling. Facts get low temperature, creative work gets more.
    temp_factual: float = 0.2
    temp_creative: float = 0.8

    # --- Retrieval -----------------------------------------------------
    embedding_dim: int = 512
    chunk_size_chars: int = 900
    chunk_overlap_chars: int = 150
    retrieval_top_k: int = 5

    # --- Privacy -------------------------------------------------------
    # Per-deployment salt for pseudonymising student identifiers.
    # In production this belongs in a secrets manager, not an env var.
    pseudonym_salt: str = "change-me-in-production"

    # --- Limits --------------------------------------------------------
    max_questions_per_request: int = 30
    generation_batch_size: int = 5


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
