"""
Core configuration for AI Career Copilot.
Loads all settings from environment variables with Pydantic BaseSettings.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from .env file."""

    # ── App ──────────────────────────────────────────────
    app_name: str = "AI Career Copilot"
    debug: bool = True
    cors_origins: str = "http://localhost:3000"

    # ── Database (PostgreSQL + pgvector) ─────────────────
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/career_copilot"

    # ── Neo4j Graph DB ───────────────────────────────────
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password"

    # ── JWT Auth ─────────────────────────────────────────
    jwt_secret_key: str = "change-this-in-production"
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 1440  # 24 hours

    # ── OpenAI ───────────────────────────────────────────
    openai_api_key: str = ""

    # ── LLM Models ───────────────────────────────────────
    llm_chat_model: str = "gpt-4o"
    llm_extraction_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536

    # ── Memory Configuration ─────────────────────────────
    memory_token_budget: int = 800
    memory_decay_rate: float = 0.95
    memory_archive_threshold: float = 0.1
    memory_max_retrieval_candidates: int = 20
    memory_top_k_final: int = 5

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",")]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
