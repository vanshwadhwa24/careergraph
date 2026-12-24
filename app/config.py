"""Application settings, read from the environment (and .env in development)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "CareerGraph"

    # Postgres 14+ with the pgvector extension. See docker-compose.yml.
    database_url: str = "postgresql+psycopg://careergraph:careergraph@localhost:5432/careergraph"

    # Auth
    token_secret: str = "dev-secret-change-me"
    token_ttl_seconds: int = 86_400
    admin_token: str = ""

    # Embeddings. The dimension is baked into the jobs.embedding column,
    # so changing it needs a migration.
    embedding_provider: str = "local"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1"

    # LLM used by the conversational agent.
    llm_provider: str = "stub"
    llm_model: str = "gpt-4o-mini"

    # Requests allowed per minute per bearer token. Enough for a client
    # scrolling results, low enough that a runaway loop is stopped.
    rate_limit_per_minute: int = 120

    # Retrieval
    retrieval_candidates: int = 50
    rrf_k: int = 60

    # Ingestion
    remotive_base_url: str = "https://remotive.com/api/remote-jobs"
    jobicy_base_url: str = "https://jobicy.com/api/v2/remote-jobs"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
