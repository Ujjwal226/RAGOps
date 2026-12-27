from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    database_url: str = "postgresql+psycopg://ragops:ragops@localhost:5432/ragops"

    # LLM Provider (Groq)
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"
    groq_timeout_seconds: int = 30

    # Application
    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"
    backend_url: str = "http://localhost:8000"

    # Embeddings & Reranking
    embedding_provider: str = "jina"
    jina_api_key: str = ""
    jina_timeout_seconds: int = 30
    jina_batch_size: int = 64
    embedding_model: str = "jina-embeddings-v3"
    embedding_dimension: int = 384
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    enable_reranker: bool = False

    # Chunking
    chunk_size: int = 500
    chunk_overlap: int = 50

    # Retrieval
    rag_top_k: int = 5
    retrieval_candidates_k: int = 20
    rrf_k: int = 60

    # Evaluation & CI/CD Quality Gate
    min_recall_at_k: float = 0.70
    min_mrr: float = 0.50
    eval_top_k: int = 5


@lru_cache
def get_settings() -> Settings:
    return Settings()
