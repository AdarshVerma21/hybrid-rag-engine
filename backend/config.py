"""Application configuration loaded from environment variables via Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized typed configuration for the Hybrid RAG Engine."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # App
    app_name: str = "hybrid-rag-engine"
    environment: str = "development"
    log_level: str = "INFO"
    backend_url: str = "http://localhost:8000"

    # Security & Rate Limiting
    api_key: str | None = None
    rate_limit_per_minute: int = Field(default=60, ge=1)
    default_tenant_id: str = "default"
    prompt_injection_guard: bool = True

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "hybrid_rag_docs"
    qdrant_api_key: str | None = None

    # Redis Semantic Cache
    redis_url: str = "redis://localhost:6379/0"
    semantic_cache_enabled: bool = True
    semantic_cache_threshold: float = Field(default=0.95, ge=0.0, le=1.0)
    semantic_cache_ttl_seconds: int = Field(default=86400, ge=60)
    semantic_cache_index: str = "rag_semantic_cache"

    # Local persistent storage
    bm25_index_path: str = "./data/bm25/bm25_index.pkl"
    upload_dir: str = "./data/uploads"

    # Models
    embedding_model: str = "BAAI/bge-large-en-v1.5"
    embedding_dim: int = 1024
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_device: str = "cpu"

    # Retrieval & Abstention Gate
    rrf_k: int = Field(default=60, ge=1)
    top_k_per_retriever: int = Field(default=25, ge=1)
    rerank_top_n: int = Field(default=25, ge=1)
    final_top_k: int = Field(default=5, ge=1)
    abstention_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    multi_query_count: int = Field(default=2, ge=0, le=5)

    # Chunking
    chunk_max_tokens: int = Field(default=512, ge=64)
    chunk_overlap_tokens: int = Field(default=64, ge=0)

    # LiteLLM Failover Routing (works with Gemini, Groq, Ollama, OpenAI, Anthropic)
    primary_llm_model: str = "gemini/gemini-3.8-flash"
    fallback_llm_models: str = "groq/llama-3.3-70b-versatile,ollama/llama3.2"
    llm_api_base: str | None = None
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=64)
    llm_timeout_seconds: int = Field(default=30, ge=5)

    # Evaluation CI Gate
    eval_min_faithfulness: float = Field(default=0.85, ge=0.0, le=1.0)
    eval_min_abstention_precision: float = Field(default=0.85, ge=0.0, le=1.0)

    @field_validator("qdrant_api_key", "llm_api_base", "api_key", mode="before")
    @classmethod
    def empty_str_to_none(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @property
    def fallback_models_list(self) -> List[str]:
        """Return fallback model names as a clean list."""
        return [m.strip() for m in self.fallback_llm_models.split(",") if m.strip()]

    @property
    def model_chain(self) -> List[str]:
        """Return ordered primary + fallback model chain."""
        return [self.primary_llm_model, *self.fallback_models_list]

    @property
    def bm25_path(self) -> Path:
        return Path(self.bm25_index_path)

    @property
    def uploads_path(self) -> Path:
        return Path(self.upload_dir)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
