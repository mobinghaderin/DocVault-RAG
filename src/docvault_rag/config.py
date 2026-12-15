"""Settings, read from environment variables (or a local `.env`)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, PostgresDsn, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

EmbeddingProvider = Literal["fastembed", "openai", "voyage", "hash"]
RerankerProvider = Literal["cross-encoder", "llm", "none"]
ChunkStrategy = Literal["fixed", "recursive", "structure", "semantic"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # The API connects as a low-privilege role that row-level security always applies to;
    # migrations run as the schema owner.
    database_url: PostgresDsn = PostgresDsn(
        "postgresql://rag_app:rag_app@localhost:5433/docvault_rag"
    )
    migration_database_url: PostgresDsn = PostgresDsn(
        "postgresql://rag:rag@localhost:5433/docvault_rag"
    )
    db_pool_min: int = 1
    db_pool_max: int = 10

    # Project 1: callers authenticate with their DocVault API key, and documents are
    # synced from DocVault with that same key, so DocVault decides who sees what.
    docvault_url: str = "http://localhost:8000"
    docvault_timeout_s: float = 15.0
    auth_cache_ttl_s: float = 60.0

    # Embeddings. The vector column's dimension is fixed at migration time and recorded in
    # the database; the service refuses to start if the configured model disagrees.
    embedding_provider: EmbeddingProvider = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_batch_size: int = 64
    openai_api_key: SecretStr | None = None
    voyage_api_key: SecretStr | None = None

    # Chunking.
    chunk_strategy: ChunkStrategy = "structure"
    chunk_max_tokens: int = 256
    chunk_overlap_tokens: int = 32

    # Retrieval.
    candidate_pool: int = Field(50, description="Hits taken from each retriever before fusion")
    rrf_k: int = 60
    hnsw_ef_search: int = 100
    reranker: RerankerProvider = "cross-encoder"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_top_n: int = 30

    # Generation goes through the LLM gateway (Project 3), used as a library.
    answer_route: str = "default"
    rewrite_route: str = "fast"
    answer_max_sources: int = 8
    # If set, abstain without calling the LLM when the best reranker score is below it.
    # Off by default: cross-encoder scores are logits and need calibrating per corpus.
    min_relevance: float | None = None

    max_upload_bytes: int = 20 * 1024 * 1024
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
