"""Wiring: builds the pool, store, models and pipelines from settings.

Shared by the HTTP API and the CLI. Every component can be injected, which is how the
tests run the real pipeline with an offline embedder and the gateway's echo provider.
"""

from __future__ import annotations

from dataclasses import dataclass

import asyncpg
from llm_gateway import Gateway
from llm_gateway.api.app import build_gateway
from llm_gateway.config import Settings as GatewaySettings

from docvault_rag.answer import Answerer
from docvault_rag.config import Settings
from docvault_rag.db import create_pool
from docvault_rag.embeddings import Embedder, build_embedder
from docvault_rag.ingest.chunking import ChunkingConfig
from docvault_rag.ingest.pipeline import Ingestor
from docvault_rag.migrate import check_embedding_model
from docvault_rag.retrieval.rerank import CrossEncoderReranker, LLMReranker, Reranker
from docvault_rag.retrieval.retriever import Retriever, SearchOptions
from docvault_rag.retrieval.rewrite import QueryRewriter
from docvault_rag.store import ChunkStore


def build_reranker(settings: Settings, gateway: Gateway) -> Reranker | None:
    match settings.reranker:
        case "cross-encoder":
            return CrossEncoderReranker(settings.reranker_model)
        case "llm":
            return LLMReranker(gateway, route=settings.rewrite_route)
        case _:
            return None


@dataclass
class RAGService:
    settings: Settings
    pool: asyncpg.Pool
    store: ChunkStore
    embedder: Embedder
    gateway: Gateway
    ingestor: Ingestor
    retriever: Retriever
    answerer: Answerer
    _owns_gateway: bool = True

    @classmethod
    async def create(
        cls,
        settings: Settings,
        *,
        dsn: str | None = None,
        gateway: Gateway | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        use_default_reranker: bool = True,
    ) -> RAGService:
        pool = await create_pool(
            dsn or str(settings.database_url),
            min_size=settings.db_pool_min,
            max_size=settings.db_pool_max,
        )
        try:
            async with pool.acquire() as conn:
                await check_embedding_model(conn, settings)
        except Exception:
            await pool.close()
            raise
        owns_gateway = gateway is None
        gateway = gateway or build_gateway(GatewaySettings())
        embedder = embedder or build_embedder(settings)
        if reranker is None and use_default_reranker:
            reranker = build_reranker(settings, gateway)
        store = ChunkStore(pool, ef_search=settings.hnsw_ef_search)
        chunking = ChunkingConfig(
            strategy=settings.chunk_strategy,
            max_tokens=settings.chunk_max_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
        )
        rewriter = QueryRewriter(gateway, route=settings.rewrite_route)
        return cls(
            settings=settings,
            pool=pool,
            store=store,
            embedder=embedder,
            gateway=gateway,
            ingestor=Ingestor(store, embedder, chunking),
            retriever=Retriever(store, embedder, reranker=reranker, rewriter=rewriter),
            answerer=Answerer(
                gateway,
                route=settings.answer_route,
                min_relevance=settings.min_relevance if reranker is not None else None,
            ),
            _owns_gateway=owns_gateway,
        )

    def search_options(self, **overrides: object) -> SearchOptions:
        s = self.settings
        base = {"candidates": s.candidate_pool, "rerank_top_n": s.rerank_top_n, "rrf_k": s.rrf_k}
        return SearchOptions(**{**base, **overrides})  # type: ignore[arg-type]

    @property
    def llm_available(self) -> bool:
        """False when the gateway only has its offline echo provider."""
        return any(name != "echo" for name in self.gateway.providers)

    async def aclose(self) -> None:
        if self._owns_gateway:
            await self.gateway.aclose()
        if hasattr(self.embedder, "aclose"):
            await self.embedder.aclose()  # type: ignore[attr-defined]
        await self.pool.close()
