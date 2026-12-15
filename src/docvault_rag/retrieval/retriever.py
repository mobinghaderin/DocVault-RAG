"""The retrieval pipeline.

    query ──► [condense] ──► [multi-query / HyDE]
                                   │
              ┌────────────────────┴────────────────────┐
         BM25 (Postgres FTS)                    vector (pgvector HNSW)
              └──────────────► RRF fusion ◄─────────────┘
                                   │
                         cross-encoder rerank
                                   │
                                top k

Every stage is optional so that the eval harness can measure what each one adds, and every
search returns a trace with per-stage timings and the queries actually run.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Literal
from uuid import UUID

from llm_gateway import Message

from docvault_rag.embeddings import Embedder
from docvault_rag.retrieval.fusion import reciprocal_rank_fusion
from docvault_rag.retrieval.rerank import Reranker
from docvault_rag.retrieval.rewrite import QueryRewriter
from docvault_rag.store import ChunkRecord, ChunkStore

Mode = Literal["bm25", "vector", "hybrid"]
Rewrite = Literal["none", "multi", "hyde"]


@dataclass(frozen=True, slots=True)
class SearchOptions:
    mode: Mode = "hybrid"
    k: int = 8
    rerank: bool = True
    rewrite: Rewrite = "none"
    candidates: int = 50
    rerank_top_n: int = 30
    rrf_k: int = 60


@dataclass(slots=True)
class Hit:
    chunk: ChunkRecord
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    fused_rank: int | None = None
    rerank_score: float | None = None


@dataclass(slots=True)
class SearchResult:
    query: str
    hits: list[Hit]
    queries: list[str] = field(default_factory=list)
    hyde: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)


class _Timer:
    def __init__(self, timings: dict[str, float], name: str) -> None:
        self.timings, self.name = timings, name

    def __enter__(self) -> None:
        self.start = time.perf_counter()

    def __exit__(self, *exc: object) -> None:
        self.timings[self.name] = round((time.perf_counter() - self.start) * 1000, 2)


class Retriever:
    def __init__(
        self,
        store: ChunkStore,
        embedder: Embedder,
        *,
        reranker: Reranker | None = None,
        rewriter: QueryRewriter | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.rewriter = rewriter

    async def search(
        self,
        tenant_id: UUID,
        query: str,
        options: SearchOptions | None = None,
        *,
        history: list[Message] | None = None,
    ) -> SearchResult:
        opts = options or SearchOptions()
        started = time.perf_counter()
        timings: dict[str, float] = {}
        result = SearchResult(query=query, hits=[], timings_ms=timings)

        if history and self.rewriter:
            with _Timer(timings, "condense"):
                query = await self.rewriter.condense(query, history)
            result.query = query
        queries = [query]
        vector_texts = [query]
        if opts.rewrite != "none":
            if self.rewriter is None:
                raise ValueError("query rewriting needs an LLM gateway")
            with _Timer(timings, "rewrite"):
                if opts.rewrite == "multi":
                    queries += await self.rewriter.multi_query(query)
                    vector_texts = list(queries)
                else:
                    result.hyde = await self.rewriter.hyde(query)
                    if result.hyde:
                        vector_texts = [result.hyde]
        result.queries = queries

        bm25_lists: list[list[int]] = []
        vector_lists: list[list[int]] = []
        with _Timer(timings, "retrieve"):
            tasks = []
            if opts.mode in ("bm25", "hybrid"):
                tasks += [self.store.bm25_search(tenant_id, q, opts.candidates) for q in queries]
            n_bm25 = len(tasks)
            if opts.mode in ("vector", "hybrid"):
                vectors = [await self.embedder.embed_query(t) for t in vector_texts]
                tasks += [self.store.vector_search(tenant_id, v, opts.candidates) for v in vectors]
            lists = await asyncio.gather(*tasks)
            bm25_lists = [[cid for cid, _ in hits] for hits in lists[:n_bm25]]
            vector_lists = [[cid for cid, _ in hits] for hits in lists[n_bm25:]]

        with _Timer(timings, "fuse"):
            fused = reciprocal_rank_fusion([*bm25_lists, *vector_lists], k=opts.rrf_k)
        bm25_rank = _ranks(bm25_lists[:1])
        vector_rank = _ranks(vector_lists[:1])

        use_reranker = opts.rerank and self.reranker is not None
        keep = opts.rerank_top_n if use_reranker else opts.k
        top = fused[: max(keep, opts.k)]
        records = await self.store.get_chunks(tenant_id, [cid for cid, _ in top])
        hits = [
            Hit(
                chunk=records[cid],
                score=score,
                bm25_rank=bm25_rank.get(cid),
                vector_rank=vector_rank.get(cid),
                fused_rank=i,
            )
            for i, (cid, score) in enumerate(top, start=1)
            if cid in records
        ]

        if use_reranker and hits:
            assert self.reranker is not None
            with _Timer(timings, "rerank"):
                scores = await self.reranker.score(query, [_passage(h.chunk) for h in hits])
            for hit, s in zip(hits, scores, strict=True):
                hit.rerank_score = hit.score = s
            hits.sort(key=lambda h: -h.score)

        result.hits = hits[: opts.k]
        timings["total"] = round((time.perf_counter() - started) * 1000, 2)
        return result


def _ranks(lists: list[list[int]]) -> dict[int, int]:
    return {cid: i for ranking in lists for i, cid in enumerate(ranking, start=1)}


def _passage(chunk: ChunkRecord) -> str:
    return f"{chunk.context}\n{chunk.content}" if chunk.context else chunk.content
