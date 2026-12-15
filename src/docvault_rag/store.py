"""Postgres storage: documents and chunks, vector search, and BM25 keyword search.

Everything runs inside a tenant-scoped transaction, so row-level security applies to
every query here, including the ANN index scan and the BM25 statistics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

import asyncpg
import numpy as np

from docvault_rag.db import tenant_transaction
from docvault_rag.ingest.types import Chunk

# Okapi BM25, computed exactly in SQL over Postgres full-text search.
#
# Candidate rows come from the GIN index (any query lexeme matches). Every chunk that
# contains a query term is a candidate, so document frequencies can be counted from the
# candidates themselves; N and the average length come from bm25_stats, which triggers
# keep exact. idf uses the Lucene form ln(1 + (N - df + 0.5) / (df + 0.5)), which is never
# negative.
BM25_SQL = """
WITH q AS (
    SELECT DISTINCT lexeme FROM unnest(to_tsvector('english', $1))
),
qt AS (
    SELECT string_agg(
               format('''%s''', replace(replace(lexeme, '\\', '\\\\'), '''', '''''')),
               ' | ')::tsquery AS query
    FROM q
),
stats AS (
    SELECT chunk_count::float8 AS n,
           total_length::float8 / greatest(chunk_count, 1) AS avgdl
    FROM bm25_stats
),
terms AS (
    SELECT c.id, c.tsv_length::float8 AS len, u.lexeme, cardinality(u.positions)::float8 AS tf
    FROM chunks c
    CROSS JOIN qt
    CROSS JOIN LATERAL unnest(c.tsv) AS u
    WHERE c.tsv @@ qt.query AND u.lexeme IN (SELECT lexeme FROM q)
),
df AS (
    SELECT lexeme, count(*)::float8 AS df FROM terms GROUP BY lexeme
)
SELECT t.id,
       sum(ln(1 + (s.n - df.df + 0.5) / (df.df + 0.5))
           * t.tf * ($3::float8 + 1)
           / (t.tf + $3::float8 * (1 - $4::float8 + $4::float8 * t.len / s.avgdl))) AS score
FROM terms t
JOIN df USING (lexeme)
CROSS JOIN stats s
GROUP BY t.id
ORDER BY score DESC, t.id
LIMIT $2
"""


@dataclass(slots=True)
class ChunkRecord:
    id: int
    document_id: UUID
    title: str
    source: str
    source_ref: str
    ordinal: int
    context: str
    content: str
    page_start: int | None
    page_end: int | None


@dataclass(slots=True)
class DocumentRecord:
    id: UUID
    source: str
    source_ref: str
    title: str
    mime_type: str
    page_count: int | None
    chunk_count: int
    created_at: datetime
    updated_at: datetime


class ChunkStore:
    def __init__(self, pool: asyncpg.Pool, *, ef_search: int = 100) -> None:
        self.pool = pool
        self.ef_search = ef_search
        self._iterative_scan: bool | None = None

    async def _supports_iterative_scan(self, conn: asyncpg.Connection) -> bool:
        if self._iterative_scan is None:
            version = await conn.fetchval(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            )
            major, minor = (int(x) for x in (version or "0.0").split(".")[:2])
            self._iterative_scan = (major, minor) >= (0, 8)
        return self._iterative_scan

    # ---- writes ---------------------------------------------------------------------------

    async def fingerprint(self, tenant_id: UUID, source: str, source_ref: str) -> str | None:
        async with tenant_transaction(self.pool, tenant_id) as conn:
            return await conn.fetchval(
                "SELECT fingerprint FROM documents WHERE source = $1 AND source_ref = $2",
                source,
                source_ref,
            )

    async def replace_document(
        self,
        tenant_id: UUID,
        *,
        source: str,
        source_ref: str,
        title: str,
        mime_type: str,
        page_count: int | None,
        fingerprint: str,
        chunks: Sequence[Chunk],
        vectors: np.ndarray,
    ) -> tuple[UUID, bool]:
        """Insert or fully replace a document's chunks atomically. Returns (id, created)."""
        if len(chunks) != len(vectors):
            raise ValueError("one vector per chunk")
        async with tenant_transaction(self.pool, tenant_id) as conn:
            row = await conn.fetchrow(
                """INSERT INTO documents
                       (tenant_id, source, source_ref, title, mime_type, page_count,
                        fingerprint, chunk_count)
                   VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                   ON CONFLICT (tenant_id, source, source_ref) DO UPDATE
                       SET title = excluded.title, mime_type = excluded.mime_type,
                           page_count = excluded.page_count, fingerprint = excluded.fingerprint,
                           chunk_count = excluded.chunk_count, updated_at = now()
                   RETURNING id, (xmax = 0) AS created""",
                tenant_id,
                source,
                source_ref,
                title,
                mime_type,
                page_count,
                fingerprint,
                len(chunks),
            )
            doc_id: UUID = row["id"]
            await conn.execute("DELETE FROM chunks WHERE document_id = $1", doc_id)
            # COPY would be faster but Postgres refuses it on tables with row-level
            # security; asyncpg pipelines executemany, so this is still one round trip.
            await conn.executemany(
                """INSERT INTO chunks (tenant_id, document_id, ordinal, context, content,
                                       page_start, page_end, token_count, embedding)
                   VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)""",
                [
                    (
                        tenant_id,
                        doc_id,
                        c.ordinal,
                        c.context,
                        c.content,
                        c.page_start,
                        c.page_end,
                        c.token_count,
                        vec,
                    )
                    for c, vec in zip(chunks, vectors, strict=True)
                ],
            )
            return doc_id, bool(row["created"])

    async def delete_document(self, tenant_id: UUID, document_id: UUID) -> bool:
        async with tenant_transaction(self.pool, tenant_id) as conn:
            status = await conn.execute("DELETE FROM documents WHERE id = $1", document_id)
        return status.endswith(" 1")

    # ---- reads ----------------------------------------------------------------------------

    async def list_documents(self, tenant_id: UUID, *, limit: int = 100) -> list[DocumentRecord]:
        async with tenant_transaction(self.pool, tenant_id) as conn:
            rows = await conn.fetch(
                """SELECT id, source, source_ref, title, mime_type, page_count, chunk_count,
                          created_at, updated_at
                   FROM documents ORDER BY updated_at DESC, id LIMIT $1""",
                limit,
            )
        return [DocumentRecord(**dict(r)) for r in rows]

    async def vector_search(
        self, tenant_id: UUID, query_vector: np.ndarray, k: int
    ) -> list[tuple[int, float]]:
        async with tenant_transaction(self.pool, tenant_id) as conn:
            # The HNSW scan returns ef_search candidates before the tenant filter applies.
            # Widen it, and on pgvector >= 0.8 keep scanning until k rows survive.
            await conn.execute(
                "SELECT set_config('hnsw.ef_search', $1, true)", str(max(self.ef_search, k))
            )
            if await self._supports_iterative_scan(conn):
                await conn.execute(
                    "SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)"
                )
            rows = await conn.fetch(
                """SELECT id, 1 - (embedding <=> $1) AS score
                   FROM chunks ORDER BY embedding <=> $1 LIMIT $2""",
                query_vector,
                k,
            )
        return [(r["id"], float(r["score"])) for r in rows]

    async def bm25_search(
        self, tenant_id: UUID, query: str, k: int, *, k1: float = 1.2, b: float = 0.75
    ) -> list[tuple[int, float]]:
        async with tenant_transaction(self.pool, tenant_id) as conn:
            rows = await conn.fetch(BM25_SQL, query, k, k1, b)
        return [(r["id"], float(r["score"])) for r in rows]

    async def get_chunks(self, tenant_id: UUID, ids: Sequence[int]) -> dict[int, ChunkRecord]:
        if not ids:
            return {}
        async with tenant_transaction(self.pool, tenant_id) as conn:
            rows = await conn.fetch(
                """SELECT c.id, c.document_id, d.title, d.source, d.source_ref, c.ordinal,
                          c.context, c.content, c.page_start, c.page_end
                   FROM chunks c JOIN documents d ON d.id = c.document_id
                   WHERE c.id = ANY($1::bigint[])""",
                list(ids),
            )
        return {r["id"]: ChunkRecord(**dict(r)) for r in rows}

    async def stats(self, tenant_id: UUID) -> dict[str, Any]:
        async with tenant_transaction(self.pool, tenant_id) as conn:
            row = await conn.fetchrow(
                """SELECT (SELECT count(*) FROM documents) AS documents,
                          coalesce((SELECT chunk_count FROM bm25_stats), 0) AS chunks"""
            )
        return dict(row)
