"""Storage, BM25 correctness, vector search, idempotent ingestion and tenant isolation."""

import math

import asyncpg
import numpy as np
import pytest

from docvault_rag.migrate import EmbeddingMismatchError, check_embedding_model
from tests.conftest import make_settings

CORPUS = {
    "refunds.md": "# Refund policy\n\nCustomers can request a refund within 14 days of purchase.\n\n"
    "## Exceptions\n\nGift cards and sale items are not refundable.",
    "shipping.md": "# Shipping\n\nOrders ship within two business days. Express shipping costs extra.",
    "security.md": "# Security\n\nAll data is encrypted at rest. Refund requests are logged for audit.",
    "hiring.md": "# Hiring\n\nThe hiring process has three interviews and a take-home exercise.",
}


async def _ingest_corpus(service, tenant):
    for name, text in CORPUS.items():
        await service.ingestor.ingest_bytes(tenant, filename=name, data=text.encode())


async def _reference_bm25(conn, query, k1=1.2, b=0.75):
    """Okapi BM25 in Python over the same Postgres lexemes, to check the SQL."""
    q = {
        r["lexeme"]
        for r in await conn.fetch("SELECT lexeme FROM unnest(to_tsvector('english', $1))", query)
    }
    rows = await conn.fetch("SELECT id, tsv_length, (unnest(tsv)).* FROM chunks")
    docs: dict[int, dict] = {}
    for r in rows:
        d = docs.setdefault(r["id"], {"len": r["tsv_length"], "tf": {}})
        d["tf"][r["lexeme"]] = len(r["positions"])
    n = await conn.fetchval("SELECT count(*) FROM chunks")
    avgdl = sum(d["len"] for d in docs.values()) / n
    df = {t: sum(t in d["tf"] for d in docs.values()) for t in q}
    scores = {}
    for cid, d in docs.items():
        s = sum(
            math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            * d["tf"][t]
            * (k1 + 1)
            / (d["tf"][t] + k1 * (1 - b + b * d["len"] / avgdl))
            for t in q
            if t in d["tf"]
        )
        if s > 0:
            scores[cid] = s
    return scores


async def test_bm25_sql_matches_reference_implementation(service, tenant_a, owner_conn):
    await _ingest_corpus(service, tenant_a)
    for query in [
        "refund within 14 days",
        "shipping costs",
        "encrypted data audit",
        "nothing-matches-this",
    ]:
        got = dict(await service.store.bm25_search(tenant_a, query, 50))
        want = await _reference_bm25(owner_conn, query)
        assert got.keys() == want.keys(), query
        for cid, score in want.items():
            assert got[cid] == pytest.approx(score, rel=1e-9)


async def test_bm25_ranks_the_obvious_document_first(service, tenant_a):
    await _ingest_corpus(service, tenant_a)
    hits = await service.store.bm25_search(tenant_a, "Are gift cards refundable?", 5)
    chunks = await service.store.get_chunks(tenant_a, [cid for cid, _ in hits])
    top = chunks[hits[0][0]]
    assert top.source_ref == "refunds.md" and "Gift cards" in top.content
    assert top.context == "Refund policy > Exceptions"


async def test_bm25_handles_quotes_and_backslashes(service, tenant_a):
    await service.ingestor.ingest_bytes(
        tenant_a, filename="x.txt", data=b"O'Brien wrote C:\\temp\\file notes"
    )
    assert await service.store.bm25_search(tenant_a, "O'Brien C:\\temp\\file '' \\", 5)


async def test_vector_search_returns_nearest_first(service, tenant_a):
    await _ingest_corpus(service, tenant_a)
    q = await service.embedder.embed_query("three interviews and a take-home exercise")
    hits = await service.store.vector_search(tenant_a, q, 3)
    chunks = await service.store.get_chunks(tenant_a, [cid for cid, _ in hits])
    assert chunks[hits[0][0]].source_ref == "hiring.md"
    assert hits[0][1] >= hits[1][1] >= hits[2][1]


async def test_ingestion_is_idempotent_and_replaces_atomically(service, tenant_a, owner_conn):
    first = await service.ingestor.ingest_bytes(
        tenant_a, filename="a.md", data=b"# A\n\nVersion one text."
    )
    again = await service.ingestor.ingest_bytes(
        tenant_a, filename="a.md", data=b"# A\n\nVersion one text."
    )
    assert (first.status, again.status) == ("created", "unchanged")
    updated = await service.ingestor.ingest_bytes(
        tenant_a, filename="a.md", data=b"# A\n\nVersion two, longer text here."
    )
    assert updated.status == "updated" and updated.document_id == first.document_id
    contents = [r["content"] for r in await owner_conn.fetch("SELECT content FROM chunks")]
    assert contents == ["Version two, longer text here."]


async def test_bm25_stats_stay_exact_through_updates_and_deletes(
    service, tenant_a, tenant_b, owner_conn
):
    await _ingest_corpus(service, tenant_a)
    await _ingest_corpus(service, tenant_b)
    await service.ingestor.ingest_bytes(
        tenant_a, filename="refunds.md", data=b"# Refunds\n\nChanged."
    )
    docs = await service.store.list_documents(tenant_a)
    await service.store.delete_document(
        tenant_a, next(d.id for d in docs if d.source_ref == "hiring.md")
    )
    rows = await owner_conn.fetch(
        """SELECT s.tenant_id, s.chunk_count, s.total_length, count(c.id) AS n, coalesce(sum(c.tsv_length), 0) AS len
           FROM bm25_stats s LEFT JOIN chunks c USING (tenant_id) GROUP BY 1, 2, 3"""
    )
    assert len(rows) == 2
    for r in rows:
        assert (r["chunk_count"], r["total_length"]) == (r["n"], r["len"])


async def test_tenants_cannot_see_each_others_chunks(service, tenant_a, tenant_b):
    await service.ingestor.ingest_bytes(
        tenant_a, filename="secret.md", data=b"# Secret\n\nProject Falcon launches in May."
    )
    assert await service.store.bm25_search(tenant_a, "Falcon", 5)
    assert await service.store.bm25_search(tenant_b, "Falcon", 5) == []
    q = await service.embedder.embed_query("Project Falcon")
    assert await service.store.vector_search(tenant_b, q, 5) == []
    assert await service.store.list_documents(tenant_b) == []


async def test_rls_holds_even_for_raw_sql_without_a_tenant_filter(service, tenant_a, migrated):
    await service.ingestor.ingest_bytes(tenant_a, filename="s.md", data=b"# S\n\nConfidential.")
    conn = await asyncpg.connect(str(migrated.database_url))
    try:
        # No app.tenant_id set: the app role sees nothing at all.
        assert await conn.fetchval("SELECT count(*) FROM chunks") == 0
        # Scoped to another tenant, a write into tenant A is rejected by WITH CHECK.
        async with conn.transaction():
            await conn.execute(
                "SELECT set_config('app.tenant_id', $1, true)",
                "00000000-0000-0000-0000-000000000001",
            )
            with pytest.raises(asyncpg.InsufficientPrivilegeError):
                await conn.execute(
                    "INSERT INTO documents (tenant_id, source, source_ref, title, mime_type, fingerprint) "
                    "VALUES ($1, 'upload', 'x', 'x', 'text/plain', 'x')",
                    tenant_a,
                )
    finally:
        await conn.close()


async def test_service_refuses_a_different_embedding_model(migrated, owner_conn):
    other = make_settings(
        embedding_provider="fastembed", embedding_model="other", embedding_dim=768
    )
    with pytest.raises(EmbeddingMismatchError, match="dim 64"):
        await check_embedding_model(owner_conn, other)


async def test_vector_dimension_is_enforced_by_postgres(service, tenant_a):
    from docvault_rag.ingest.types import Chunk

    with pytest.raises(asyncpg.DataError):
        await service.store.replace_document(
            tenant_a,
            source="upload",
            source_ref="bad",
            title="bad",
            mime_type="text/plain",
            page_count=None,
            fingerprint="x",
            chunks=[Chunk(0, "text", "", 1)],
            vectors=np.zeros((1, 3), dtype=np.float32),
        )
