"""Fixtures. Storage tests run against a real Postgres with pgvector, because RLS, the
BM25 SQL, triggers and the HNSW index are database behaviour a mock would not test.

Point TEST_DATABASE_URL / TEST_MIGRATION_DATABASE_URL at a throwaway database.
Everything else is offline: a hashing embedder, a word-overlap reranker, a scripted LLM
provider behind the real gateway, and DocVault mocked at the HTTP transport.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from collections.abc import Callable
from datetime import UTC, datetime

import asyncpg
import httpx
import pytest
from asgi_lifespan import LifespanManager
from llm_gateway import ChatRequest, ChatResponse, Gateway, Usage
from llm_gateway.types import StreamEnd, TextDelta

from docvault_rag.api.app import create_app
from docvault_rag.config import Settings
from docvault_rag.embeddings import HashingEmbedder
from docvault_rag.migrate import migrate
from docvault_rag.service import RAGService

DIM = 64


def make_settings(**overrides) -> Settings:
    base = dict(
        database_url=os.environ.get(
            "TEST_DATABASE_URL", "postgresql://rag_app:rag_app@localhost:5433/docvault_rag_test"
        ),
        migration_database_url=os.environ.get(
            "TEST_MIGRATION_DATABASE_URL", "postgresql://rag:rag@localhost:5433/docvault_rag_test"
        ),
        embedding_provider="hash",
        embedding_model="hash",
        embedding_dim=DIM,
        reranker="none",
        chunk_max_tokens=64,
        chunk_overlap_tokens=8,
        docvault_url="http://docvault",
    )
    return Settings(**(base | overrides))


# ---- offline stand-ins -------------------------------------------------------------------


class OverlapReranker:
    """Scores by query-word overlap: deterministic, and good enough to test reordering."""

    name = "overlap"

    async def score(self, query: str, passages: list[str]) -> list[float]:
        q = set(re.findall(r"\w+", query.lower()))
        return [len(q & set(re.findall(r"\w+", p.lower()))) / (len(q) or 1) for p in passages]


class ScriptedProvider:
    """An LLM provider whose reply is computed from the request by a test function."""

    name = "script"

    def __init__(self) -> None:
        self.reply: Callable[[ChatRequest], str] = lambda req: "Scripted answer [1]."
        self.requests: list[ChatRequest] = []

    async def aclose(self) -> None:
        return None

    def _respond(self, request: ChatRequest, model: str) -> ChatResponse:
        self.requests.append(request)
        text = self.reply(request)
        return ChatResponse(
            id="r1",
            provider=self.name,
            model=model,
            text=text,
            usage=Usage(input_tokens=100, output_tokens=20),
        )

    async def complete(self, request: ChatRequest, *, model: str) -> ChatResponse:
        return self._respond(request, model)

    async def stream(self, request: ChatRequest, *, model: str):
        response = self._respond(request, model)
        for word in response.text.split(" "):
            yield TextDelta(text=word + " ")
        yield StreamEnd(response=response)

    async def count_tokens(self, request: ChatRequest, *, model: str) -> int:
        return 100


@pytest.fixture
def llm() -> ScriptedProvider:
    return ScriptedProvider()


@pytest.fixture
def gateway(llm) -> Gateway:
    return Gateway({"script": llm}, {"default": ["script:big"], "fast": ["script:small"]})


# ---- database ----------------------------------------------------------------------------


@pytest.fixture(scope="session")
async def migrated() -> Settings:
    settings = make_settings()
    await migrate(settings)
    return settings


@pytest.fixture
async def owner_conn(migrated):
    """Owner connection (RLS does not apply to it). Empties the tables for each test."""
    conn = await asyncpg.connect(str(migrated.migration_database_url))
    await conn.execute("TRUNCATE documents, chunks, bm25_stats")
    yield conn
    await conn.close()


@pytest.fixture
async def service(owner_conn, migrated, gateway):
    svc = await RAGService.create(
        migrated, gateway=gateway, embedder=HashingEmbedder(DIM), reranker=OverlapReranker()
    )
    yield svc
    await svc.aclose()


@pytest.fixture
def tenant_a() -> uuid.UUID:
    return uuid.uuid4()


@pytest.fixture
def tenant_b() -> uuid.UUID:
    return uuid.uuid4()


# ---- DocVault mock + HTTP client ------------------------------------------------------------


class FakeDocVault:
    """Just enough of DocVault's API: /v1/me and paginated /v1/documents per API key."""

    def __init__(self) -> None:
        self.tenants: dict[str, tuple[str, str]] = {}  # key -> (tenant id, name)
        self.documents: dict[str, list[dict]] = {}  # key -> documents

    def add_tenant(self, key: str, name: str) -> str:
        tid = str(uuid.uuid4())
        self.tenants[key] = (tid, name)
        self.documents[key] = []
        return tid

    def add_document(self, key: str, title: str, content: str) -> str:
        doc = {
            "id": str(uuid.uuid4()),
            "title": title,
            "content": content,
            "tags": [],
            "created_at": datetime.now(UTC).isoformat(),
            "updated_at": datetime.now(UTC).isoformat(),
        }
        self.documents[key].append(doc)
        return doc["id"]

    def handler(self, request: httpx.Request) -> httpx.Response:
        key = request.headers.get("authorization", "").removeprefix("Bearer ")
        if key not in self.tenants:
            return httpx.Response(401, json={"detail": "invalid API key"})
        tid, name = self.tenants[key]
        if request.url.path == "/v1/me":
            return httpx.Response(
                200,
                json={"tenant_id": tid, "name": name, "documents_used": 0, "max_documents": 100},
            )
        if request.url.path == "/v1/documents":
            limit = int(request.url.params.get("limit", 20))
            start = int(request.url.params.get("cursor") or 0)
            docs = self.documents[key]
            page = docs[start : start + limit]
            nxt = str(start + limit) if start + limit < len(docs) else None
            return httpx.Response(200, content=json.dumps({"items": page, "next_cursor": nxt}))
        return httpx.Response(404, json={"detail": "not found"})


@pytest.fixture
def docvault() -> FakeDocVault:
    dv = FakeDocVault()
    dv.add_tenant("key-a", "acme")
    dv.add_tenant("key-b", "globex")
    return dv


@pytest.fixture
async def client(owner_conn, migrated, gateway, docvault):
    async def factory() -> RAGService:
        return await RAGService.create(
            migrated, gateway=gateway, embedder=HashingEmbedder(DIM), reranker=OverlapReranker()
        )

    app = create_app(
        migrated, service_factory=factory, docvault_transport=httpx.MockTransport(docvault.handler)
    )
    async with LifespanManager(app) as manager:
        transport = httpx.ASGITransport(app=manager.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


def auth(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}
