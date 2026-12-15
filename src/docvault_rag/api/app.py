"""FastAPI application."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from typing import Annotated
from uuid import UUID

import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from llm_gateway import Message
from llm_gateway.errors import BudgetExceededError, GatewayError

from docvault_rag import __version__
from docvault_rag.api.schemas import (
    AskIn,
    AskOut,
    DocumentOut,
    HitOut,
    IngestOut,
    Problem,
    SearchIn,
    SearchOut,
    SyncOut,
)
from docvault_rag.config import Settings, get_settings
from docvault_rag.docvault import DocVaultAuthError, DocVaultClient, DocVaultError
from docvault_rag.ingest.parsers import UnsupportedDocumentError
from docvault_rag.retrieval.retriever import SearchResult
from docvault_rag.service import RAGService

log = logging.getLogger("docvault_rag.api")
bearer = HTTPBearer(auto_error=False)


@dataclass(slots=True)
class Principal:
    tenant_id: UUID
    tenant_name: str
    api_key: str


class AuthCache:
    """Caches DocVault key -> tenant lookups briefly, keyed by a hash of the key."""

    def __init__(self, ttl_s: float) -> None:
        self.ttl = ttl_s
        self._entries: dict[str, tuple[float, UUID, str]] = {}

    def get(self, key: str) -> tuple[UUID, str] | None:
        entry = self._entries.get(hashlib.sha256(key.encode()).hexdigest())
        if entry and entry[0] > time.monotonic():
            return entry[1], entry[2]
        return None

    def put(self, key: str, tenant_id: UUID, name: str) -> None:
        if len(self._entries) > 10_000:
            self._entries.clear()
        self._entries[hashlib.sha256(key.encode()).hexdigest()] = (
            time.monotonic() + self.ttl,
            tenant_id,
            name,
        )


# ---- dependencies --------------------------------------------------------------------------


async def principal(
    request: Request, creds: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]
) -> Principal:
    if creds is None or creds.scheme.lower() != "bearer":
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing bearer DocVault API key")
    key = creds.credentials
    cache: AuthCache = request.app.state.auth_cache
    if cached := cache.get(key):
        return Principal(cached[0], cached[1], key)
    try:
        tenant = await request.app.state.docvault.me(key)
    except DocVaultAuthError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, str(exc)) from exc
    except DocVaultError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
    cache.put(key, tenant.tenant_id, tenant.name)
    return Principal(tenant.tenant_id, tenant.name, key)


Caller = Annotated[Principal, Depends(principal)]


def rag(request: Request) -> RAGService:
    return request.app.state.rag


Rag = Annotated[RAGService, Depends(rag)]


def create_app(
    settings: Settings | None = None,
    *,
    service_factory: Callable[[], Awaitable[RAGService]] | None = None,
    docvault_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.rag = await (
            service_factory() if service_factory else RAGService.create(settings)
        )
        app.state.docvault = DocVaultClient(
            settings.docvault_url, timeout=settings.docvault_timeout_s, transport=docvault_transport
        )
        app.state.auth_cache = AuthCache(settings.auth_cache_ttl_s)
        try:
            yield
        finally:
            await app.state.docvault.aclose()
            await app.state.rag.aclose()

    app = FastAPI(
        title="DocVault RAG",
        version=__version__,
        description="Hybrid retrieval and cited answers over DocVault documents.",
        lifespan=lifespan,
        responses={401: {"model": Problem}},
    )

    @app.exception_handler(BudgetExceededError)
    async def _budget(_: Request, exc: BudgetExceededError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=429)

    @app.exception_handler(GatewayError)
    async def _gateway(_: Request, exc: GatewayError) -> JSONResponse:
        log.warning("LLM gateway error: %s", exc)
        return JSONResponse({"detail": f"LLM provider error: {exc}"}, status_code=502)

    # ---- health ------------------------------------------------------------------------

    @app.get("/health", tags=["health"])
    async def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/health/ready", tags=["health"])
    async def ready(svc: Rag) -> dict:
        async with svc.pool.acquire() as conn:
            meta = dict(await conn.fetch("SELECT key, value FROM index_meta"))
        return {
            "status": "ready",
            "embedding_model": meta.get("embedding_model"),
            "llm": svc.llm_available,
        }

    # ---- documents ---------------------------------------------------------------------

    @app.post(
        "/v1/documents",
        response_model=IngestOut,
        status_code=status.HTTP_201_CREATED,
        tags=["documents"],
        responses={413: {"model": Problem}, 422: {"model": Problem}},
    )
    async def upload(
        caller: Caller,
        svc: Rag,
        file: Annotated[UploadFile, File(description="PDF, Markdown, HTML or plain text")],
        title: Annotated[str | None, Form(max_length=200)] = None,
    ) -> JSONResponse:
        data = await file.read(svc.settings.max_upload_bytes + 1)
        if len(data) > svc.settings.max_upload_bytes:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "file too large")
        try:
            result = await svc.ingestor.ingest_bytes(
                caller.tenant_id,
                filename=file.filename or "upload",
                data=data,
                mime_type=file.content_type,
                title=title,
            )
        except UnsupportedDocumentError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        code = status.HTTP_201_CREATED if result.status == "created" else status.HTTP_200_OK
        return JSONResponse(IngestOut(**asdict(result)).model_dump(mode="json"), status_code=code)

    @app.get("/v1/documents", response_model=list[DocumentOut], tags=["documents"])
    async def list_documents(caller: Caller, svc: Rag, limit: int = 100) -> list[DocumentOut]:
        docs = await svc.store.list_documents(caller.tenant_id, limit=min(max(limit, 1), 500))
        return [DocumentOut(**asdict(d)) for d in docs]

    @app.delete("/v1/documents/{document_id}", status_code=204, tags=["documents"])
    async def delete_document(document_id: UUID, caller: Caller, svc: Rag) -> None:
        if not await svc.store.delete_document(caller.tenant_id, document_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")

    @app.post("/v1/sync/docvault", response_model=SyncOut, tags=["documents"])
    async def sync_docvault(caller: Caller, svc: Rag, request: Request) -> SyncOut:
        """Index the caller's DocVault documents. Unchanged documents are skipped by
        fingerprint, and documents deleted in DocVault are removed from the index."""
        client: DocVaultClient = request.app.state.docvault
        out = SyncOut()
        seen: set[str] = set()
        try:
            async for doc in client.documents(caller.api_key):
                ref = str(doc.id)
                seen.add(ref)
                if not doc.content.strip():
                    continue
                try:
                    result = await svc.ingestor.ingest_bytes(
                        caller.tenant_id,
                        filename=f"{doc.title}.md",
                        data=doc.content.encode(),
                        source="docvault",
                        source_ref=ref,
                        mime_type="text/markdown",
                        title=doc.title,
                    )
                except UnsupportedDocumentError:
                    out.failed.append(ref)
                    continue
                setattr(out, result.status, getattr(out, result.status) + 1)
        except DocVaultAuthError as exc:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, str(exc)) from exc
        except DocVaultError as exc:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
        for d in await svc.store.list_documents(caller.tenant_id, limit=100_000):
            if d.source == "docvault" and d.source_ref not in seen:
                await svc.store.delete_document(caller.tenant_id, d.id)
                out.removed += 1
        return out

    # ---- retrieval and answers -------------------------------------------------------------

    def _needs_llm(svc: RAGService, body: SearchIn) -> None:
        if (body.rewrite != "none" or body.history) and not svc.llm_available:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "query rewriting needs an LLM provider key on the server",
            )

    async def _search(svc: RAGService, caller: Principal, body: SearchIn) -> SearchResult:
        _needs_llm(svc, body)
        options = svc.search_options(
            mode=body.mode, k=body.k, rerank=body.rerank, rewrite=body.rewrite
        )
        history = [Message(role=t.role, content=t.content) for t in body.history]
        return await svc.retriever.search(caller.tenant_id, body.query, options, history=history)

    @app.post("/v1/search", response_model=SearchOut, tags=["retrieval"])
    async def search(body: SearchIn, caller: Caller, svc: Rag) -> SearchOut:
        return _search_out(await _search(svc, caller, body))

    @app.post("/v1/ask", response_model=AskOut, tags=["retrieval"])
    async def ask(body: AskIn, caller: Caller, svc: Rag):
        result = await _search(svc, caller, body)
        retrieval = _search_out(result)
        if not body.stream:
            answer = await svc.answerer.answer(body.query, result, caller=str(caller.tenant_id))
            return AskOut(**asdict(answer), retrieval=retrieval)

        async def events() -> AsyncIterator[str]:
            yield _sse("retrieval", retrieval.model_dump(mode="json"))
            try:
                async for event in svc.answerer.stream(
                    body.query, result, caller=str(caller.tenant_id)
                ):
                    if event["type"] == "delta":
                        yield _sse("delta", {"text": event["text"]})
                    else:
                        done = asdict(event["answer"])
                        yield _sse("done", json.loads(json.dumps(done, default=str)))
            except GatewayError as exc:
                yield _sse("error", {"detail": str(exc)})

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/v1/stats", tags=["retrieval"])
    async def stats(caller: Caller, svc: Rag) -> dict:
        return {"tenant": caller.tenant_name, **await svc.store.stats(caller.tenant_id)}

    return app


def _search_out(result: SearchResult) -> SearchOut:
    return SearchOut(
        query=result.query,
        queries=result.queries,
        hyde=result.hyde,
        timings_ms=result.timings_ms,
        hits=[
            HitOut(
                chunk_id=h.chunk.id,
                document_id=h.chunk.document_id,
                title=h.chunk.title,
                context=h.chunk.context,
                content=h.chunk.content,
                page_start=h.chunk.page_start,
                page_end=h.chunk.page_end,
                score=h.score,
                bm25_rank=h.bm25_rank,
                vector_rank=h.vector_rank,
                fused_rank=h.fused_rank,
                rerank_score=h.rerank_score,
            )
            for h in result.hits
        ],
    )


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def app_factory() -> FastAPI:
    return create_app()
