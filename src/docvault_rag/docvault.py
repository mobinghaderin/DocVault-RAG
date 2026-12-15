"""Client for DocVault API (Project 1).

DocVault is the system of record and the identity provider: a caller's DocVault API key
both authenticates them here (via GET /v1/me) and is used to pull their documents, so
DocVault's own row-level security decides what can be indexed for whom.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

import httpx


class DocVaultError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class DocVaultAuthError(DocVaultError):
    pass


@dataclass(slots=True)
class Tenant:
    tenant_id: UUID
    name: str


@dataclass(slots=True)
class RemoteDocument:
    id: UUID
    title: str
    content: str
    tags: list[str]
    updated_at: datetime


class DocVaultClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 15.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._http = httpx.AsyncClient(base_url=base_url, timeout=timeout, transport=transport)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _get(self, path: str, api_key: str, params: dict | None = None) -> dict:
        try:
            r = await self._http.get(
                path, params=params, headers={"Authorization": f"Bearer {api_key}"}
            )
        except httpx.HTTPError as exc:
            raise DocVaultError(f"DocVault unreachable: {exc}") from exc
        if r.status_code == 401:
            raise DocVaultAuthError("invalid or revoked DocVault API key", 401)
        if r.status_code >= 400:
            raise DocVaultError(f"DocVault returned {r.status_code}", r.status_code)
        return r.json()

    async def me(self, api_key: str) -> Tenant:
        body = await self._get("/v1/me", api_key)
        return Tenant(tenant_id=UUID(body["tenant_id"]), name=body["name"])

    async def documents(
        self, api_key: str, *, page_size: int = 100
    ) -> AsyncIterator[RemoteDocument]:
        cursor: str | None = None
        while True:
            params = {"limit": page_size, **({"cursor": cursor} if cursor else {})}
            page = await self._get("/v1/documents", api_key, params)
            for item in page["items"]:
                yield RemoteDocument(
                    id=UUID(item["id"]),
                    title=item["title"],
                    content=item["content"],
                    tags=item.get("tags", []),
                    updated_at=datetime.fromisoformat(item["updated_at"]),
                )
            cursor = page.get("next_cursor")
            if not cursor:
                return
