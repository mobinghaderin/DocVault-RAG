"""HTTP request and response models."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, StringConstraints

Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: Annotated[str, StringConstraints(max_length=8000)]


class SearchIn(BaseModel):
    query: Query
    mode: Literal["bm25", "vector", "hybrid"] = "hybrid"
    k: int = Field(8, ge=1, le=50)
    rerank: bool = True
    rewrite: Literal["none", "multi", "hyde"] = "none"
    history: list[Turn] = Field(
        default_factory=list,
        max_length=20,
        description="Prior turns; the query is condensed against them",
    )


class AskIn(SearchIn):
    query: Query = Field(alias="question")
    stream: bool = False

    model_config = {"populate_by_name": True}


class HitOut(BaseModel):
    chunk_id: int
    document_id: UUID
    title: str
    context: str
    content: str
    page_start: int | None
    page_end: int | None
    score: float
    bm25_rank: int | None
    vector_rank: int | None
    fused_rank: int | None
    rerank_score: float | None


class SearchOut(BaseModel):
    query: str = Field(description="The query actually searched (after condensing)")
    queries: list[str] = Field(description="All queries run, including rewrites")
    hyde: str | None = None
    hits: list[HitOut]
    timings_ms: dict[str, float]


class CitationOut(BaseModel):
    n: int
    chunk_id: int
    document_id: UUID
    title: str
    page_start: int | None
    page_end: int | None
    snippet: str


class AskOut(BaseModel):
    answer: str
    citations: list[CitationOut]
    abstained: bool
    invalid_citations: list[int]
    model: str | None
    cost_usd: float
    input_tokens: int
    output_tokens: int
    retrieval: SearchOut


class IngestOut(BaseModel):
    document_id: UUID | None
    status: Literal["created", "updated", "unchanged"]
    title: str
    chunks: int
    pages: int | None


class DocumentOut(BaseModel):
    id: UUID
    source: str
    source_ref: str
    title: str
    mime_type: str
    page_count: int | None
    chunk_count: int
    created_at: datetime
    updated_at: datetime


class SyncOut(BaseModel):
    created: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    failed: list[str] = Field(default_factory=list)


class Problem(BaseModel):
    detail: str
