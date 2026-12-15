"""Ingestion pipeline: parse -> chunk -> embed -> store, idempotently.

A document's fingerprint covers its bytes, the chunking settings and the embedding model.
If it matches what is stored, ingestion returns early without parsing or embedding, so a
DocVault sync or a retried upload costs nothing for unchanged documents. Otherwise the
document's chunks are replaced in a single transaction: readers see the old version or
the new one, never a mix.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

import numpy as np

from docvault_rag.embeddings import Embedder
from docvault_rag.ingest.chunking import ChunkingConfig, chunk_document
from docvault_rag.ingest.parsers import parse
from docvault_rag.ingest.types import ParsedDocument
from docvault_rag.store import ChunkStore

log = logging.getLogger(__name__)

Status = Literal["created", "updated", "unchanged"]


@dataclass(slots=True)
class IngestResult:
    document_id: UUID | None
    status: Status
    title: str
    chunks: int
    pages: int | None


class Ingestor:
    def __init__(self, store: ChunkStore, embedder: Embedder, chunking: ChunkingConfig) -> None:
        self.store = store
        self.embedder = embedder
        self.chunking = chunking

    def fingerprint(self, data: bytes) -> str:
        h = hashlib.sha256(data)
        h.update(f"|{self.chunking.fingerprint}|{self.embedder.name}".encode())
        return h.hexdigest()

    async def ingest_bytes(
        self,
        tenant_id: UUID,
        *,
        filename: str,
        data: bytes,
        source: str = "upload",
        source_ref: str | None = None,
        mime_type: str | None = None,
        title: str | None = None,
    ) -> IngestResult:
        source_ref = source_ref or filename
        fingerprint = self.fingerprint(data)
        if await self.store.fingerprint(tenant_id, source, source_ref) == fingerprint:
            return IngestResult(None, "unchanged", title or filename, 0, None)

        doc = parse(filename, data, mime_type)
        if title:
            doc.title = title
        return await self._index(
            tenant_id, doc, source=source, source_ref=source_ref, fingerprint=fingerprint
        )

    async def _index(
        self,
        tenant_id: UUID,
        doc: ParsedDocument,
        *,
        source: str,
        source_ref: str,
        fingerprint: str,
    ) -> IngestResult:
        chunks = await chunk_document(doc, self.chunking, embed=self.embedder.embed_documents)
        vectors = await self.embedder.embed_documents([c.embedding_text() for c in chunks])
        doc_id, created = await self.store.replace_document(
            tenant_id,
            source=source,
            source_ref=source_ref,
            title=doc.title,
            mime_type=doc.mime_type,
            page_count=doc.page_count,
            fingerprint=fingerprint,
            chunks=chunks,
            vectors=vectors,
        )
        log.info("indexed %s (%d chunks) for tenant %s", source_ref, len(chunks), tenant_id)
        return IngestResult(
            doc_id, "created" if created else "updated", doc.title, len(chunks), doc.page_count
        )

    async def ingest_parsed_many(
        self,
        tenant_id: UUID,
        documents: list[tuple[str, ParsedDocument]],
        *,
        source: str = "upload",
        embed_batch: int = 512,
        concurrency: int = 4,
        progress: Callable[[str, int, int], None] | None = None,
    ) -> list[IngestResult]:
        """Bulk path for large corpora: chunk everything, embed in large batches, then write.

        Embedding one document at a time wastes most of a local model's batch throughput;
        this embeds across document boundaries and skips documents already indexed.
        """
        todo: list[tuple[str, ParsedDocument, str]] = []
        results: list[IngestResult] = []
        for ref, doc in documents:
            fp = self.fingerprint(doc.text.encode())
            if await self.store.fingerprint(tenant_id, source, ref) == fp:
                results.append(IngestResult(None, "unchanged", doc.title, 0, doc.page_count))
            else:
                todo.append((ref, doc, fp))

        chunked = [
            await chunk_document(doc, self.chunking, embed=self.embedder.embed_documents)
            for _, doc, _ in todo
        ]
        texts = [c.embedding_text() for chunks in chunked for c in chunks]
        vectors = []
        for i in range(0, len(texts), embed_batch):
            vectors.append(await self.embedder.embed_documents(texts[i : i + embed_batch]))
            if progress:
                progress("embed", min(i + embed_batch, len(texts)), len(texts))
        all_vectors = np.concatenate(vectors) if vectors else np.zeros((0, self.embedder.dim))

        semaphore = asyncio.Semaphore(concurrency)
        offsets = np.cumsum([0, *(len(c) for c in chunked)])

        async def write(i: int) -> IngestResult:
            ref, doc, fp = todo[i]
            async with semaphore:
                doc_id, created = await self.store.replace_document(
                    tenant_id,
                    source=source,
                    source_ref=ref,
                    title=doc.title,
                    mime_type=doc.mime_type,
                    page_count=doc.page_count,
                    fingerprint=fp,
                    chunks=chunked[i],
                    vectors=all_vectors[offsets[i] : offsets[i + 1]],
                )
            return IngestResult(
                doc_id,
                "created" if created else "updated",
                doc.title,
                len(chunked[i]),
                doc.page_count,
            )

        results += await asyncio.gather(*(write(i) for i in range(len(todo))))
        return results
