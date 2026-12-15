"""Embedding providers behind one async interface.

- fastembed: local ONNX models (default BAAI/bge-small-en-v1.5, 384 dims). No API key,
  runs on CPU; the model downloads once on first use.
- openai / voyage: hosted models over HTTP, batched, with retries on 429/5xx.
- hash: deterministic feature hashing of words and character trigrams. Not semantic, but
  free, instant and stable, so tests and CI can exercise the full pipeline offline.

Vectors are L2-normalised so cosine similarity is a dot product. Queries and passages go
through separate methods because asymmetric models (bge, Voyage, E5) embed them
differently.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from typing import Any, Protocol

import httpx
import numpy as np

from docvault_rag.config import Settings

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str
    dim: int

    async def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    async def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


class HashingEmbedder:
    """Signed feature hashing (the "hashing trick") over words and char trigrams."""

    _WORD = re.compile(r"\w+")

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"hash:{dim}"

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        words = self._WORD.findall(text.lower())
        features = words + [f"#{w[i : i + 3]}" for w in words for i in range(max(1, len(w) - 2))]
        for feature in features:
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            vec[value % self.dim] += 1.0 if (value >> 63) & 1 else -1.0
        return vec

    async def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalise(np.stack([self._vector(t) for t in texts]))

    async def embed_query(self, text: str) -> np.ndarray:
        return (await self.embed_documents([text]))[0]


class FastEmbedEmbedder:
    """Local ONNX embedding model via fastembed (optional dependency: `.[local]`)."""

    def __init__(self, model: str, dim: int, *, batch_size: int = 64) -> None:
        self.name = f"fastembed:{model}"
        self.dim = dim
        self._model_name = model
        self._batch_size = batch_size
        self._model: Any = None
        self._lock = asyncio.Lock()

    async def _load(self) -> Any:
        async with self._lock:
            if self._model is None:
                try:
                    from fastembed import TextEmbedding
                except ImportError as exc:  # pragma: no cover - depends on extras
                    raise RuntimeError("install the 'local' extra: uv sync --extra local") from exc
                self._model = await asyncio.to_thread(TextEmbedding, self._model_name)
        return self._model

    async def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        model = await self._load()
        # ONNX inference is CPU-bound: keep it off the event loop.
        vectors = await asyncio.to_thread(
            lambda: list(model.passage_embed(texts, batch_size=self._batch_size))
        )
        return _normalise(np.stack(vectors))

    async def embed_query(self, text: str) -> np.ndarray:
        model = await self._load()
        vectors = await asyncio.to_thread(lambda: list(model.query_embed([text])))
        return _normalise(np.stack(vectors))[0]


class _HTTPEmbedder:
    """Shared batching and retry logic for hosted embedding APIs."""

    url: str
    max_batch: int = 128

    def __init__(self, model: str, dim: int, api_key: str, *, timeout: float = 30.0) -> None:
        self.name = f"{type(self).__name__}:{model}"
        self.dim = dim
        self.model = model
        self._client = httpx.AsyncClient(
            timeout=timeout, headers={"Authorization": f"Bearer {api_key}"}
        )

    def _payload(self, texts: list[str], *, query: bool) -> dict[str, Any]:
        raise NotImplementedError

    async def _post(self, payload: dict[str, Any], attempts: int = 4) -> list[list[float]]:
        for attempt in range(attempts):
            response = await self._client.post(self.url, json=payload)
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == attempts - 1:
                    response.raise_for_status()
                delay = float(response.headers.get("retry-after", 2**attempt))
                log.warning("embedding API %s, retrying in %.1fs", response.status_code, delay)
                await asyncio.sleep(min(delay, 30.0))
                continue
            response.raise_for_status()
            data = sorted(response.json()["data"], key=lambda d: d["index"])
            return [d["embedding"] for d in data]
        raise AssertionError("unreachable")

    async def _embed(self, texts: list[str], *, query: bool) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out: list[list[float]] = []
        for i in range(0, len(texts), self.max_batch):
            out.extend(await self._post(self._payload(texts[i : i + self.max_batch], query=query)))
        return _normalise(np.array(out))

    async def embed_documents(self, texts: list[str]) -> np.ndarray:
        return await self._embed(texts, query=False)

    async def embed_query(self, text: str) -> np.ndarray:
        return (await self._embed([text], query=True))[0]

    async def aclose(self) -> None:
        await self._client.aclose()


class OpenAIEmbedder(_HTTPEmbedder):
    url = "https://api.openai.com/v1/embeddings"

    def _payload(self, texts: list[str], *, query: bool) -> dict[str, Any]:
        # text-embedding-3 models can be shortened to `dimensions` without retraining.
        return {"model": self.model, "input": texts, "dimensions": self.dim}


class VoyageEmbedder(_HTTPEmbedder):
    url = "https://api.voyageai.com/v1/embeddings"

    def _payload(self, texts: list[str], *, query: bool) -> dict[str, Any]:
        return {
            "model": self.model,
            "input": texts,
            "input_type": "query" if query else "document",
            "output_dimension": self.dim,
        }


def build_embedder(settings: Settings) -> Embedder:
    match settings.embedding_provider:
        case "hash":
            return HashingEmbedder(settings.embedding_dim)
        case "fastembed":
            return FastEmbedEmbedder(
                settings.embedding_model,
                settings.embedding_dim,
                batch_size=settings.embedding_batch_size,
            )
        case "openai":
            if not settings.openai_api_key:
                raise ValueError("EMBEDDING_PROVIDER=openai needs OPENAI_API_KEY")
            return OpenAIEmbedder(
                settings.embedding_model,
                settings.embedding_dim,
                settings.openai_api_key.get_secret_value(),
            )
        case "voyage":
            if not settings.voyage_api_key:
                raise ValueError("EMBEDDING_PROVIDER=voyage needs VOYAGE_API_KEY")
            return VoyageEmbedder(
                settings.embedding_model,
                settings.embedding_dim,
                settings.voyage_api_key.get_secret_value(),
            )
    raise ValueError(f"unknown embedding provider {settings.embedding_provider!r}")
