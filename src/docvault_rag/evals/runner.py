"""Experiment runner: index a BEIR dataset once per chunking strategy, then measure every
retrieval configuration on the same queries.

Each chunking strategy gets its own tenant id, so strategies are isolated by the same
row-level security that isolates customers, and re-runs reuse the existing index (the
fingerprint check skips unchanged documents).
"""

from __future__ import annotations

import json
import statistics
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from docvault_rag.evals.datasets import EvalDataset
from docvault_rag.evals.metrics import dedupe, percentile, score_query
from docvault_rag.ingest.chunking import ChunkingConfig
from docvault_rag.ingest.parsers import parse_text
from docvault_rag.ingest.pipeline import Ingestor
from docvault_rag.retrieval.retriever import Retriever, SearchOptions

KS = (1, 5, 10, 20)


@dataclass(frozen=True, slots=True)
class RunConfig:
    name: str
    options: SearchOptions


DEFAULT_CONFIGS = [
    RunConfig("bm25", SearchOptions(mode="bm25", rerank=False)),
    RunConfig("vector", SearchOptions(mode="vector", rerank=False)),
    RunConfig("hybrid (RRF)", SearchOptions(mode="hybrid", rerank=False)),
    RunConfig("hybrid + rerank", SearchOptions(mode="hybrid", rerank=True)),
]
LLM_CONFIGS = [
    RunConfig(
        "hybrid + multi-query + rerank", SearchOptions(mode="hybrid", rerank=True, rewrite="multi")
    ),
    RunConfig("hybrid + HyDE + rerank", SearchOptions(mode="hybrid", rerank=True, rewrite="hyde")),
]


@dataclass(slots=True)
class RunResult:
    chunking: str
    config: str
    queries: int
    metrics: dict[str, float]
    latency_ms_p50: float
    latency_ms_p95: float
    per_query: dict[str, dict[str, float]] = field(default_factory=dict)


def tenant_for(dataset: str, chunking: ChunkingConfig, embedder: str) -> uuid.UUID:
    return uuid.uuid5(
        uuid.NAMESPACE_URL, f"docvault-rag-eval/{dataset}/{chunking.fingerprint}/{embedder}"
    )


async def index_dataset(
    ingestor: Ingestor,
    dataset: EvalDataset,
    tenant_id: uuid.UUID,
    log: Callable[[str], None] = print,
) -> None:
    docs = []
    for doc_id, (title, text) in dataset.corpus.items():
        parsed = parse_text(text, title or doc_id)
        docs.append((doc_id, parsed))
    started = time.perf_counter()
    last = [0.0]

    def progress(stage: str, done: int, total: int) -> None:
        if time.perf_counter() - last[0] > 10 or done == total:
            last[0] = time.perf_counter()
            log(f"  {stage}: {done}/{total} chunks")

    results = await ingestor.ingest_parsed_many(tenant_id, docs, progress=progress)
    new = sum(r.status != "unchanged" for r in results)
    chunks = sum(r.chunks for r in results)
    log(f"  indexed {new} new documents ({chunks} chunks) in {time.perf_counter() - started:.1f}s")


async def evaluate(
    retriever: Retriever,
    dataset: EvalDataset,
    tenant_id: uuid.UUID,
    config: RunConfig,
    *,
    chunking: str,
    doc_k: int = 20,
) -> RunResult:
    # Several chunks can come from one document, so ask for more chunks than documents.
    opts = config.options
    options = SearchOptions(
        mode=opts.mode,
        rerank=opts.rerank,
        rewrite=opts.rewrite,
        k=doc_k * 3,
        candidates=max(opts.candidates, doc_k * 5),
        rerank_top_n=max(opts.rerank_top_n, doc_k * 3),
        rrf_k=opts.rrf_k,
    )
    per_query: dict[str, dict[str, float]] = {}
    latencies: list[float] = []
    for qid, text in dataset.queries.items():
        result = await retriever.search(tenant_id, text, options)
        latencies.append(result.timings_ms["total"])
        ranked = dedupe([h.chunk.source_ref for h in result.hits])
        per_query[qid] = score_query(ranked, dataset.qrels[qid], KS)
    keys = next(iter(per_query.values())).keys() if per_query else []
    metrics = {k: round(statistics.fmean(q[k] for q in per_query.values()), 4) for k in keys}
    return RunResult(
        chunking=chunking,
        config=config.name,
        queries=len(per_query),
        metrics=metrics,
        latency_ms_p50=round(percentile(latencies, 50), 1),
        latency_ms_p95=round(percentile(latencies, 95), 1),
        per_query=per_query,
    )


COLUMNS = ("recall@5", "recall@10", "recall@20", "mrr@10", "ndcg@10")


def to_markdown(results: list[RunResult], meta: dict[str, Any]) -> str:
    lines = [
        f"### {meta['dataset']} ({results[0].queries if results else 0} queries, "
        f"{meta['documents']} documents)",
        "",
        f"Embeddings `{meta['embedder']}`, reranker `{meta['reranker']}`, "
        f"LLM route `{meta.get('rewrite_model', 'n/a')}`.",
        "",
        "| Chunking | Retrieval | " + " | ".join(COLUMNS) + " | p50 ms | p95 ms |",
        "|---|---|" + "---:|" * (len(COLUMNS) + 2),
    ]
    for r in results:
        cells = " | ".join(f"{r.metrics[c]:.3f}" for c in COLUMNS)
        latency = f"{r.latency_ms_p50:.0f} | {r.latency_ms_p95:.0f}"
        lines.append(f"| {r.chunking} | {r.config} | {cells} | {latency} |")
    return "\n".join(lines) + "\n"


def to_json(
    results: list[RunResult], meta: dict[str, Any], *, include_per_query: bool = False
) -> str:
    rows = []
    for r in results:
        row = asdict(r)
        if not include_per_query:
            row.pop("per_query")
        rows.append(row)
    return json.dumps({"meta": meta, "results": rows}, indent=2)
