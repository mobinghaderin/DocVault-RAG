"""The eval harness end to end on a tiny BEIR-format dataset."""

import json
from pathlib import Path

from docvault_rag.evals.datasets import load_beir
from docvault_rag.evals.runner import (
    DEFAULT_CONFIGS,
    evaluate,
    index_dataset,
    tenant_for,
    to_json,
    to_markdown,
)
from docvault_rag.ingest.chunking import ChunkingConfig
from docvault_rag.ingest.pipeline import Ingestor

FIXTURE = Path(__file__).parent / "fixtures" / "mini-beir"


def test_load_beir_format():
    ds = load_beir(FIXTURE)
    assert len(ds.corpus) == 8 and len(ds.queries) == 4
    assert ds.qrels["q1"] == {"d1": 1, "d7": 1}
    assert ds.corpus["d2"][0] == "Statins and muscle pain"
    assert len(load_beir(FIXTURE, max_queries=2).queries) == 2


async def test_runner_indexes_once_and_scores_every_config(service):
    ds = load_beir(FIXTURE)
    chunking = ChunkingConfig("structure", 64, 8)
    ingestor = Ingestor(service.store, service.embedder, chunking)
    tenant = tenant_for(ds.name, chunking, service.embedder.name)
    logs: list[str] = []
    await index_dataset(ingestor, ds, tenant, log=logs.append)
    await index_dataset(ingestor, ds, tenant, log=logs.append)
    assert "indexed 8 new documents" in logs[-2] and "indexed 0 new documents" in logs[-1]

    results = [
        await evaluate(service.retriever, ds, tenant, c, chunking="structure")
        for c in DEFAULT_CONFIGS
    ]
    by_name = {r.config: r for r in results}
    assert by_name["bm25"].metrics["hit@5"] == 1.0
    assert by_name["bm25"].metrics["recall@20"] == 1.0
    for r in results:
        assert r.queries == 4
        assert all(0.0 <= v <= 1.0 for v in r.metrics.values())
        assert r.latency_ms_p95 >= r.latency_ms_p50 > 0

    meta = {"dataset": "mini", "documents": 8, "embedder": "hash", "reranker": "overlap"}
    table = to_markdown(results, meta)
    assert "| structure | hybrid + rerank |" in table
    assert json.loads(to_json(results, meta))["results"][0]["config"] == "bm25"
