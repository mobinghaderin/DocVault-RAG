"""Command line: migrate, ingest files, search, ask, and run retrieval evals.

docvault-rag migrate
docvault-rag ingest docs/*.pdf --tenant <uuid>
docvault-rag search "how are refunds handled?" --tenant <uuid> --mode hybrid
docvault-rag ask "how are refunds handled?" --tenant <uuid>
docvault-rag eval --dataset scifact --chunking structure,recursive,fixed
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from pathlib import Path

from docvault_rag.config import get_settings
from docvault_rag.ingest.chunking import ChunkingConfig
from docvault_rag.ingest.parsers import UnsupportedDocumentError
from docvault_rag.ingest.pipeline import Ingestor
from docvault_rag.migrate import migrate
from docvault_rag.service import RAGService

LOCAL_TENANT = uuid.UUID("00000000-0000-0000-0000-000000000c11")


async def _ingest(args: argparse.Namespace) -> int:
    svc = await RAGService.create(get_settings(), use_default_reranker=False)
    failures = 0
    try:
        for path in args.paths:
            try:
                r = await svc.ingestor.ingest_bytes(
                    args.tenant, filename=path.name, data=path.read_bytes()
                )
                pages = f", {r.pages} pages" if r.pages else ""
                print(f"{r.status:9} {path.name}: {r.chunks} chunks{pages}")
            except UnsupportedDocumentError as exc:
                failures += 1
                print(f"skipped   {path.name}: {exc}", file=sys.stderr)
    finally:
        await svc.aclose()
    return 1 if failures else 0


async def _search(args: argparse.Namespace) -> int:
    svc = await RAGService.create(get_settings(), use_default_reranker=args.rerank)
    try:
        options = svc.search_options(
            mode=args.mode, k=args.k, rerank=args.rerank, rewrite=args.rewrite
        )
        result = await svc.retriever.search(args.tenant, args.query, options)
        if args.ask:
            answer = await svc.answerer.answer(args.query, result)
            print(answer.answer, "\n")
            for c in answer.citations:
                pages = f" p.{c.page_start}" if c.page_start else ""
                print(f"  [{c.n}] {c.title}{pages}")
            print(f"\n{answer.model}  ${answer.cost_usd:.5f}  {json.dumps(result.timings_ms)}")
            return 0
        if result.queries[1:] or result.hyde:
            print("rewrites:", result.queries[1:] or [result.hyde], "\n")
        for i, h in enumerate(result.hits, start=1):
            pages = f" p.{h.chunk.page_start}" if h.chunk.page_start else ""
            ranks = f"bm25={h.bm25_rank} vec={h.vector_rank}"
            print(f"{i:2}. {h.score:8.4f}  {h.chunk.context or h.chunk.title}{pages}  ({ranks})")
            print(f"    {h.chunk.content[:160]!r}")
        print("\ntimings ms:", json.dumps(result.timings_ms))
    finally:
        await svc.aclose()
    return 0


async def _eval(args: argparse.Namespace) -> int:
    from docvault_rag.evals.datasets import download_beir, load_beir
    from docvault_rag.evals.runner import (
        DEFAULT_CONFIGS,
        LLM_CONFIGS,
        evaluate,
        index_dataset,
        tenant_for,
        to_json,
        to_markdown,
    )

    settings = get_settings()
    path = args.dataset_path or download_beir(args.dataset, args.data_dir)
    dataset = load_beir(path, args.split, max_queries=args.max_queries)
    print(f"{dataset.name}: {len(dataset.corpus)} documents, {len(dataset.queries)} queries")

    svc = await RAGService.create(settings)
    results = []
    try:
        configs = list(DEFAULT_CONFIGS)
        if svc.retriever.reranker is None:
            configs = [c for c in configs if not c.options.rerank]
        if args.llm and svc.llm_available:
            configs += LLM_CONFIGS
        elif args.llm:
            print("no LLM provider key: skipping query-rewriting configurations")
        for strategy in args.chunking:
            chunking = ChunkingConfig(
                strategy, settings.chunk_max_tokens, settings.chunk_overlap_tokens
            )
            ingestor = Ingestor(svc.store, svc.embedder, chunking)
            tenant = tenant_for(dataset.name, chunking, svc.embedder.name)
            print(f"\n[{chunking.fingerprint}] indexing")
            await index_dataset(ingestor, dataset, tenant)
            for config in configs:
                started = time.perf_counter()
                r = await evaluate(svc.retriever, dataset, tenant, config, chunking=strategy)
                results.append(r)
                m = r.metrics
                print(
                    f"  {config.name:32} recall@10={m['recall@10']:.3f} mrr@10={m['mrr@10']:.3f} "
                    f"ndcg@10={m['ndcg@10']:.3f}  ({time.perf_counter() - started:.0f}s)"
                )
        meta = {
            "dataset": f"BEIR/{dataset.name} ({args.split})",
            "documents": len(dataset.corpus),
            "embedder": svc.embedder.name,
            "reranker": getattr(svc.retriever.reranker, "name", "none"),
            "rewrite_model": settings.rewrite_route if svc.llm_available else "n/a",
            "chunk_max_tokens": settings.chunk_max_tokens,
            "chunk_overlap_tokens": settings.chunk_overlap_tokens,
            "candidates": settings.candidate_pool,
            "rrf_k": settings.rrf_k,
            "date": time.strftime("%Y-%m-%d"),
        }
    finally:
        await svc.aclose()

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / dataset.name
    stem.with_suffix(".md").write_text(to_markdown(results, meta))
    stem.with_suffix(".json").write_text(to_json(results, meta))
    print(f"\n{to_markdown(results, meta)}\nwrote {stem}.md and {stem}.json")
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="docvault-rag")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("migrate", help="apply database migrations")

    p = sub.add_parser("ingest", help="index local files for a tenant")
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--tenant", type=uuid.UUID, default=LOCAL_TENANT)

    for name in ("search", "ask"):
        p = sub.add_parser(name, help=f"{name} a tenant's documents")
        p.add_argument("query")
        p.add_argument("--tenant", type=uuid.UUID, default=LOCAL_TENANT)
        p.add_argument("--mode", choices=["bm25", "vector", "hybrid"], default="hybrid")
        p.add_argument("--k", type=int, default=5)
        p.add_argument("--no-rerank", dest="rerank", action="store_false")
        p.add_argument("--rewrite", choices=["none", "multi", "hyde"], default="none")
        p.set_defaults(ask=name == "ask")

    p = sub.add_parser("eval", help="measure retrieval quality on a BEIR dataset")
    p.add_argument("--dataset", default="scifact", help="BEIR dataset name to download")
    p.add_argument("--dataset-path", type=Path, help="use a local BEIR-format folder instead")
    p.add_argument("--data-dir", type=Path, default=Path(".data"))
    p.add_argument("--split", default="test")
    p.add_argument("--max-queries", type=int)
    p.add_argument(
        "--chunking",
        type=lambda s: [x.strip() for x in s.split(",") if x.strip()],
        default=["structure"],
        help="comma-separated strategies to compare",
    )
    p.add_argument("--no-llm", dest="llm", action="store_false", help="skip query-rewriting runs")
    p.add_argument("--out", type=Path, default=Path("evals/results"))

    args = parser.parse_args(argv)
    match args.command:
        case "migrate":
            applied = asyncio.run(migrate())
            print("Applied:", ", ".join(applied) if applied else "nothing (already up to date)")
            code = 0
        case "ingest":
            code = asyncio.run(_ingest(args))
        case "search" | "ask":
            code = asyncio.run(_search(args))
        case "eval":
            code = asyncio.run(_eval(args))
    sys.exit(code)


if __name__ == "__main__":
    main()
