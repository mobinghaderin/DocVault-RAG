# DocVault RAG

[![CI](https://github.com/mobinghaderin/DocVault-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/mobinghaderin/DocVault-RAG/actions/workflows/ci.yml)
[![Retrieval eval](https://github.com/mobinghaderin/DocVault-RAG/actions/workflows/eval.yml/badge.svg)](https://github.com/mobinghaderin/DocVault-RAG/actions/workflows/eval.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Postgres](https://img.shields.io/badge/Postgres-pgvector-336791)

Retrieval-augmented generation over [DocVault](https://github.com/mobinghaderin/DocVault-API)
documents: PDF-aware ingestion, four chunking strategies, hybrid BM25 + vector search in
Postgres, cross-encoder reranking, LLM query rewriting, answers with verified citations,
and a retrieval benchmark that runs in CI.

LLM calls go through [LLM Gateway](https://github.com/mobinghaderin/LLM-Gateway) (used as a
library), so answers get its provider fallbacks, retries, cost tracking and budgets. Tenant
isolation is enforced by Postgres row-level security on every query, including vector and
keyword search.

## Results

Measured on [BEIR SciFact](https://github.com/beir-cellar/beir) (5,183 scientific abstracts,
300 test queries with expert relevance labels) by the [Retrieval eval](.github/workflows/eval.yml)
workflow, through the production pipeline: same parser, chunker, embedder and SQL. Local CPU
models: `bge-small-en-v1.5` embeddings, `ms-marco-MiniLM-L-6-v2` cross-encoder. Latency is
per query on a standard GitHub Actions runner, Postgres in the same job.

| Chunking | Retrieval | recall@5 | recall@10 | recall@20 | MRR@10 | nDCG@10 | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| structure | BM25 (SQL) | 0.758 | 0.822 | 0.856 | 0.646 | 0.684 | 192 | 756 |
| structure | vector (HNSW) | 0.772 | 0.852 | 0.884 | 0.691 | 0.726 | 11 | 15 |
| structure | hybrid (RRF) | 0.803 | 0.849 | 0.910 | 0.702 | 0.736 | 479 | 1373 |
| structure | hybrid + rerank | 0.774 | 0.841 | 0.885 | 0.679 | 0.712 | 1854 | 2940 |
| recursive | BM25 (SQL) | 0.757 | 0.815 | 0.855 | 0.646 | 0.682 | 474 | 1324 |
| recursive | vector (HNSW) | 0.774 | 0.852 | 0.881 | 0.689 | 0.724 | 12 | 16 |
| **recursive** | **hybrid (RRF)** | **0.804** | **0.862** | **0.910** | **0.708** | **0.742** | **482** | **1357** |
| recursive | hybrid + rerank | 0.784 | 0.839 | 0.888 | 0.683 | 0.715 | 1891 | 2949 |
| fixed | BM25 (SQL) | 0.753 | 0.819 | 0.860 | 0.650 | 0.686 | 96 | 490 |
| fixed | vector (HNSW) | 0.778 | 0.844 | 0.876 | 0.696 | 0.728 | 13 | 18 |
| fixed | hybrid (RRF) | 0.801 | 0.865 | 0.915 | 0.704 | 0.738 | 102 | 157 |
| fixed | hybrid + rerank | 0.780 | 0.836 | 0.888 | 0.685 | 0.715 | 1606 | 1860 |
| semantic | BM25 (SQL) | 0.751 | 0.814 | 0.855 | 0.647 | 0.682 | 94 | 688 |
| semantic | vector (HNSW) | 0.777 | 0.830 | 0.876 | 0.679 | 0.712 | 16 | 22 |
| semantic | hybrid (RRF) | 0.801 | 0.865 | 0.914 | 0.688 | 0.726 | 101 | 156 |
| semantic | hybrid + rerank | 0.785 | 0.847 | 0.886 | 0.682 | 0.715 | 1391 | 1665 |

What the numbers say:

- **Hybrid wins under every chunking strategy.** RRF fusion beats both retrievers on
  nDCG@10 (best 0.742, +6 points over BM25 and +1.8 over vector) and lifts recall@20 to
  0.91, which is what matters when 8 to 20 chunks go into the prompt.
- **The general-purpose reranker hurts on this domain** (about -2.5 nDCG@10 against hybrid)
  while adding 1.3 to 1.8 s per query on CPU. MS MARCO cross-encoders are trained on web
  search questions; SciFact queries are scientific claims. Reranking is a per-corpus
  decision, which is why it is a measured, per-request option rather than an assumption.
  Next candidates: `bge-reranker-base`, or the `llm` reranker through the gateway.
- **Chunking matters little for abstracts, except semantic chunking.** Abstracts are ~250
  words, so structure, recursive and fixed chunking land within 0.006 nDCG of each other.
  Semantic chunking cuts them into 42% more, smaller chunks (13,485 vs ~9,500), and vector
  search loses 1.4 points: on short texts, extra splitting removes context. The strategies
  are expected to separate on long structured documents; that benchmark is on the roadmap.
- **BM25 latency is the cost of exact scoring.** The SQL visits every chunk that shares a
  term with the query, and SciFact queries are long claims; p50 ranges from ~95 ms to
  ~480 ms depending on cache state. The upgrade path (top-k pruning with WAND, e.g.
  `pg_search`) is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Vector search is 11-16 ms.

Raw report: [evals/results/scifact.md](evals/results/scifact.md). Reproduce with `make eval`;
query-rewriting runs (multi-query, HyDE) are added when the workflow has an LLM key secret.

## Highlights

- **Hybrid search in one database.** pgvector HNSW for semantic matches and **exact Okapi
  BM25 computed in SQL** over Postgres full-text search, fused with Reciprocal Rank Fusion.
  No separate vector DB or search engine to run, sync or secure. A test re-implements BM25
  in Python and checks the SQL scores to 1e-9.
- **Ingestion that keeps structure.** PDFs lose their running headers, footers and page
  numbers, get hyphenation and paragraphs repaired, and keep page numbers and detected
  headings. Markdown and HTML keep their heading hierarchy. Every chunk carries a
  `Title > Section` breadcrumb that is indexed and embedded with it.
- **Chunking strategies you can measure.** `structure` (default), `recursive`, `fixed` and
  `semantic` (embedding-similarity breakpoints) share one interface and one token budget,
  and the eval compares them on the same queries.
- **Two-stage retrieval, measured.** 50 candidates per retriever for recall, then an optional
  local cross-encoder (`ms-marco-MiniLM-L-6-v2`, ONNX on CPU) or an LLM grader reorders the
  top 30. The benchmark shows where it helps and where it does not (see Results).
- **Query rewriting.** Follow-ups are condensed against chat history; multi-query
  expansion and HyDE are one flag away, and every rewrite falls back to the original query
  if the LLM fails.
- **Citations that are checked, not trusted.** The model answers from numbered sources;
  citations to sources that do not exist are stripped and reported, the rest resolve to
  document, pages and exact text. The model abstains with a fixed sentence when the
  sources do not answer the question.
- **Safe to re-run.** Documents are fingerprinted (bytes + chunker + embedding model);
  unchanged documents are skipped before any parsing or embedding, and replacements are
  atomic. Syncing from DocVault also removes documents deleted there.
- **DocVault is the identity provider.** Callers use their DocVault API key; the same key
  pulls their documents, so DocVault's own RLS decides what gets indexed.
- **Tested against real Postgres + pgvector** (57 tests): BM25 parity, RLS isolation with
  raw SQL, trigger-maintained statistics, idempotency, PDF parsing, every chunker, the API,
  streaming, DocVault sync. Models, LLM and DocVault are offline fakes, so CI needs no keys.

## Architecture

```mermaid
flowchart LR
    C[Client] -->|DocVault API key| API[FastAPI]
    API -->|GET /v1/me, documents| DV[DocVault API]
    subgraph RAG[DocVault RAG]
        API --> ING[Parse → chunk → embed]
        API --> RET[Rewrite → BM25 + vector → RRF → rerank]
        RET --> ANS[Answer + verify citations]
    end
    ING --> PG[(Postgres + pgvector<br/>HNSW · GIN tsvector · RLS)]
    RET --> PG
    ANS --> GW[LLM Gateway<br/>Claude / OpenAI]
    RET -. rewrites .-> GW
```

Design decisions and trade-offs (HNSW with RLS filtering, BM25 in SQL, RRF, chunking,
PDF parsing, citation verification) are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

Requires Docker. Starts DocVault (built from its repository) with its Postgres, a pgvector
Postgres, and the RAG API with the embedding and reranking models baked into the image.

```bash
cp .env.example .env        # optional: add ANTHROPIC_API_KEY or OPENAI_API_KEY
docker compose up --build -d --wait rag
./scripts/demo.sh           # sync, upload a PDF, hybrid search, cited answer, isolation
```

Without an LLM key, ingestion and search are fully real and `/v1/ask` answers through the
gateway's offline echo provider. OpenAPI docs: <http://localhost:8090/docs>

```bash
# Index your DocVault documents (incremental), or upload a file directly
curl -X POST localhost:8090/v1/sync/docvault -H "Authorization: Bearer $DOCVAULT_KEY"
curl localhost:8090/v1/documents -H "Authorization: Bearer $DOCVAULT_KEY" -F file=@report.pdf

# Ask, with citations to documents and pages
curl localhost:8090/v1/ask -H "Authorization: Bearer $DOCVAULT_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"question": "What is the hotel limit in Paris?"}'
```

Response (abridged):

```json
{
  "answer": "Hotel stays in Paris are reimbursed up to 180 euros per night [1].",
  "citations": [{"n": 1, "title": "Travel and Expenses Policy", "page_start": 2, "page_end": 2, "snippet": "Hotel stays are reimbursed up to 180 euros per night in Berlin, London and Paris…"}],
  "abstained": false,
  "invalid_citations": [],
  "retrieval": {"hits": [{"context": "Travel and Expenses Policy > 2. Hotels and meals", "bm25_rank": 1, "vector_rank": 1, "rerank_score": "…"}], "timings_ms": {"…": "…"}}
}
```

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/documents` | Upload and index a PDF, Markdown, HTML or text file (`201` created, `200` updated/unchanged) |
| `GET` | `/v1/documents` | Indexed documents with page and chunk counts |
| `DELETE` | `/v1/documents/{id}` | Remove a document and its chunks |
| `POST` | `/v1/sync/docvault` | Incremental sync from DocVault: create, update, skip unchanged, remove deleted |
| `POST` | `/v1/search` | `mode` = `hybrid` / `bm25` / `vector`, `rerank`, `rewrite` = `none` / `multi` / `hyde`, `history` |
| `POST` | `/v1/ask` | Search + answer with verified citations; `stream: true` for SSE (`retrieval`, `delta`, `done`) |
| `GET` | `/v1/stats` | Documents and chunks indexed for the caller |
| `GET` | `/health`, `/health/ready` | Liveness; readiness with the pinned embedding model |

Every search returns a trace: the queries actually run (after rewriting), each hit's BM25
rank, vector rank, fused rank and rerank score, and per-stage timings.

## Retrieval benchmark

```bash
make eval          # BEIR SciFact, all chunking strategies × all retrieval configurations
make eval-quick    # 50-query smoke run
```

`docvault-rag eval` takes any [BEIR](https://github.com/beir-cellar/beir)-format dataset,
indexes it through the production ingestion path (one tenant per chunking strategy, reused
across runs), runs each configuration over the same queries and writes Markdown and JSON
reports with recall@{1,5,10,20}, MRR@10, nDCG@10 and latency p50/p95. In CI, the
[Retrieval eval](.github/workflows/eval.yml) workflow runs it and posts the table to the
run summary; with an LLM key secret it adds the multi-query and HyDE configurations.

## Configuration

Environment variables, see [.env.example](.env.example). The main ones:

| Variable | Default | |
|---|---|---|
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` / `EMBEDDING_DIM` | `fastembed` / `BAAI/bge-small-en-v1.5` / `384` | Also `openai`, `voyage`; pinned in the DB at migration |
| `CHUNK_STRATEGY` / `CHUNK_MAX_TOKENS` / `CHUNK_OVERLAP_TOKENS` | `structure` / `256` / `32` | |
| `RERANKER` / `RERANKER_MODEL` | `cross-encoder` / `Xenova/ms-marco-MiniLM-L-6-v2` | Or `llm`, `none` |
| `CANDIDATE_POOL` / `RERANK_TOP_N` / `RRF_K` | `50` / `30` / `60` | |
| `ANSWER_ROUTE` / `REWRITE_ROUTE` | `default` / `fast` | LLM Gateway routes |
| `MIN_RELEVANCE` | unset | Abstain before calling the LLM below this rerank score |

## Local development

Requires [uv](https://docs.astral.sh/uv/) and Docker (for Postgres with pgvector).

```bash
make install     # uv sync --locked --extra local
make db          # pgvector Postgres on :5433
cp .env.example .env
make migrate
make dev         # API with auto-reload on :8090
make test        # needs the database from `make db`
make lint
uv run docvault-rag ingest examples/corpus/*          # index local files
uv run docvault-rag search "hotel limit" --mode hybrid
uv run docvault-rag ask "What is the hotel limit in Paris?"
```

## Project layout

```
src/docvault_rag/
  ingest/parsers.py      PDF / Markdown / HTML / text → blocks with pages and headings
  ingest/chunking.py     structure, recursive, fixed and semantic chunkers
  ingest/pipeline.py     fingerprinted, atomic ingestion (single and bulk)
  embeddings.py          fastembed (local ONNX), OpenAI, Voyage, hashing (tests)
  store.py               pgvector search, BM25 in SQL, documents and chunks
  retrieval/             retriever pipeline, RRF fusion, rerankers, query rewriting
  answer.py              grounded prompting and citation verification
  evals/                 BEIR loader, metrics, experiment runner
  docvault.py            DocVault client (identity + document source)
  api/                   FastAPI app and schemas
  migrations/            SQL schema, BM25 statistics triggers, RLS policies
```
