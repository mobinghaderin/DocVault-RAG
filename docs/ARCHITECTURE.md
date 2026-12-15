# Architecture and design decisions

DocVault RAG is the retrieval layer of a three-service platform:

| Service | Role |
|---|---|
| [DocVault API](https://github.com/mobinghaderin/DocVault-API) | System of record for documents, tenants and API keys (Postgres RLS) |
| [LLM Gateway](https://github.com/mobinghaderin/LLM-Gateway) | Provider-agnostic LLM access: routing, fallbacks, cost, structured output |
| **DocVault RAG** | Parsing, chunking, indexing, hybrid retrieval, reranking, cited answers, evals |

```mermaid
flowchart TB
    subgraph Ingest
        U[Upload: PDF / MD / HTML / TXT] --> P[Parse<br/>pages, headings, furniture removal]
        DV[(DocVault API)] -->|sync with caller's key| P
        P --> C[Chunk<br/>structure / recursive / fixed / semantic]
        C --> E[Embed<br/>bge-small ONNX, OpenAI or Voyage]
        E --> W[(Postgres + pgvector<br/>chunks, HNSW, GIN tsvector, RLS)]
    end
    subgraph Query
        Q[Question] --> RW[Condense / multi-query / HyDE<br/>via LLM Gateway]
        RW --> B[BM25 in SQL]
        RW --> V[Vector HNSW]
        B --> F[RRF fusion]
        V --> F
        F --> R[Cross-encoder rerank]
        R --> A[Answer with numbered sources<br/>via LLM Gateway]
        A --> CV[Citation verification]
    end
    W -.-> B
    W -.-> V
```

## Identity: DocVault is the identity provider

Callers send their DocVault API key. The service resolves it with `GET /v1/me` (cached for
60 seconds, keyed by a SHA-256 of the key) and scopes every database transaction to that
tenant. The same key is used to pull documents from DocVault, so DocVault's own row-level
security decides what can be indexed. There is no second set of credentials to issue,
rotate or leak.

## One datastore for both retrievers

Vector search and keyword search both live in Postgres. The alternative, a vector database
next to a search engine, means two more systems to run, back up and keep consistent with
deletes, and tenant isolation implemented three times. Here a document replacement is one
transaction (old chunks out, new chunks in, statistics updated by triggers), and tenant
isolation is the same RLS policy for every query.

**Trade-off:** pgvector's HNSW index applies the RLS filter *after* the approximate scan. With
many tenants in one index, a small tenant's nearest neighbours can be crowded out of the
`ef_search` candidates. Mitigations, in order of cost: `ef_search` is raised to at least
`k` (default 100); on pgvector 0.8+ the service enables `hnsw.iterative_scan` so the scan
continues until `k` rows survive the filter; beyond that, partition `chunks` by tenant
(list partitioning) so each partition has its own index.

## BM25 in SQL, exactly

Postgres `ts_rank` is not BM25: it has no inverse document frequency and no length
normalisation against the corpus average. This service computes Okapi BM25 exactly:

- **Candidates** come from the GIN index: chunks whose `tsvector` matches any query lexeme
  (an OR query built from the query's own stemmed lexemes).
- **Term frequencies** come from `unnest(tsv)`; **document length** is a stored generated
  column; **N and average length** come from a per-tenant `bm25_stats` row maintained
  by statement-level triggers with transition tables.
- **Document frequency** is counted from the candidates themselves: every chunk containing
  a query term is a candidate, so this is exact, with no extra index scans.

A test computes BM25 independently in Python over the same Postgres lexemes and asserts the
SQL scores match to 1e-9. That test found a real bug during development: the `k1`
parameter was being inferred as an integer by Postgres and silently truncated from 1.2 to
1, which changes every score. Parameters are now cast explicitly.

**Trade-off:** scoring visits every chunk that contains any query term. That is fine up to
millions of chunks per tenant for typical queries; past that, a dedicated engine with
top-k pruning (WAND/MaxScore, for example ParadeDB `pg_search` inside Postgres) is the
upgrade path.

## Fusion: Reciprocal Rank Fusion

BM25 scores are unbounded and corpus-dependent; cosine similarities cluster in a narrow
band. Adding them lets one scale dominate, and min-max normalisation is fragile to outliers.
RRF (`1 / (60 + rank)`) uses ranks only, needs no per-corpus tuning, and fuses any number
of lists, which is how multi-query rewriting is combined too.

## Reranking

The first stage is tuned for recall (50 candidates from each retriever). A cross-encoder
(`ms-marco-MiniLM-L-6-v2`, ONNX on CPU) then reads each (query, passage) pair together and
reorders the top 30. It is local and free; `RERANKER=llm` swaps in pointwise grading
through the gateway instead.

## Chunking

| Strategy | Behaviour | When it wins |
|---|---|---|
| `structure` (default) | Packs whole paragraphs within a section; never crosses a heading; splits only oversized paragraphs | Documents with real structure: policies, manuals, reports |
| `recursive` | Splits on paragraph, line, sentence, then word boundaries; packs with overlap | Unstructured prose |
| `fixed` | Sliding token window with overlap | Baseline |
| `semantic` | Embeds sentences; starts a new chunk where adjacent similarity is in the lowest 10% | Long documents that drift between topics |

Every chunk stores a breadcrumb (`Title > Section > Subsection`). It is indexed for BM25
and prepended when embedding, so a chunk that says "this limit is 180 euros" still matches
a question about hotels. Token counts use a deterministic regex tokenizer, so chunking is
reproducible offline and independent of the embedding model.

## PDF parsing

PDFs store positioned glyphs, not paragraphs. The parser:

- removes running headers and footers (lines that repeat near the top or bottom of most
  pages, comparing with digits normalised so "Page 3 of 9" matches "Page 4 of 9");
- repairs words hyphenated across line breaks;
- rebuilds paragraphs (a sentence-ending line clearly shorter than the page's typical line
  closes a paragraph);
- detects headings (numbered like `2.1 Scope`, or short Title Case lines) and carries the
  heading breadcrumb across pages;
- keeps the page number of every block, so citations point at pages;
- rejects encrypted PDFs and PDFs without a text layer with a clear `422` (OCR is out of
  scope).

## Idempotent ingestion

A document's fingerprint is `sha256(bytes | chunking settings | embedding model)`. If it
matches what is stored, ingestion returns `unchanged` before parsing or embedding anything,
so a DocVault sync of 10,000 unchanged documents costs 10,000 index lookups and no model
calls. Changing the chunker or the model re-indexes on the next sync.

## Embedding model pinning

The vector column's dimension is set at migration time and the model identity is stored in
`index_meta`. The service refuses to start if the configured model differs: vectors from
two models are not comparable, and mixing them degrades search silently.

## Cited answers

Retrieved chunks are shown to the model as numbered sources with their breadcrumb and
pages. The model must cite inline and must reply with a fixed abstention sentence when the
sources do not contain the answer. Citations are verified, not trusted: numbers that point
at no source are stripped from the answer and reported in `invalid_citations`, and each
remaining citation resolves to document, pages and the exact chunk text. Sources are framed
as untrusted data in the system prompt (prompt-injection hygiene). Optionally,
`MIN_RELEVANCE` abstains before calling the LLM when the best reranker score is too low.

## Evaluation

Retrieval quality is measured, not asserted. `docvault-rag eval` indexes a BEIR dataset
through the production ingestion path (same parser, chunker, embedder and SQL) into one
tenant per chunking strategy, then runs every retrieval configuration over the same
queries and reports recall@k, MRR@10, nDCG@10 and latency percentiles. Chunk hits are
mapped to documents (a document ranks where its best chunk ranks) because BEIR judges
documents. The benchmark runs in GitHub Actions (`.github/workflows/eval.yml`) and
publishes its table to the run summary.

## Not in scope (yet)

- OCR for scanned PDFs, and table extraction beyond text order.
- Answer-quality evals (faithfulness, answer relevance) with an LLM judge; the retrieval
  evals here are the foundation for those.
- Background ingestion queue: uploads are indexed in the request. For large files, the next
  step is a job table polled with `SELECT ... FOR UPDATE SKIP LOCKED`.
