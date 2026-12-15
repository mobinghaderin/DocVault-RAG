-- 001: documents, chunks, and the indexes behind hybrid search.
--
-- {{EMBEDDING_DIM}} is substituted by the migration runner from settings and recorded in
-- index_meta, so the service can refuse to start against vectors of another model.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE index_meta (
    key   text PRIMARY KEY,
    value text NOT NULL
);

CREATE TABLE documents (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       uuid NOT NULL,
    source          text NOT NULL CHECK (source IN ('upload', 'docvault')),
    -- Upload: the filename. DocVault: the DocVault document id.
    source_ref      text NOT NULL,
    title           text NOT NULL,
    mime_type       text NOT NULL,
    -- Hash of the source bytes plus the chunker and embedding settings. Re-ingesting
    -- identical input is a no-op; changing any of them re-indexes the document.
    fingerprint     text NOT NULL,
    page_count      int,
    chunk_count     int NOT NULL DEFAULT 0,
    created_at      timestamptz NOT NULL DEFAULT now(),
    updated_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, source, source_ref)
);

-- Number of tokens in a tsvector (sum of positions), i.e. the document length in BM25.
CREATE FUNCTION tsvector_length(tsvector) RETURNS int
LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE AS $$
    SELECT coalesce(sum(cardinality(positions)), 0)::int FROM unnest($1)
$$;

CREATE TABLE chunks (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id    uuid NOT NULL,
    document_id  uuid NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    ordinal      int NOT NULL,
    -- "Title > Section" breadcrumb. Indexed for keyword search and prepended when
    -- embedding, so a chunk that says "it increased 4%" still knows what "it" is.
    context      text NOT NULL DEFAULT '',
    content      text NOT NULL,
    page_start   int,
    page_end     int,
    token_count  int NOT NULL,
    embedding    vector({{EMBEDDING_DIM}}) NOT NULL,
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', context || ' ' || content)) STORED,
    tsv_length   int GENERATED ALWAYS AS (tsvector_length(to_tsvector('english', context || ' ' || content))) STORED,
    UNIQUE (document_id, ordinal)
);

-- Approximate nearest neighbour search on cosine distance.
CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
-- Candidate generation and document frequencies for BM25.
CREATE INDEX chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX chunks_tenant ON chunks (tenant_id);
CREATE INDEX chunks_document ON chunks (document_id);

-- Corpus statistics BM25 needs per tenant (N and average length), kept exact by triggers
-- so a query never has to scan the tenant's chunks to compute them.
CREATE TABLE bm25_stats (
    tenant_id     uuid PRIMARY KEY,
    chunk_count   bigint NOT NULL DEFAULT 0,
    total_length  bigint NOT NULL DEFAULT 0
);

CREATE FUNCTION bm25_stats_on_insert() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO bm25_stats AS s (tenant_id, chunk_count, total_length)
    SELECT tenant_id, count(*), sum(tsv_length) FROM new_rows GROUP BY tenant_id
    ON CONFLICT (tenant_id) DO UPDATE
        SET chunk_count  = s.chunk_count + excluded.chunk_count,
            total_length = s.total_length + excluded.total_length;
    RETURN NULL;
END $$;

CREATE FUNCTION bm25_stats_on_delete() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    UPDATE bm25_stats s
       SET chunk_count  = s.chunk_count - d.n,
           total_length = s.total_length - d.len
      FROM (SELECT tenant_id, count(*) AS n, sum(tsv_length) AS len
              FROM old_rows GROUP BY tenant_id) d
     WHERE s.tenant_id = d.tenant_id;
    RETURN NULL;
END $$;

CREATE TRIGGER chunks_stats_insert AFTER INSERT ON chunks
    REFERENCING NEW TABLE AS new_rows FOR EACH STATEMENT EXECUTE FUNCTION bm25_stats_on_insert();
CREATE TRIGGER chunks_stats_delete AFTER DELETE ON chunks
    REFERENCING OLD TABLE AS old_rows FOR EACH STATEMENT EXECUTE FUNCTION bm25_stats_on_delete();
