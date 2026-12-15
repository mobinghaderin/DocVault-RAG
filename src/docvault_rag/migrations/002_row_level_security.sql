-- 002: tenant isolation enforced by Postgres, as in DocVault.
--
-- The API connects as rag_app (NOSUPERUSER NOBYPASSRLS). Each transaction sets
-- app.tenant_id from the caller's DocVault identity, and every policy filters on it, so
-- vector and keyword search can never return another tenant's chunks, even if a query
-- forgets its WHERE clause.

GRANT USAGE ON SCHEMA public TO rag_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON documents, chunks, bm25_stats TO rag_app;
GRANT SELECT ON index_meta TO rag_app;

-- NULL when unset, and NULL never equals anything: an unscoped connection sees no rows.
CREATE FUNCTION current_tenant_id() RETURNS uuid
LANGUAGE sql STABLE AS $$
    SELECT nullif(current_setting('app.tenant_id', true), '')::uuid
$$;

ALTER TABLE documents  ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunks     ENABLE ROW LEVEL SECURITY;
ALTER TABLE bm25_stats ENABLE ROW LEVEL SECURITY;

CREATE POLICY tenant_isolation ON documents
    USING (tenant_id = current_tenant_id()) WITH CHECK (tenant_id = current_tenant_id());
CREATE POLICY tenant_isolation ON chunks
    USING (tenant_id = current_tenant_id()) WITH CHECK (tenant_id = current_tenant_id());
CREATE POLICY tenant_isolation ON bm25_stats
    USING (tenant_id = current_tenant_id()) WITH CHECK (tenant_id = current_tenant_id());
