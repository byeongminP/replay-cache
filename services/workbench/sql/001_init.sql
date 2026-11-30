CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL CHECK (tenant_id IN ('alice', 'bob', 'charlie')),
    title TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (doc_id, tenant_id)
);

CREATE TABLE IF NOT EXISTS doc_roles (
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('public', 'engineering', 'finance', 'exec')),
    PRIMARY KEY (doc_id, role)
);

-- No HNSW/IVFFlat on chunks.embedding: filtered ANN post-filtering starves rare tenants.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL CHECK (tenant_id IN ('alice', 'bob', 'charlie')),
    chunk_index INT NOT NULL,
    content TEXT NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    embedding vector(768),
    UNIQUE (doc_id, chunk_index),
    FOREIGN KEY (doc_id, tenant_id) REFERENCES documents(doc_id, tenant_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS chunks_tenant_doc_idx ON chunks (tenant_id, doc_id);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin_idx ON chunks USING gin (tsv);

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'workbench_app') THEN
        CREATE ROLE workbench_app LOGIN PASSWORD 'workbench_app_pw';
    ELSE
        ALTER ROLE workbench_app WITH LOGIN PASSWORD 'workbench_app_pw';
    END IF;
END
$$;

GRANT USAGE ON SCHEMA public TO workbench_app;
GRANT SELECT ON documents, doc_roles, chunks TO workbench_app;

ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE doc_roles ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunks ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS documents_tenant_isolation ON documents;
CREATE POLICY documents_tenant_isolation ON documents
    FOR SELECT
    TO workbench_app
    USING (tenant_id = current_setting('app.tenant', true));

DROP POLICY IF EXISTS doc_roles_acl_isolation ON doc_roles;
CREATE POLICY doc_roles_acl_isolation ON doc_roles
    FOR SELECT
    TO workbench_app
    USING (
        role = ANY(string_to_array(NULLIF(current_setting('app.roles', true), ''), ','))
        AND EXISTS (
            SELECT 1
            FROM documents d
            WHERE d.doc_id = doc_roles.doc_id
              AND d.tenant_id = current_setting('app.tenant', true)
        )
    );

DROP POLICY IF EXISTS chunks_acl_isolation ON chunks;
CREATE POLICY chunks_acl_isolation ON chunks
    FOR SELECT
    TO workbench_app
    USING (
        tenant_id = current_setting('app.tenant', true)
        AND EXISTS (
            SELECT 1
            FROM doc_roles r
            WHERE r.doc_id = chunks.doc_id
              AND r.role = ANY(string_to_array(NULLIF(current_setting('app.roles', true), ''), ','))
        )
    );
