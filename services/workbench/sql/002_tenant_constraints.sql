-- Idempotent and non-destructive: rows with other tenant names make ADD CONSTRAINT fail and roll the migration back.

DO $$
DECLARE
    con record;
BEGIN
    FOR con IN
        SELECT conrelid::regclass AS tbl, conname
        FROM pg_constraint
        WHERE contype = 'c'
          AND conrelid IN ('documents'::regclass, 'chunks'::regclass)
          AND pg_get_constraintdef(oid) LIKE '%tenant_id%'
    LOOP
        EXECUTE format('ALTER TABLE %s DROP CONSTRAINT %I', con.tbl, con.conname);
    END LOOP;

    ALTER TABLE documents
        ADD CONSTRAINT documents_tenant_id_check CHECK (tenant_id IN ('alice', 'bob', 'charlie'));
    ALTER TABLE chunks
        ADD CONSTRAINT chunks_tenant_id_check CHECK (tenant_id IN ('alice', 'bob', 'charlie'));

    -- Target of the composite FK.
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'documents'::regclass
          AND contype = 'u'
          AND pg_get_constraintdef(oid) = 'UNIQUE (doc_id, tenant_id)'
    ) THEN
        ALTER TABLE documents ADD CONSTRAINT documents_doc_id_tenant_id_key UNIQUE (doc_id, tenant_id);
    END IF;

    FOR con IN
        SELECT conname
        FROM pg_constraint
        WHERE conrelid = 'chunks'::regclass
          AND contype = 'f'
          AND pg_get_constraintdef(oid) LIKE 'FOREIGN KEY (doc_id) REFERENCES documents(doc_id)%'
    LOOP
        EXECUTE format('ALTER TABLE chunks DROP CONSTRAINT %I', con.conname);
    END LOOP;

    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'chunks'::regclass
          AND contype = 'f'
          AND pg_get_constraintdef(oid) LIKE
              'FOREIGN KEY (doc_id, tenant_id) REFERENCES documents(doc_id, tenant_id)%'
    ) THEN
        ALTER TABLE chunks
            ADD CONSTRAINT chunks_doc_id_tenant_id_fkey
            FOREIGN KEY (doc_id, tenant_id) REFERENCES documents (doc_id, tenant_id) ON DELETE CASCADE;
    END IF;
END
$$;
