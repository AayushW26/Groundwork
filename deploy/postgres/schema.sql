-- Groundwork production schema: ONE Postgres for vectors, true BM25, the graph and the ACL.
--
--   pgvector >= 0.8      HNSW + iterative scans so filtered ANN search keeps its recall
--   pg_textsearch >= 1.0 real BM25 ranking (ts_rank is NOT BM25)
--   graph                plain tables + recursive CTEs
--   ACL                  one can_read() rule used by the SQL predicate, by RLS and by every function below
--
-- STATUS: reference implementation. It has NOT been executed in the environment this repository was built in
-- (no Postgres, pgvector or pg_textsearch available). Validate it with `docker compose --profile postgres up`
-- before relying on it. The embedded SQLite backend is the tested default.
--
-- Principal identity travels in per-transaction settings, set by the API after verifying the signed principal:
--   SET LOCAL groundwork.clearance = '1';              -- tier rank: public 0, internal 1, confidential 2, restricted 3
--   SET LOCAL groundwork.employee  = 'on';
--   SET LOCAL groundwork.teams     = 'checkout,sre';
--   SET LOCAL groundwork.granted   = '';               -- explicit viewer grants (services)
--   SET LOCAL groundwork.breakglass = 'auth,checkout';  -- derived incident grants (already expiry-filtered by the app)

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_textsearch;

CREATE SCHEMA IF NOT EXISTS gw;
SET search_path = gw, public;

-- ------------------------------------------------------------------ tables
CREATE TABLE IF NOT EXISTS files (
  path text PRIMARY KEY, blob text NOT NULL, kind text, service text NOT NULL DEFAULT '', team text NOT NULL DEFAULT '',
  tier text NOT NULL DEFAULT 'internal', tier_rank smallint NOT NULL DEFAULT 1, parse jsonb
);

CREATE TABLE IF NOT EXISTS chunks (
  id text PRIMARY KEY, path text NOT NULL, kind text NOT NULL, symbol text, qualname text,
  service text NOT NULL DEFAULT '', team text NOT NULL DEFAULT '', tier text NOT NULL, tier_rank smallint NOT NULL,
  start_line int, end_line int, text text NOT NULL, index_text text NOT NULL, header text,
  content_hash text NOT NULL, refs jsonb NOT NULL DEFAULT '[]', meta jsonb NOT NULL DEFAULT '{}', file_blob text, is_doc boolean NOT NULL DEFAULT false,
  body_tokens text NOT NULL,                    -- tokenizer output (identifier-aware, stemmed): what BM25 indexes
  symbol_tokens text NOT NULL DEFAULT '',       -- symbol field, weighted 3x by repeating it in `bm25_doc`
  embedding vector(1024),                       -- voyage-code-4 (Matryoshka dim); use 768 for the local embedder
  bm25_doc text GENERATED ALWAYS AS (symbol_tokens || ' ' || symbol_tokens || ' ' || symbol_tokens || ' ' || body_tokens) STORED
);
CREATE INDEX IF NOT EXISTS chunks_acl_idx  ON chunks (tier_rank, team, service);
CREATE INDEX IF NOT EXISTS chunks_path_idx ON chunks (path);
CREATE INDEX IF NOT EXISTS chunks_hash_idx ON chunks (content_hash);
CREATE INDEX IF NOT EXISTS chunks_hnsw ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 128);
CREATE INDEX IF NOT EXISTS chunks_bm25 ON chunks USING bm25 (bm25_doc) WITH (text_config = 'simple');

CREATE TABLE IF NOT EXISTS nodes (
  id text PRIMARY KEY, kind text NOT NULL, name text, qualname text, path text, service text NOT NULL DEFAULT '',
  team text NOT NULL DEFAULT '', tier text NOT NULL DEFAULT 'public', tier_rank smallint NOT NULL DEFAULT 0, layer text, meta jsonb NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS nodes_name_idx ON nodes (name);

CREATE TABLE IF NOT EXISTS edges (
  src text NOT NULL, dst text NOT NULL, kind text NOT NULL, confidence real NOT NULL DEFAULT 1.0, line int, layer text, meta jsonb NOT NULL DEFAULT '{}',
  PRIMARY KEY (src, dst, kind)
);
CREATE INDEX IF NOT EXISTS edges_dst_idx ON edges (dst, kind);
CREATE INDEX IF NOT EXISTS edges_src_idx ON edges (src, kind);

CREATE TABLE IF NOT EXISTS findings (
  id bigserial PRIMARY KEY, kind text NOT NULL, severity text, path text, chunk_id text, service text NOT NULL DEFAULT '', team text NOT NULL DEFAULT '',
  tier_rank smallint NOT NULL DEFAULT 0, detail jsonb NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS kv (key text PRIMARY KEY, value jsonb);

-- ------------------------------------------------------------------ the ONE authorization rule
-- Mirrors groundwork.authz.rebac.AccessContext.can_read exactly.
CREATE OR REPLACE FUNCTION can_read(p_team text, p_tier_rank int, p_service text) RETURNS boolean
LANGUAGE sql STABLE PARALLEL SAFE AS $$
  WITH s AS (
    SELECT coalesce(nullif(current_setting('groundwork.clearance', true), ''), '0')::int                        AS clr,
           coalesce(current_setting('groundwork.employee', true), 'off') IN ('on', 'true', '1')                 AS emp,
           string_to_array(coalesce(current_setting('groundwork.teams', true), ''), ',')                          AS teams,
           string_to_array(coalesce(current_setting('groundwork.granted', true), ''), ',')                        AS granted,
           string_to_array(coalesce(current_setting('groundwork.breakglass', true), ''), ',')                     AS bg
  )
  SELECT CASE
    WHEN p_tier_rank <= CASE WHEN s.emp THEN least(s.clr, 1) ELSE 0 END THEN true            -- public, or internal for employees
    WHEN p_service <> '' AND p_service = ANY (s.bg) AND p_tier_rank <= 2 THEN true            -- break-glass, never `restricted`
    WHEN p_tier_rank > s.clr THEN false                                                       -- clearance
    WHEN p_team = ANY (s.teams) THEN true                                                     -- need-to-know: team member
    WHEN p_service <> '' AND p_service = ANY (s.granted) THEN true                            -- explicit viewer grant
    ELSE false END
  FROM s
$$;

-- ------------------------------------------------------------------ read-only role + row-level security
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'groundwork_ro') THEN CREATE ROLE groundwork_ro NOLOGIN; END IF;
END $$;
GRANT USAGE ON SCHEMA gw TO groundwork_ro;
GRANT SELECT ON chunks, nodes, edges, findings, files, kv TO groundwork_ro;
GRANT EXECUTE ON FUNCTION can_read(text, int, text) TO groundwork_ro;

ALTER TABLE chunks   ENABLE ROW LEVEL SECURITY;
ALTER TABLE nodes    ENABLE ROW LEVEL SECURITY;
ALTER TABLE findings ENABLE ROW LEVEL SECURITY;
ALTER TABLE files    ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS acl_chunks   ON chunks;   CREATE POLICY acl_chunks   ON chunks   FOR SELECT TO groundwork_ro USING (can_read(team, tier_rank, service));
DROP POLICY IF EXISTS acl_nodes    ON nodes;    CREATE POLICY acl_nodes    ON nodes    FOR SELECT TO groundwork_ro USING (can_read(team, tier_rank, service));
DROP POLICY IF EXISTS acl_findings ON findings; CREATE POLICY acl_findings ON findings FOR SELECT TO groundwork_ro USING (can_read(team, tier_rank, service));
DROP POLICY IF EXISTS acl_files    ON files;    CREATE POLICY acl_files    ON files    FOR SELECT TO groundwork_ro USING (can_read(team, tier_rank, service));
-- the application role that WRITES (ingestion) is the table owner and bypasses RLS; the query path uses groundwork_ro only.

-- ------------------------------------------------------------------ hybrid search: BM25 + dense, RRF (k = 60), ACL in BOTH legs
CREATE OR REPLACE FUNCTION hybrid_search(
  p_query_tokens text,            -- tokenizer output for the BM25 leg
  p_query_vec    vector(1024),
  p_k            int DEFAULT 30,
  p_leg_k        int DEFAULT 60,
  p_rrf_k        int DEFAULT 60
) RETURNS TABLE (id text, rrf double precision, bm25_rank int, dense_rank int)
LANGUAGE plpgsql STABLE AS $$
BEGIN
  -- filtered HNSW: iterative scans keep scanning until enough ACL-passing rows are found (pgvector >= 0.8)
  PERFORM set_config('hnsw.iterative_scan', 'relaxed_order', true);
  PERFORM set_config('hnsw.max_scan_tuples', '40000', true);
  RETURN QUERY
  WITH bm AS (
    SELECT c.id, row_number() OVER (ORDER BY c.bm25_doc <@> to_bm25query(p_query_tokens, 'gw.chunks_bm25')) AS r
    FROM chunks c
    WHERE can_read(c.team, c.tier_rank::int, c.service)                  -- pre-filter in the BM25 leg
    ORDER BY c.bm25_doc <@> to_bm25query(p_query_tokens, 'gw.chunks_bm25')
    LIMIT p_leg_k
  ), dn AS (
    SELECT c.id, row_number() OVER (ORDER BY c.embedding <=> p_query_vec) AS r
    FROM chunks c
    WHERE can_read(c.team, c.tier_rank::int, c.service)                  -- pre-filter in the dense leg
    ORDER BY c.embedding <=> p_query_vec
    LIMIT p_leg_k
  )
  SELECT coalesce(bm.id, dn.id),
         coalesce(1.0 / (p_rrf_k + bm.r), 0) + coalesce(1.0 / (p_rrf_k + dn.r), 0),
         bm.r::int, dn.r::int
  FROM bm FULL OUTER JOIN dn ON bm.id = dn.id
  ORDER BY 2 DESC, 1
  LIMIT p_k;
END $$;

-- ------------------------------------------------------------------ graph impact: reverse call graph via a recursive CTE
-- Stops at nodes the principal cannot read (the recursive step only joins readable callers) and reports how many were cut off.
CREATE OR REPLACE FUNCTION impact(p_seeds text[], p_depth int DEFAULT 4)
RETURNS TABLE (node_id text, service text, depth int, via_kind text, confidence real, path text[], withheld_callers bigint)
LANGUAGE sql STABLE AS $$
  WITH RECURSIVE walk(node_id, depth, via_kind, confidence, path) AS (
    SELECT n.id, 0, NULL::text, 1.0::real, ARRAY[n.id]
    FROM nodes n WHERE n.id = ANY (p_seeds) AND can_read(n.team, n.tier_rank::int, n.service)
    UNION ALL
    SELECT e.src, w.depth + 1, e.kind, least(w.confidence, e.confidence), w.path || e.src
    FROM walk w
    JOIN edges e ON e.dst = w.node_id AND e.kind IN ('CALLS', 'INSTANTIATES')
    JOIN nodes c ON c.id = e.src AND can_read(c.team, c.tier_rank::int, c.service)   -- unreadable callers are never traversed
    WHERE w.depth < p_depth AND NOT (e.src = ANY (w.path))                            -- cycle guard
  ), best AS (
    SELECT DISTINCT ON (node_id) * FROM walk ORDER BY node_id, depth, confidence DESC
  ), hidden AS (
    SELECT count(DISTINCT e.src) AS n
    FROM walk w JOIN edges e ON e.dst = w.node_id AND e.kind IN ('CALLS', 'INSTANTIATES')
    JOIN nodes c ON c.id = e.src WHERE NOT can_read(c.team, c.tier_rank::int, c.service)
  )
  SELECT b.node_id, n.service, b.depth, b.via_kind, b.confidence, b.path, h.n
  FROM best b JOIN nodes n ON n.id = b.node_id CROSS JOIN hidden h
  WHERE b.depth > 0
  ORDER BY b.depth, n.service, b.node_id
$$;
GRANT EXECUTE ON FUNCTION hybrid_search(text, vector, int, int, int), impact(text[], int) TO groundwork_ro;
