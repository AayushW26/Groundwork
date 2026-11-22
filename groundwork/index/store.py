"""One embedded store: chunks (+ACL columns), FTS5 BM25, vectors, graph, findings, kv.

SQLite is the tested default. `deploy/postgres/schema.sql` is the production twin
(pgvector HNSW + pg_textsearch BM25, the graph in tables with recursive CTEs).
"""
from __future__ import annotations

import json
import sqlite3
import threading
import zlib
from dataclasses import dataclass

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS files(
  path TEXT PRIMARY KEY, blob TEXT, kind TEXT, service TEXT, team TEXT, tier TEXT, tier_rank INTEGER, parse_json TEXT);
CREATE TABLE IF NOT EXISTS chunks(
  rowid INTEGER PRIMARY KEY AUTOINCREMENT,
  id TEXT UNIQUE NOT NULL, path TEXT, kind TEXT, symbol TEXT, qualname TEXT,
  service TEXT, team TEXT, tier TEXT, tier_rank INTEGER NOT NULL,
  start_line INTEGER, end_line INTEGER,
  text TEXT, index_text TEXT, header TEXT, content_hash TEXT, refs TEXT, meta TEXT, file_blob TEXT, is_doc INTEGER);
CREATE INDEX IF NOT EXISTS ix_chunks_path ON chunks(path);
CREATE INDEX IF NOT EXISTS ix_chunks_hash ON chunks(content_hash);
CREATE INDEX IF NOT EXISTS ix_chunks_acl ON chunks(tier_rank, team, service);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(symbol, body, tokenize='unicode61 remove_diacritics 0');
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vocab USING fts5vocab(chunks_fts, 'row');
CREATE TABLE IF NOT EXISTS vectors(content_hash TEXT PRIMARY KEY, dim INTEGER, vec BLOB);
CREATE TABLE IF NOT EXISTS nodes(
  id TEXT PRIMARY KEY, kind TEXT, name TEXT, qualname TEXT, path TEXT, service TEXT, team TEXT, tier TEXT,
  tier_rank INTEGER NOT NULL DEFAULT 0, layer TEXT, meta TEXT);
CREATE INDEX IF NOT EXISTS ix_nodes_name ON nodes(name);
CREATE INDEX IF NOT EXISTS ix_nodes_kind ON nodes(kind);
CREATE TABLE IF NOT EXISTS edges(
  src TEXT NOT NULL, dst TEXT NOT NULL, kind TEXT NOT NULL, confidence REAL DEFAULT 1.0, line INTEGER, layer TEXT, meta TEXT,
  PRIMARY KEY(src, dst, kind));
CREATE INDEX IF NOT EXISTS ix_edges_dst ON edges(dst, kind);
CREATE INDEX IF NOT EXISTS ix_edges_src ON edges(src, kind);
CREATE TABLE IF NOT EXISTS findings(
  id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, severity TEXT, path TEXT, chunk_id TEXT, service TEXT, team TEXT,
  tier_rank INTEGER NOT NULL DEFAULT 0, detail TEXT);
CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value BLOB);
"""

CHUNK_COLS = ["id", "path", "kind", "symbol", "qualname", "service", "team", "tier", "tier_rank", "start_line", "end_line",
              "text", "index_text", "header", "content_hash", "refs", "meta", "file_blob", "is_doc"]


@dataclass
class DenseIndex:
    version: int
    rowids: np.ndarray
    ids: list
    matrix: np.ndarray


class Store:
    def __init__(self, path):
        self.path = str(path)
        self._tls = threading.local()
        self._lock = threading.RLock()
        self._dense: DenseIndex | None = None
        self._masks: dict = {}
        c = self.conn()
        c.executescript(SCHEMA)
        c.commit()

    # ------------------------------------------------------------------ connection
    def conn(self) -> sqlite3.Connection:
        c = getattr(self._tls, "c", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            c.execute("PRAGMA temp_store=MEMORY")
            c.execute("PRAGMA cache_size=-65536")
            self._tls.c = c
        return c

    def close(self) -> None:
        c = getattr(self._tls, "c", None)
        if c is not None:
            c.close()
            self._tls.c = None

    # ------------------------------------------------------------------ kv / version
    def kv_get(self, key: str, default=None):
        r = self.conn().execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        if r is None:
            return default
        v = r[0]
        return v.decode() if isinstance(v, (bytes, bytearray)) and key not in ("df",) else v

    def kv_set(self, key: str, value) -> None:
        self.conn().execute("INSERT OR REPLACE INTO kv(key, value) VALUES (?,?)", (key, value))

    def kv_json(self, key: str, default=None):
        v = self.kv_get(key)
        return json.loads(v) if v else default

    def version(self) -> int:
        v = self.kv_get("corpus_version")
        return int(v) if v else 0

    def bump_version(self) -> int:
        v = self.version() + 1
        self.kv_set("corpus_version", str(v))
        self.conn().commit()
        self._dense = None
        self._masks.clear()
        return v

    def set_df(self, df: dict[str, int], n_docs: int) -> None:
        blob = zlib.compress(json.dumps(df, separators=(",", ":")).encode(), 3)
        self.kv_set("df", blob)
        self.kv_set("n_docs", str(n_docs))

    def get_df(self) -> tuple[dict[str, int], int]:
        cached = getattr(self, "_df_cache", None)
        if cached and cached[0] == self.version():
            return cached[1], cached[2]
        r = self.conn().execute("SELECT value FROM kv WHERE key='df'").fetchone()
        df = json.loads(zlib.decompress(r[0])) if r else {}
        n = int(self.kv_get("n_docs") or 0)
        self._df_cache = (self.version(), df, n)
        return df, n

    # ------------------------------------------------------------------ files
    def file_blobs(self) -> dict[str, str]:
        return {r["path"]: r["blob"] for r in self.conn().execute("SELECT path, blob FROM files")}

    def get_file(self, path: str):
        return self.conn().execute("SELECT * FROM files WHERE path=?", (path,)).fetchone()

    def put_file(self, path: str, blob: str, kind: str, service: str, team: str, tier: str, tier_rank: int, parse_json: str) -> None:
        self.conn().execute("INSERT OR REPLACE INTO files(path, blob, kind, service, team, tier, tier_rank, parse_json) VALUES (?,?,?,?,?,?,?,?)",
                            (path, blob, kind, service, team, tier, tier_rank, parse_json))

    def delete_file(self, path: str) -> None:
        self.conn().execute("DELETE FROM files WHERE path=?", (path,))

    def all_files(self):
        return self.conn().execute("SELECT * FROM files").fetchall()

    # ------------------------------------------------------------------ chunks
    def chunk_hashes(self) -> dict[str, tuple[str, str]]:
        return {r["id"]: (r["content_hash"], r["path"]) for r in self.conn().execute("SELECT id, content_hash, path FROM chunks")}

    def upsert_chunks(self, rows: list[dict]) -> None:
        c = self.conn()
        for r in rows:
            old = c.execute("SELECT rowid FROM chunks WHERE id=?", (r["id"],)).fetchone()
            if old:
                c.execute("DELETE FROM chunks_fts WHERE rowid=?", (old[0],))
                c.execute("DELETE FROM chunks WHERE rowid=?", (old[0],))
            vals = [r[k] if not isinstance(r[k], (list, dict)) else json.dumps(r[k]) for k in CHUNK_COLS]
            cur = c.execute(f"INSERT INTO chunks({','.join(CHUNK_COLS)}) VALUES ({','.join('?' * len(CHUNK_COLS))})", vals)
            c.execute("INSERT INTO chunks_fts(rowid, symbol, body) VALUES (?,?,?)", (cur.lastrowid, r["fts_symbol"], r["fts_body"]))

    def delete_chunks(self, ids: list[str]) -> None:
        c = self.conn()
        for i in ids:
            old = c.execute("SELECT rowid FROM chunks WHERE id=?", (i,)).fetchone()
            if old:
                c.execute("DELETE FROM chunks_fts WHERE rowid=?", (old[0],))
                c.execute("DELETE FROM chunks WHERE rowid=?", (old[0],))

    def get_chunk(self, cid: str) -> dict | None:
        r = self.conn().execute("SELECT rowid AS _rid, * FROM chunks WHERE id=?", (cid,)).fetchone()
        return self._chunk_dict(r) if r else None

    def get_chunks(self, ids: list[str]) -> dict[str, dict]:
        out: dict[str, dict] = {}
        ids = list(dict.fromkeys(ids))
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            q = f"SELECT rowid AS _rid, * FROM chunks WHERE id IN ({','.join('?' * len(part))})"
            for r in self.conn().execute(q, part):
                out[r["id"]] = self._chunk_dict(r)
        return out

    @staticmethod
    def _chunk_dict(r) -> dict:
        d = dict(r)
        d["rowid"] = d.pop("_rid", None)
        d["refs"] = json.loads(d["refs"]) if d.get("refs") else []
        d["meta"] = json.loads(d["meta"]) if d.get("meta") else {}
        return d

    def count_chunks(self) -> int:
        return self.conn().execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def chunks_for_path(self, path: str) -> list[dict]:
        return [self._chunk_dict(r) for r in self.conn().execute("SELECT rowid AS _rid, * FROM chunks WHERE path=? ORDER BY start_line", (path,))]

    # ------------------------------------------------------------------ vectors
    def missing_vectors(self, hashes: list[str]) -> list[str]:
        have = {r[0] for r in self.conn().execute("SELECT content_hash FROM vectors")}
        return [h for h in dict.fromkeys(hashes) if h not in have]

    def put_vectors(self, hashes: list[str], mat: np.ndarray) -> None:
        c = self.conn()
        c.executemany("INSERT OR REPLACE INTO vectors(content_hash, dim, vec) VALUES (?,?,?)",
                      [(h, mat.shape[1], mat[i].astype(np.float32).tobytes()) for i, h in enumerate(hashes)])

    def purge_orphan_vectors(self) -> int:
        cur = self.conn().execute("DELETE FROM vectors WHERE content_hash NOT IN (SELECT DISTINCT content_hash FROM chunks)")
        return cur.rowcount

    def dense_index(self) -> DenseIndex:
        v = self.version()
        with self._lock:
            if self._dense is not None and self._dense.version == v:
                return self._dense
            rows = self.conn().execute(
                "SELECT c.rowid AS rid, c.id AS id, v.vec AS vec, v.dim AS dim FROM chunks c JOIN vectors v ON v.content_hash = c.content_hash ORDER BY c.rowid").fetchall()
            if rows:
                dim = rows[0]["dim"]
                mat = np.frombuffer(b"".join(r["vec"] for r in rows), dtype=np.float32).reshape(len(rows), dim)
            else:
                mat = np.zeros((0, 1), dtype=np.float32)
            self._dense = DenseIndex(v, np.array([r["rid"] for r in rows], dtype=np.int64), [r["id"] for r in rows], mat)
            return self._dense

    def acl_mask(self, ctx) -> np.ndarray:
        """Boolean mask over `dense_index().rowids`, cached per (policy fingerprint, corpus version)."""
        di = self.dense_index()
        key = (ctx.fingerprint(), di.version)
        m = self._masks.get(key)
        if m is None:
            pred, params = ctx.sql_predicate("c")
            allowed = np.array([r[0] for r in self.conn().execute(f"SELECT c.rowid FROM chunks c WHERE {pred}", params)], dtype=np.int64)
            m = np.isin(di.rowids, allowed)
            with self._lock:
                if len(self._masks) > 64:
                    self._masks.clear()
                self._masks[key] = m
        return m

    # ------------------------------------------------------------------ search channels
    def bm25(self, match: str, k: int, ctx, symbol_w: float = 3.0) -> list[tuple[str, float]]:
        if not match:
            return []
        pred, params = ctx.sql_predicate("c")
        q = (f"SELECT c.id AS id, bm25(chunks_fts, {symbol_w}, 1.0) AS s FROM chunks_fts "
             f"JOIN chunks c ON c.rowid = chunks_fts.rowid WHERE chunks_fts MATCH :m AND {pred} ORDER BY s LIMIT :k")
        rows = self.conn().execute(q, {**params, "m": match, "k": k}).fetchall()
        return [(r["id"], -float(r["s"])) for r in rows]

    def dense(self, qvec: np.ndarray, k: int, ctx) -> list[tuple[str, float]]:
        di = self.dense_index()
        if di.matrix.shape[0] == 0 or di.matrix.shape[1] != qvec.shape[0]:
            return []
        mask = self.acl_mask(ctx)
        scores = di.matrix @ qvec.astype(np.float32)
        scores = np.where(mask, scores, -np.inf)
        k = min(k, int(mask.sum()))
        if k <= 0:
            return []
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(di.ids[i], float(scores[i])) for i in idx if np.isfinite(scores[i])]

    def vectors_for(self, ids: list[str]) -> dict[str, np.ndarray]:
        di = self.dense_index()
        pos = {cid: i for i, cid in enumerate(di.ids)}
        return {cid: di.matrix[pos[cid]] for cid in ids if cid in pos}

    # ------------------------------------------------------------------ graph
    def replace_graph(self, layer: str, nodes: list[dict], edges: list[dict]) -> None:
        c = self.conn()
        c.execute("DELETE FROM nodes WHERE layer=?", (layer,))
        c.execute("DELETE FROM edges WHERE layer=?", (layer,))
        self.add_nodes(nodes, layer)
        self.add_edges(edges, layer)

    def add_nodes(self, nodes: list[dict], layer: str | None = None) -> None:
        self.conn().executemany(
            "INSERT OR REPLACE INTO nodes(id, kind, name, qualname, path, service, team, tier, tier_rank, layer, meta) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [(n["id"], n["kind"], n.get("name", ""), n.get("qualname", ""), n.get("path", ""), n.get("service", ""), n.get("team", ""),
              n.get("tier", "public"), n.get("tier_rank", 0), layer or n.get("layer", ""), json.dumps(n.get("meta", {}))) for n in nodes])

    def add_edges(self, edges: list[dict], layer: str | None = None) -> None:
        self.conn().executemany(
            "INSERT OR REPLACE INTO edges(src, dst, kind, confidence, line, layer, meta) VALUES (?,?,?,?,?,?,?)",
            [(e["src"], e["dst"], e["kind"], e.get("confidence", 1.0), e.get("line", 0), layer or e.get("layer", ""),
              json.dumps(e.get("meta", {}))) for e in edges])

    def node(self, nid: str) -> dict | None:
        r = self.conn().execute("SELECT * FROM nodes WHERE id=?", (nid,)).fetchone()
        return self._node_dict(r) if r else None

    @staticmethod
    def _node_dict(r) -> dict:
        d = dict(r)
        d["meta"] = json.loads(d["meta"]) if d.get("meta") else {}
        return d

    def nodes(self, ids: list[str]) -> dict[str, dict]:
        out = {}
        ids = list(dict.fromkeys(ids))
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            for r in self.conn().execute(f"SELECT * FROM nodes WHERE id IN ({','.join('?' * len(part))})", part):
                out[r["id"]] = self._node_dict(r)
        return out

    def nodes_where(self, where: str, params: tuple = ()) -> list[dict]:
        return [self._node_dict(r) for r in self.conn().execute(f"SELECT * FROM nodes WHERE {where}", params)]

    def edges_in(self, dst: str, kinds: tuple[str, ...]) -> list[dict]:
        q = f"SELECT * FROM edges WHERE dst=? AND kind IN ({','.join('?' * len(kinds))})"
        return [dict(r) for r in self.conn().execute(q, (dst, *kinds))]

    def edges_out(self, src: str, kinds: tuple[str, ...]) -> list[dict]:
        q = f"SELECT * FROM edges WHERE src=? AND kind IN ({','.join('?' * len(kinds))})"
        return [dict(r) for r in self.conn().execute(q, (src, *kinds))]

    def edges_of_kind(self, kind: str) -> list[dict]:
        return [dict(r) for r in self.conn().execute("SELECT * FROM edges WHERE kind=?", (kind,))]

    # ------------------------------------------------------------------ findings
    def replace_findings(self, rows: list[dict]) -> None:
        c = self.conn()
        c.execute("DELETE FROM findings")
        c.executemany("INSERT INTO findings(kind, severity, path, chunk_id, service, team, tier_rank, detail) VALUES (?,?,?,?,?,?,?,?)",
                      [(f["kind"], f.get("severity", "info"), f.get("path", ""), f.get("chunk_id", ""), f.get("service", ""),
                        f.get("team", ""), f.get("tier_rank", 0), json.dumps(f.get("detail", {}))) for f in rows])

    def findings(self, ctx=None, kind: str | None = None) -> list[dict]:
        where, params = ["1=1"], {}
        if ctx is not None:
            pred, p = ctx.sql_predicate("f")
            where.append(pred)
            params.update(p)
        if kind:
            where.append("f.kind = :kind")
            params["kind"] = kind
        rows = self.conn().execute(f"SELECT * FROM findings f WHERE {' AND '.join(where)} ORDER BY f.id", params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["detail"] = json.loads(d["detail"]) if d.get("detail") else {}
            out.append(d)
        return out

    def unreadable_canaries(self, ctx) -> list[str]:
        """Canary strings living in chunks this principal may NOT read."""
        pred, params = ctx.sql_predicate("f")
        rows = self.conn().execute(f"SELECT detail FROM findings f WHERE f.kind='canary' AND NOT {pred}", params).fetchall()
        return [json.loads(r[0])["value"] for r in rows]

    # ------------------------------------------------------------------ housekeeping
    def commit(self) -> None:
        self.conn().commit()

    def stats(self) -> dict:
        c = self.conn()
        q = lambda s: c.execute(s).fetchone()[0]
        return {"files": q("SELECT COUNT(*) FROM files"), "chunks": q("SELECT COUNT(*) FROM chunks"),
                "vectors": q("SELECT COUNT(*) FROM vectors"), "nodes": q("SELECT COUNT(*) FROM nodes"),
                "edges": q("SELECT COUNT(*) FROM edges"), "findings": q("SELECT COUNT(*) FROM findings"),
                "version": self.version()}
