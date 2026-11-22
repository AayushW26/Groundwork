"""Permission-scoped, provenance-validated answer cache.

Naive semantic caches are unsafe across users (semantic cache poisoning, NDSS 2026; key-collision attacks).
This one is built around three rules:

  1. SCOPE:   the key begins with the ACL fingerprint, so one user's answer is never served to a principal
              with a different policy.
  2. KEY:     (ACL fingerprint, normalized terms, signature of linked entities + time window + intents).
              Near-duplicate reuse additionally requires the SAME signature and Jaccard(terms) >= 0.85.
  3. PROVENANCE: every hit re-validates the content hashes of the chunks the answer cited; any change evicts.

Live answers (telemetry-backed) expire after 5 minutes. The write gate (faithfulness >= 0.9) lives in the agent.
Backends: SQLite (default, thread-safe) or Redis (GROUNDWORK_CACHE=redis, REDIS_URL).
"""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import timedelta

from groundwork import clock
from groundwork.config import CACHE_TTL_LIVE_S
from groundwork.util import sha256_hex

STATIC_TTL_S = 24 * 3600
JACCARD_MIN = 0.85


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(len(a | b), 1)


@dataclass
class CacheHit:
    answer: dict
    key: str
    exact: bool
    similarity: float
    age_s: float


class _SqliteBackend:
    def __init__(self, path: str):
        self.con = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.executescript("""
        CREATE TABLE IF NOT EXISTS cache(key TEXT PRIMARY KEY, scope TEXT, terms TEXT, payload TEXT, hashes TEXT, created REAL, expires REAL, live INTEGER);
        CREATE INDEX IF NOT EXISTS ix_cache_scope ON cache(scope);""")
        self.lock = threading.Lock()

    def put(self, e: dict) -> None:
        with self.lock:
            self.con.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?,?,?,?)",
                             (e["key"], e["scope"], json.dumps(e["terms"]), json.dumps(e["payload"]), json.dumps(e["hashes"]),
                              e["created"], e["expires"], int(e["live"])))
            self.con.commit()

    def get(self, key: str) -> dict | None:
        with self.lock:
            r = self.con.execute("SELECT key, scope, terms, payload, hashes, created, expires, live FROM cache WHERE key=?", (key,)).fetchone()
        return self._row(r)

    def by_scope(self, scope: str) -> list[dict]:
        with self.lock:
            rows = self.con.execute("SELECT key, scope, terms, payload, hashes, created, expires, live FROM cache WHERE scope=?", (scope,)).fetchall()
        return [self._row(r) for r in rows]

    @staticmethod
    def _row(r) -> dict | None:
        if r is None:
            return None
        return {"key": r[0], "scope": r[1], "terms": json.loads(r[2]), "payload": json.loads(r[3]), "hashes": json.loads(r[4]),
                "created": r[5], "expires": r[6], "live": bool(r[7])}

    def delete(self, key: str) -> None:
        with self.lock:
            self.con.execute("DELETE FROM cache WHERE key=?", (key,))
            self.con.commit()

    def clear(self) -> None:
        with self.lock:
            self.con.execute("DELETE FROM cache")
            self.con.commit()

    def count(self) -> int:
        with self.lock:
            return self.con.execute("SELECT COUNT(*) FROM cache").fetchone()[0]


class _RedisBackend:
    """Redis keeps one JSON blob per key (with TTL) and a set of keys per scope for near-duplicate scans."""

    def __init__(self, url: str | None = None, client=None, prefix: str = "gw:ans:"):
        if client is None:
            import redis  # optional dependency

            client = redis.Redis.from_url(url or "redis://localhost:6379/0", decode_responses=True)
        self.r = client
        self.p = prefix

    def put(self, e: dict) -> None:
        ttl = max(1, int(e["expires"] - e["created"]))
        self.r.set(self.p + e["key"], json.dumps(e), ex=ttl)
        self.r.sadd(self.p + "scope:" + e["scope"], e["key"])
        self.r.expire(self.p + "scope:" + e["scope"], STATIC_TTL_S)

    def get(self, key: str) -> dict | None:
        v = self.r.get(self.p + key)
        return json.loads(v) if v else None

    def by_scope(self, scope: str) -> list[dict]:
        out = []
        for k in self.r.smembers(self.p + "scope:" + scope):
            e = self.get(k)
            if e:
                out.append(e)
        return out

    def delete(self, key: str) -> None:
        self.r.delete(self.p + key)

    def clear(self) -> None:
        for k in self.r.scan_iter(self.p + "*"):
            self.r.delete(k)

    def count(self) -> int:
        return sum(1 for k in self.r.scan_iter(self.p + "*") if ":scope:" not in k and "scope:" not in k[len(self.p):])


class AnswerCache:
    def __init__(self, backend: str = "sqlite", path: str = ":memory:", redis_url: str | None = None, redis_client=None,
                 ttl_live_s: int = CACHE_TTL_LIVE_S, ttl_static_s: int = STATIC_TTL_S):
        self.ttl_live = ttl_live_s
        self.ttl_static = ttl_static_s
        self.stats = {"hits": 0, "misses": 0, "near_hits": 0, "evicted": 0, "writes": 0}
        if backend == "redis":
            self.b = _RedisBackend(redis_url, redis_client)
        else:
            self.b = _SqliteBackend(path)
        self._lock = threading.Lock()

    @staticmethod
    def scope(fingerprint: str, signature: str) -> str:
        return sha256_hex(fingerprint, signature)[:24]

    @staticmethod
    def key(fingerprint: str, terms: set, signature: str) -> str:
        return sha256_hex(fingerprint, " ".join(sorted(terms)), signature)

    def _valid(self, e: dict, store, now_ts: float) -> bool:
        if now_ts >= e["expires"]:
            return False
        if store is None:
            return True
        ids = list(e["hashes"])
        if not ids:
            return True
        cur = store.get_chunks(ids)
        for cid, h in e["hashes"].items():
            c = cur.get(cid)
            if c is None or c["content_hash"] != h:
                return False
        return True

    def get(self, fingerprint: str, terms: set, signature: str, store=None) -> CacheHit | None:
        now_ts = clock.now().timestamp()
        k = self.key(fingerprint, terms, signature)
        e = self.b.get(k)
        if e is not None:
            if self._valid(e, store, now_ts):
                with self._lock:
                    self.stats["hits"] += 1
                return CacheHit(e["payload"], k, True, 1.0, now_ts - e["created"])
            self.b.delete(k)
            with self._lock:
                self.stats["evicted"] += 1
        best, best_sim = None, 0.0
        for cand in self.b.by_scope(self.scope(fingerprint, signature)):
            sim = jaccard(terms, set(cand["terms"]))
            if sim >= JACCARD_MIN and sim > best_sim:
                if self._valid(cand, store, now_ts):
                    best, best_sim = cand, sim
                else:
                    self.b.delete(cand["key"])
                    with self._lock:
                        self.stats["evicted"] += 1
        if best is not None:
            with self._lock:
                self.stats["hits"] += 1
                self.stats["near_hits"] += 1
            return CacheHit(best["payload"], best["key"], False, best_sim, now_ts - best["created"])
        with self._lock:
            self.stats["misses"] += 1
        return None

    def put(self, fingerprint: str, terms: set, signature: str, payload: dict, chunk_hashes: dict[str, str], live: bool) -> str:
        now_ts = clock.now().timestamp()
        ttl = self.ttl_live if live else self.ttl_static
        k = self.key(fingerprint, terms, signature)
        self.b.put({"key": k, "scope": self.scope(fingerprint, signature), "terms": sorted(terms), "payload": payload,
                    "hashes": chunk_hashes, "created": now_ts, "expires": now_ts + ttl, "live": live})
        with self._lock:
            self.stats["writes"] += 1
        return k

    def clear(self) -> None:
        self.b.clear()
        with self._lock:
            self.stats = {k: 0 for k in self.stats}

    def __len__(self) -> int:
        return self.b.count()


def make_cache(world=None) -> AnswerCache:
    import os

    kind = os.environ.get("GROUNDWORK_CACHE", "sqlite").lower()
    if kind == "redis":
        return AnswerCache("redis", redis_url=os.environ.get("REDIS_URL"))
    path = str(world.cache_db) if world is not None else ":memory:"
    return AnswerCache("sqlite", path)
