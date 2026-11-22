"""Hybrid retrieval: BM25 + dense + graph channel, fused with RRF (k = 60).

The ACL predicate is pushed into EVERY channel (pre-filter). A Python post-filter re-checks each
returned chunk as an assertion; `violations` must be 0 and is reported in the security block.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from groundwork.config import RRF_K
from groundwork.index.embeddings import Embedder
from groundwork.index.store import Store
from groundwork.index.tokenizer import fts_query, query_tokens
from groundwork.retrieval.entities import Entity, EntityIndex


@dataclass
class Candidate:
    id: str
    chunk: dict
    rrf: float = 0.0
    channels: dict = field(default_factory=dict)  # channel -> (rank, raw score)
    rerank: float = 0.0
    features: dict = field(default_factory=dict)


@dataclass
class RetrievalResult:
    candidates: list
    entities: list
    timings_ms: dict
    channels_used: list
    violations: int = 0
    query_tokens: list = field(default_factory=list)


class HybridRetriever:
    def __init__(self, store: Store, embedder: Embedder, k_channel: int = 60, rrf_k: int = RRF_K):
        self.store = store
        self.embedder = embedder
        self.k_channel = k_channel
        self.rrf_k = rrf_k
        self._entity_index: EntityIndex | None = None

    # ------------------------------------------------------------------ entities
    def entity_index(self) -> EntityIndex:
        v = self.store.version()
        ei = self._entity_index
        if ei is None or ei.version != v:
            ei = EntityIndex(self.store)
            self._entity_index = ei
        return ei

    def link(self, query: str, ctx) -> list[Entity]:
        return self.entity_index().link(query, ctx)

    # ------------------------------------------------------------------ channels
    MAX_BM25_TERMS = 12
    COMMON_DF_RATIO = 0.20

    def _bm25(self, query: str, ctx, k: int) -> list[tuple[str, float]]:
        """OR-query over the most discriminative terms. Terms present in >20% of chunks add cost, not signal, and
        terms absent from the corpus cannot match, so both are dropped (the rarest 12 are kept)."""
        toks = query_tokens(query, expand=True)
        df, n = self.store.get_df()
        if n:
            seen = [t for t in toks if df.get(t, 0) > 0]
            keep = [t for t in seen if df[t] <= self.COMMON_DF_RATIO * n]
            if len(keep) < 3:
                keep = seen
            toks = sorted(keep, key=lambda t: df[t])[: self.MAX_BM25_TERMS]
        return self.store.bm25(fts_query(toks), k, ctx)

    def _dense(self, query: str, ctx, k: int) -> list[tuple[str, float]]:
        return self.store.dense(self.embedder.embed_query(query), k, ctx)

    def _graph(self, entities: list[Entity], ctx, k: int) -> list[tuple[str, float]]:
        """Entity-linked chunks, then methods, 1-hop callers and docs that mention them."""
        if not entities:
            return []
        st = self.store
        scored: dict[str, float] = {}

        def put(cid: str, s: float) -> None:
            if s > scored.get(cid, 0.0):
                scored[cid] = s

        for e in entities:
            base = e.score
            nid = e.node_id
            if e.kind in ("class", "function", "method", "constant"):
                if not e.removed:
                    put(nid, base * 1.0)
                if e.kind == "class":
                    for r in st.conn().execute("SELECT id FROM chunks WHERE kind='method' AND path=? AND qualname LIKE ? LIMIT 12",
                                               (e.path, e.name + ".%")):
                        put(r["id"], base * 0.8)
                if e.kind == "method" and "." in e.name:
                    put(f"{e.path}::{e.name.split('.')[0]}", base * 0.7)
                if not e.removed:
                    for ed in sorted(st.edges_in(nid, ("CALLS", "INSTANTIATES")), key=lambda x: -x["confidence"])[:6]:
                        put(ed["src"], base * 0.7 * ed["confidence"])
                for ed in st.edges_in(nid, ("MENTIONS",))[:6]:
                    put(ed["src"], base * 0.65)
            elif e.kind == "service":
                for r in st.conn().execute("SELECT id FROM chunks WHERE service=? AND is_doc=1 ORDER BY start_line LIMIT 6", (e.node_id.split(":", 1)[1],)):
                    put(r["id"], base * 0.6)
        if not scored:
            return []
        ids = list(scored)
        pred, params = ctx.sql_predicate("c")
        allowed: set[str] = set()
        for i in range(0, len(ids), 400):
            part = ids[i:i + 400]
            ph = ",".join(f":i{j}" for j in range(len(part)))
            q = f"SELECT c.id FROM chunks c WHERE c.id IN ({ph}) AND {pred}"
            allowed.update(r[0] for r in st.conn().execute(q, {**params, **{f"i{j}": v for j, v in enumerate(part)}}))
        ranked = sorted(((cid, s) for cid, s in scored.items() if cid in allowed), key=lambda x: (-x[1], x[0]))
        return ranked[:k]

    # ------------------------------------------------------------------ main
    def retrieve(self, query: str, ctx, *, use_graph: bool = False, k: int = 30, channels: tuple = ("bm25", "dense", "graph"),
                 entities: list[Entity] | None = None, extra_query: str = "") -> RetrievalResult:
        t = {}
        full_q = (query + " " + extra_query).strip() if extra_query else query
        ranks: dict[str, dict] = {}
        used: list[str] = []
        t0 = time.perf_counter()
        if entities is None and "graph" in channels and use_graph:
            entities = self.link(query, ctx)
        t["link"] = (time.perf_counter() - t0) * 1000
        if entities is None:
            entities = []

        def run(name: str, fn) -> None:
            t1 = time.perf_counter()
            res = fn()
            t[name] = (time.perf_counter() - t1) * 1000
            used.append(name)
            for r, (cid, s) in enumerate(res, start=1):
                ranks.setdefault(cid, {})[name] = (r, s)

        if "bm25" in channels:
            run("bm25", lambda: self._bm25(full_q, ctx, self.k_channel))
        if "dense" in channels:
            run("dense", lambda: self._dense(full_q, ctx, self.k_channel))
        if "graph" in channels and use_graph:
            run("graph", lambda: self._graph(entities, ctx, self.k_channel))
        t1 = time.perf_counter()
        fused = []
        for cid, ch in ranks.items():
            fused.append((cid, sum(1.0 / (self.rrf_k + r) for r, _ in ch.values()), ch))
        fused.sort(key=lambda x: (-x[1], x[0]))
        top = fused[:k]
        chunks = self.store.get_chunks([c for c, _, _ in top])
        cands: list[Candidate] = []
        violations = 0
        for cid, score, ch in top:
            c = chunks.get(cid)
            if c is None:
                continue
            if not ctx.can_read(c["team"], c["tier_rank"], c["service"]):  # post-filter ASSERTION
                violations += 1
                continue
            cands.append(Candidate(cid, c, score, ch))
        t["fuse"] = (time.perf_counter() - t1) * 1000
        return RetrievalResult(cands, entities, t, used, violations, query_tokens(full_q))
