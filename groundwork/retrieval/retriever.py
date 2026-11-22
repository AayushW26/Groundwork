"""Facade used by the agent, the eval ablations and the benchmarks."""
from __future__ import annotations

import time

from groundwork.index.embeddings import Embedder, get_embedder
from groundwork.index.store import Store
from groundwork.retrieval.hybrid import HybridRetriever, RetrievalResult
from groundwork.retrieval.pack import pack
from groundwork.retrieval.rerank import Reranker, get_reranker


class Retriever:
    def __init__(self, store: Store, embedder: Embedder | None = None, reranker: Reranker | None = None):
        self.store = store
        self.embedder = embedder or get_embedder()
        self.hybrid = HybridRetriever(store, self.embedder)
        self.reranker = reranker or get_reranker(store)

    def link(self, query: str, ctx):
        return self.hybrid.link(query, ctx)

    def search(self, query: str, ctx, *, use_graph: bool = False, rerank: bool = True, k: int = 30,
               channels: tuple = ("bm25", "dense", "graph"), entities=None, extra_query: str = "",
               rank_query: str | None = None) -> RetrievalResult:
        """Retrieve with `query` (+ optional expansion) and ALWAYS rerank against `rank_query` (the original question)."""
        res = self.hybrid.retrieve(query, ctx, use_graph=use_graph, k=k, channels=channels, entities=entities,
                                   extra_query=extra_query)
        if rerank and res.candidates:
            t0 = time.perf_counter()
            n_ch = max(len(res.channels_used), 1)
            res.candidates = self.reranker.rerank(rank_query or query, res.candidates, res.entities, n_ch)
            res.timings_ms["rerank"] = (time.perf_counter() - t0) * 1000
        return res

    def pack(self, res: RetrievalResult, **kw):
        return pack(res.candidates, self.store, **kw)
