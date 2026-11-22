"""Rerankers behind one interface. Scores are calibrated to 0..1 so CRAG can threshold them.

* `LocalReranker`   IDF-weighted coverage, symbol hits, bigram proximity, channel agreement and
                    absolute RRF fusion (offline, deterministic)
* `VoyageReranker`  rerank-2.5          (VOYAGE_API_KEY)
* `CohereReranker`  Rerank 4            (COHERE_API_KEY, model via GROUNDWORK_COHERE_RERANK_MODEL)
* `HFCrossEncoder`  Qwen3-Reranker / jina-reranker-v3 / BGE-reranker-v2-m3 self-hosted
                    (GROUNDWORK_RERANKER=hf:<model id>, needs sentence-transformers)
"""
from __future__ import annotations

import math
import os

from groundwork.config import RRF_K
from groundwork.index.tokenizer import COMMON_WORDS, QUERY_STOP, SYNONYMS_STEMMED, query_tokens, tokens
from groundwork.retrieval.hybrid import Candidate


class Reranker:
    name = "base"

    def rerank(self, query: str, cands: list[Candidate], entities: list | None = None, n_channels: int = 3) -> list[Candidate]:
        raise NotImplementedError


SYNONYM_CREDIT = 0.5  # a chunk that has a synonym of a question word (helper ~ client) earns half that word's coverage


class LocalReranker(Reranker):
    name = "local-calibrated"
    WEIGHTS = {"coverage": 0.38, "symbol": 0.17, "prox": 0.12, "agree": 0.10, "rrf": 0.13, "entity": 0.10}

    def __init__(self, store):
        self.store = store

    def _idf(self, df: dict, n: int):
        def idf(t: str) -> float:
            d = max(df.get(t, 0), 1)
            return math.log(1.0 + (n - d + 0.5) / (d + 0.5))
        return idf

    def rerank(self, query, cands, entities=None, n_channels=3):
        if not cands:
            return cands
        df, n_docs = self.store.get_df()
        idf = self._idf(df, max(n_docs, 1))

        def filler(t: str) -> bool:
            # an ordinary English word that occurs nowhere in the corpus ("live" in "where do X live?") cannot match any
            # chunk, so it says nothing about relevance; topical unseen words ("kafka") still count against a chunk
            return t in COMMON_WORDS and df.get(t, 0) == 0

        q = [t for t in query_tokens(query) if not filler(t)]
        qseq = [t for t in tokens(query, QUERY_STOP) if not filler(t)]
        bigrams = list(zip(qseq, qseq[1:]))
        total_idf = sum(idf(t) for t in q) or 1.0
        entity_ids = {e.node_id for e in (entities or [])}
        mentioning: set[str] = set()  # docs that name a linked entity are about it
        for e in (entities or [])[:8]:
            mentioning.update(ed["src"] for ed in self.store.edges_in(e.node_id, ("MENTIONS",)))
        con = self.store.conn()
        max_rrf = max(n_channels, 1) / (RRF_K + 1)
        rids = [c.chunk["rowid"] for c in cands]
        fts = {r["rowid"]: r for r in con.execute(
            f"SELECT rowid, symbol, body FROM chunks_fts WHERE rowid IN ({','.join('?' * len(rids))})", rids)}  # one query, not 30
        for c in cands:
            row = fts.get(c.chunk["rowid"])
            body = row["body"].split() if row else []
            sym = set(row["symbol"].split()) if row else set()
            dset = set(body)
            cov = sum(idf(t) * (1.0 if t in dset else SYNONYM_CREDIT if any(s in dset for s in SYNONYMS_STEMMED.get(t, ())) else 0.0)
                      for t in q) / total_idf
            symc = sum(idf(t) for t in q if t in sym) / total_idf
            prox = 0.0
            if bigrams:
                pos: dict[str, list[int]] = {}
                for i, w in enumerate(body):
                    pos.setdefault(w, []).append(i)
                hit = 0
                for a, b in bigrams:
                    pa, pb = pos.get(a), pos.get(b)
                    if pa and pb and any(0 < abs(i - j) <= 3 for i in pa[:20] for j in pb[:20]):
                        hit += 1
                prox = hit / len(bigrams)
            agree = len(c.channels) / max(n_channels, 1)
            feats = {"coverage": cov, "symbol": symc, "prox": prox, "agree": agree, "rrf": min(c.rrf / max_rrf, 1.0),
                     "entity": 1.0 if c.id in entity_ids else (0.7 if c.id in mentioning else 0.0)}
            c.features = feats
            c.rerank = round(min(1.0, sum(self.WEIGHTS[k] * v for k, v in feats.items())), 4)
        return sorted(cands, key=lambda c: (-c.rerank, -c.rrf, c.id))


class _HttpReranker(Reranker):
    url = ""
    key_env = ""

    def __init__(self, api_key: str | None = None, client=None, model: str = ""):
        import httpx

        self.api_key = api_key or os.environ.get(self.key_env, "")
        self.client = client or httpx.Client(timeout=30.0)
        self.model = model

    def _payload(self, query: str, docs: list[str]) -> dict:  # pragma: no cover
        raise NotImplementedError

    def rerank(self, query, cands, entities=None, n_channels=3):
        if not cands:
            return cands
        docs = [c.chunk["index_text"][:3000] for c in cands]
        r = self.client.post(self.url, json=self._payload(query, docs), headers={"Authorization": f"Bearer {self.api_key}"})
        r.raise_for_status()
        for item in r.json().get("data") or r.json().get("results") or []:
            c = cands[item["index"]]
            c.rerank = round(float(item["relevance_score"]), 4)
        return sorted(cands, key=lambda c: (-c.rerank, -c.rrf, c.id))


class VoyageReranker(_HttpReranker):
    url = "https://api.voyageai.com/v1/rerank"
    key_env = "VOYAGE_API_KEY"
    name = "voyage-rerank-2.5"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.model = self.model or os.environ.get("GROUNDWORK_VOYAGE_RERANK_MODEL", "rerank-2.5")

    def _payload(self, query, docs):
        return {"query": query, "documents": docs, "model": self.model, "top_k": len(docs)}


class CohereReranker(_HttpReranker):
    url = "https://api.cohere.com/v2/rerank"
    key_env = "COHERE_API_KEY"
    name = "cohere-rerank-4"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.model = self.model or os.environ.get("GROUNDWORK_COHERE_RERANK_MODEL", "rerank-v4.0-pro")

    def _payload(self, query, docs):
        return {"query": query, "documents": docs, "model": self.model, "top_n": len(docs)}


class HFCrossEncoder(Reranker):
    """Self-hosted cross-encoder (Qwen3-Reranker, jina-reranker-v3, BGE-reranker-v2-m3...)."""

    def __init__(self, model_id: str):
        from sentence_transformers import CrossEncoder  # optional dependency

        self.name = f"hf:{model_id}"
        self.model = CrossEncoder(model_id, trust_remote_code=True)

    def rerank(self, query, cands, entities=None, n_channels=3):
        if not cands:
            return cands
        scores = self.model.predict([(query, c.chunk["index_text"][:3000]) for c in cands])
        for c, s in zip(cands, scores):
            c.rerank = round(1.0 / (1.0 + math.exp(-float(s))), 4)
        return sorted(cands, key=lambda c: (-c.rerank, -c.rrf, c.id))


def get_reranker(store, kind: str | None = None) -> Reranker:
    kind = (kind or os.environ.get("GROUNDWORK_RERANKER") or "auto").lower()
    if kind == "local":
        return LocalReranker(store)
    if kind.startswith("hf:"):
        return HFCrossEncoder(kind[3:])
    if kind in ("voyage", "auto") and os.environ.get("VOYAGE_API_KEY"):
        return VoyageReranker()
    if kind in ("cohere", "auto") and os.environ.get("COHERE_API_KEY"):
        return CohereReranker()
    return LocalReranker(store)
