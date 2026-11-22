"""Budgeted MMR packing with reserved slots for documentation."""
from __future__ import annotations

import numpy as np

from groundwork.retrieval.hybrid import Candidate
from groundwork.util import est_tokens


def pack(cands: list[Candidate], store, *, budget_tokens: int = 2400, lam: float = 0.7, doc_slots: int = 2,
         floor: float = 0.0, max_items: int = 10, doc_floor_ratio: float = 0.5) -> list[Candidate]:
    """Select chunks maximizing relevance - redundancy under a token budget.

    `doc_slots` chunks are reserved for documentation (when they are relevant enough) so a code-heavy
    top-k cannot crowd out the RFC that explains the *why*.
    """
    pool = [c for c in cands if c.rerank >= floor]
    if not pool:
        return []
    vecs = store.vectors_for([c.id for c in pool])
    top = max(c.rerank for c in pool)
    selected: list[Candidate] = []
    used = 0

    def cost(c: Candidate) -> int:
        return est_tokens(c.chunk["text"][:1600]) + 20

    docs = [c for c in pool if c.chunk["is_doc"] and c.rerank >= max(floor, top * doc_floor_ratio)]
    for c in docs[:doc_slots]:
        if used + cost(c) <= budget_tokens or not selected:
            selected.append(c)
            used += cost(c)
    rest = [c for c in pool if c not in selected]
    while rest and len(selected) < max_items:
        best, best_val = None, -1e9
        for c in rest:
            v = vecs.get(c.id)
            sim = 0.0
            if v is not None and selected:
                sim = max(float(np.dot(v, vecs[s.id])) for s in selected if s.id in vecs) if any(s.id in vecs for s in selected) else 0.0
            val = lam * c.rerank - (1 - lam) * sim
            if val > best_val:
                best, best_val = c, val
        assert best is not None
        rest.remove(best)
        if used + cost(best) > budget_tokens and selected:
            continue
        selected.append(best)
        used += cost(best)
    return sorted(selected, key=lambda c: (-c.rerank, c.id))
