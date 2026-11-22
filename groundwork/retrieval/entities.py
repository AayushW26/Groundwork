"""Entity linking through an in-memory phrase index.

Phrases come from graph nodes:
  exact identifier        TokenValidator, charge_endpoint, CACHE_TTL_SECONDS        weight 1.00
  qualname                TokenValidator.validate                                      1.00
  split-identifier n-gram "token validator" -> TokenValidator                          0.85
  bare function name      "validate"  (unique, non-generic)                            0.60
  service                 "checkout", "payments service"                               0.70
  PR reference            "PR #482", "#482"                                            1.00

ACL: an entity the principal may not read is never returned (the user can still TYPE the name;
nothing about the node is revealed back).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from groundwork.index.tokenizer import STOPWORDS, split_identifier, stem
from groundwork.ingest.callgraph import GENERIC_NAMES

_WORD = re.compile(r"[A-Za-z0-9]+")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_PR = re.compile(r"(?:\bPR\s*#?\s*|\bpull request\s*#?\s*|#)(\d{2,6})\b", re.I)

CODE_KINDS = ("class", "function", "method", "constant")


@dataclass
class Entity:
    node_id: str
    name: str
    kind: str
    score: float
    via: str
    service: str = ""
    path: str = ""
    removed: bool = False
    span: tuple = (0, 0)

    def as_dict(self) -> dict:
        return {"node_id": self.node_id, "name": self.name, "kind": self.kind, "score": round(self.score, 3), "via": self.via,
                "service": self.service, "path": self.path, "removed": self.removed}


def plain_words(text: str) -> list[tuple[str, int, int]]:
    return [(stem(m.group(0).lower()), m.start(), m.end()) for m in _WORD.finditer(text)]


class EntityIndex:
    def __init__(self, store):
        self.version = store.version()
        self.exact: dict[str, list[dict]] = {}
        self.phrases: dict[tuple, list[tuple[dict, float, str]]] = {}
        self.nodes: dict[str, dict] = {}
        rows = store.conn().execute(
            "SELECT id, kind, name, qualname, path, service, team, tier_rank, meta FROM nodes "
            "WHERE kind IN ('class','function','method','constant','service','pr')").fetchall()
        import json

        bare: dict[str, list[dict]] = {}
        for r in rows:
            n = dict(r)
            meta = json.loads(n["meta"]) if n["meta"] else {}
            n["removed"] = bool(meta.get("removed_in"))
            n["meta"] = meta
            self.nodes[n["id"]] = n
            kind, name, qual = n["kind"], n["name"], n["qualname"]
            if kind == "pr":
                continue
            if kind == "service":
                if meta.get("library"):
                    continue
                self._add_phrase((stem(name.lower()),), n, 0.70, "service")
                self._add_phrase((stem(name.lower()), "service"), n, 0.80, "service")
                self.exact.setdefault(name.lower(), []).append(n)
                continue
            self.exact.setdefault(name.lower(), []).append(n)
            if qual and qual != name:
                self.exact.setdefault(qual.lower(), []).append(n)
            parts = split_identifier(name)
            if len(parts) >= 2:
                self._add_phrase(tuple(stem(p) for p in parts), n, 0.85, "split")
            elif parts and kind in ("function", "method"):
                bare.setdefault(stem(parts[0]), []).append(n)
            elif parts and kind == "class":
                self._add_phrase((stem(parts[0]),), n, 0.85, "split")
        for w, ns in bare.items():
            if len(ns) <= 3 and ns[0]["name"] not in GENERIC_NAMES and len(w) >= 4 and w not in STOPWORDS:
                for n in ns:
                    self._add_phrase((w,), n, 0.60, "bare")
        self.max_n = max([len(k) for k in self.phrases] + [1])

    def _add_phrase(self, key: tuple, node: dict, weight: float, via: str) -> None:
        if all(k in STOPWORDS for k in key):
            return
        self.phrases.setdefault(key, []).append((node, weight, via))

    def link(self, query: str, ctx=None, limit: int = 12) -> list[Entity]:
        found: dict[str, Entity] = {}

        def consider(n: dict, score: float, via: str, span: tuple) -> None:
            if ctx is not None and not self._readable(ctx, n):
                return
            cur = found.get(n["id"])
            if cur is None or score > cur.score:
                found[n["id"]] = Entity(n["id"], n["qualname"] or n["name"], n["kind"], score, via, n.get("service", ""),
                                        n.get("path", ""), n.get("removed", False), span)

        # PR references
        for m in _PR.finditer(query):
            n = self.nodes.get(f"pr:{m.group(1)}")
            if n is not None:
                consider(n, 1.0, "pr", (m.start(), m.end()))
        # exact identifiers and dotted qualnames
        taken: list[tuple[int, int]] = []
        for m in _IDENT.finditer(query):
            tok = m.group(0)
            low = tok.lower()
            compound = "_" in tok or "." in tok or any(c.isupper() for c in tok[1:])
            cands = [c for c in (self.exact.get(low) or []) if c["kind"] != "service"]
            if not compound:
                # plain words only match an identifier written exactly that way (never `validator` -> VALIDATOR)
                cands = [c for c in cands if c["name"] == tok and len(tok) >= 5]
            if cands and len(cands) <= 3:
                for n in cands:
                    consider(n, 1.0 if compound else 0.6, "exact" if compound else "bare", (m.start(), m.end()))
                taken.append((m.start(), m.end()))
        # phrases (longest first), skipping spans already claimed by exact identifiers
        words = plain_words(query)
        used = [False] * len(words)
        for n_len in range(min(self.max_n, 5), 0, -1):
            for i in range(0, len(words) - n_len + 1):
                if any(used[i:i + n_len]):
                    continue
                key = tuple(w for w, _, _ in words[i:i + n_len])
                ents = self.phrases.get(key)
                if not ents:
                    continue
                s, e = words[i][1], words[i + n_len - 1][2]
                if any(a <= s and e <= b for a, b in taken):
                    continue
                for n, weight, via in ents:
                    consider(n, weight, via, (s, e))
                for j in range(i, i + n_len):
                    used[j] = True
        ents = sorted(found.values(), key=lambda e: (-e.score, e.removed, e.name))
        return ents[:limit]

    @staticmethod
    def _readable(ctx, n: dict) -> bool:
        return ctx.can_read(n.get("team", ""), int(n.get("tier_rank", 0)), n.get("service", ""))
