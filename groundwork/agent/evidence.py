"""Evidence registry. Every fact an answer may use becomes an `Evidence` item with a stable id (E1, E2, ...).

Live facts carry the EXACT numbers the answer will quote, so the verifier can ground them.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field


@dataclass
class Evidence:
    id: str
    kind: str  # chunk | deploy | incident | latency | series | call_rate | diff | impact | attribution | consistency | drift | access
    title: str
    text: str
    source: str  # tool call or path:lines
    chunk_id: str | None = None
    chunk_hash: str | None = None
    path: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    score: float | None = None
    key: str = ""
    meta: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "title": self.title, "text": self.text, "source": self.source,
                "chunk_id": self.chunk_id, "path": self.path, "start_line": self.start_line, "end_line": self.end_line,
                "score": self.score, "meta": self.meta}


class Registry:
    def __init__(self) -> None:
        self.items: list[Evidence] = []
        self._by_key: dict[str, Evidence] = {}
        self._lock = threading.Lock()

    def add(self, kind: str, title: str, text: str, source: str, key: str = "", **kw) -> Evidence:
        with self._lock:
            if key and key in self._by_key:
                return self._by_key[key]
            ev = Evidence(f"E{len(self.items) + 1}", kind, title, text, source, key=key, **kw)
            self.items.append(ev)
            if key:
                self._by_key[key] = ev
            return ev

    def get(self, ref: str) -> Evidence | None:
        for e in self.items:
            if e.id == ref:
                return e
        return None

    def by_key(self, key: str) -> Evidence | None:
        return self._by_key.get(key)

    def cite(self, *keys: str) -> str:
        ids = []
        for k in keys:
            e = self._by_key.get(k)
            if e is not None and e.id not in ids:
                ids.append(e.id)
        return f" [{', '.join(ids)}]" if ids else ""

    def ids_for(self, *keys: str) -> list[str]:
        return [self._by_key[k].id for k in keys if k in self._by_key]

    def by_id(self) -> dict[str, Evidence]:
        return {e.id: e for e in self.items}
