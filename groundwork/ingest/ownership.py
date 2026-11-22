"""Ownership manifest (`.groundwork/ownership.yaml`): path -> (team, tier, service)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from groundwork.config import TIER_RANK


@dataclass(frozen=True)
class Ownership:
    team: str
    tier: str
    service: str  # "" when the path is not owned by a service (e.g. root README)
    kind: str = "service"  # service | library | doc

    @property
    def tier_rank(self) -> int:
        return TIER_RANK[self.tier]


@lru_cache(maxsize=512)
def glob_to_regex(glob: str) -> re.Pattern:
    out = []
    i = 0
    while i < len(glob):
        c = glob[i]
        if c == "*":
            if glob[i:i + 3] == "**/":
                out.append("(?:.*/)?")
                i += 3
                continue
            if glob[i:i + 2] == "**":
                out.append(".*")
                i += 2
                continue
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(c))
        i += 1
    return re.compile("^" + "".join(out) + "$")


def glob_match(glob: str, path: str) -> bool:
    return bool(glob_to_regex(glob).match(path))


class Manifest:
    def __init__(self, data: dict):
        self.data = data or {}
        d = self.data.get("default", {})
        self.default = Ownership(d.get("team", "platform"), d.get("tier", "internal"), "", "doc")
        self.services: dict[str, dict] = self.data.get("services", {}) or {}
        self.path_rules = self.data.get("paths", []) or []
        self.doc_rules = self.data.get("documents", []) or []
        for name, s in self.services.items():
            if s.get("tier") not in TIER_RANK:
                raise ValueError(f"service {name}: unknown tier {s.get('tier')!r}")

    @classmethod
    def load(cls, repo: str | Path) -> "Manifest":
        p = Path(repo) / ".groundwork" / "ownership.yaml"
        if not p.exists():
            return cls({})
        return cls(yaml.safe_load(p.read_text(encoding="utf-8")))

    def service_of(self, path: str) -> str:
        for name, s in self.services.items():
            if any(glob_match(g, path) for g in s.get("paths", [])):
                return name
        return ""

    def resolve(self, path: str) -> Ownership:
        for r in self.path_rules:
            if glob_match(r["glob"], path):
                svc = r.get("service") or self.service_of(path)
                kind = self.services.get(svc, {}).get("kind", "service") if svc else "doc"
                return Ownership(r["team"], r["tier"], svc, kind)
        for r in self.doc_rules:
            if glob_match(r["glob"], path):
                svc = r.get("service", "")
                return Ownership(r["team"], r["tier"], svc, "doc")
        svc = self.service_of(path)
        if svc:
            s = self.services[svc]
            return Ownership(s["team"], s["tier"], svc, s.get("kind", "service"))
        return self.default

    def service_ownership(self, svc: str) -> Ownership | None:
        s = self.services.get(svc)
        if not s:
            return None
        return Ownership(s["team"], s["tier"], svc, s.get("kind", "service"))

    def real_services(self) -> list[str]:
        return [n for n, s in self.services.items() if s.get("kind", "service") == "service"]
