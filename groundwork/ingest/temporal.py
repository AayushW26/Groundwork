"""Temporal graph: which commit touched or deleted which symbol.

For each of the last N commits we compute zero-context diff ranges, parse BOTH sides of every changed
Python file, and add

    commit:<sha> -MODIFIES-> symbol      (a line inside the symbol changed)
    commit:<sha> -REMOVES->  symbol      (the symbol existed before and is gone after)
    pr:<n>       -MERGED_AS-> commit:<sha>

Removed symbols get a node carrying `removed_in` / `removed_pr` / `removed_ts`, which is what lets a
doc that still names them be flagged as drifted.
"""
from __future__ import annotations

import json

from groundwork.ingest import gitutil as G
from groundwork.ingest.code_parser import Symbol, parse_python
from groundwork.ingest.ownership import Manifest
from groundwork.guard.redact import redact

SYMBOL_KINDS = ("method", "function", "constant", "class")


def _innermost(symbols: list[Symbol], line: int) -> Symbol | None:
    best = None
    for s in symbols:
        if s.kind == "module":
            continue
        if s.start_line <= line <= s.end_line:
            if best is None or (s.end_line - s.start_line) < (best.end_line - best.start_line):
                best = s
    return best


def _text(data: bytes | None) -> str:
    return redact(data.decode("utf-8", "replace"))[0] if data is not None else ""


def _parse(path: str, text: str) -> list[Symbol]:
    if not text:
        return []
    try:
        return parse_python(path, text).symbols
    except Exception:  # pragma: no cover - malformed historical file
        return []


def process_commits(repo, store, manifest: Manifest, live_ids: set[str], last_n: int = 30) -> dict:
    """Add temporal nodes/edges for commits not processed before. Returns stats."""
    done = set(store.kv_json("temporal_done", []) or [])
    commits = G.log(repo, last_n)
    nodes: list[dict] = []
    edges: list[dict] = []
    stats = {"commits": 0, "modifies": 0, "removes": 0}
    for c in commits:
        if c.sha in done:
            continue
        parent = c.parents[0] if c.parents else None
        files = G.changed_files(repo, c.sha, parent)
        own = [manifest.resolve(p) for _, p in files] or [manifest.default]
        worst = max(own, key=lambda o: o.tier_rank)
        pr = c.pr
        cid = f"commit:{c.sha}"
        nodes.append({"id": cid, "kind": "commit", "name": c.sha[:7], "service": worst.service, "team": worst.team,
                      "tier": worst.tier, "tier_rank": worst.tier_rank,
                      "meta": {"subject": c.subject, "ts": c.ts, "pr": pr, "author": c.author,
                               "files": [p for _, p in files][:200]}})
        if pr is not None:
            nodes.append({"id": f"pr:{pr}", "kind": "pr", "name": f"PR #{pr}", "service": worst.service, "team": worst.team,
                          "tier": worst.tier, "tier_rank": worst.tier_rank, "meta": {"pr": pr}})
            edges.append({"src": f"pr:{pr}", "dst": cid, "kind": "MERGED_AS", "confidence": 1.0})
        stats["commits"] += 1
        if parent is None:
            done.add(c.sha)
            continue
        for status, path in files:
            if not path.endswith(".py"):
                continue
            old = G.show_file(repo, parent, path) if status in ("M", "D") else None
            new = G.show_file(repo, c.sha, path) if status in ("M", "A") else None
            old_text, new_text = _text(old), _text(new)
            old_lines, new_lines = old_text.splitlines(), new_text.splitlines()
            old_syms, new_syms = _parse(path, old_text), _parse(path, new_text)
            own_f = manifest.resolve(path)
            new_by_q = {(s.kind, s.qualname): s for s in new_syms if s.kind in SYMBOL_KINDS}
            old_by_q = {(s.kind, s.qualname): s for s in old_syms if s.kind in SYMBOL_KINDS}
            modified: dict[str, Symbol] = {}
            if status == "M":
                for os_, ol, ns, nl in G.diff_ranges(repo, parent, c.sha, path):
                    for line in range(ns, ns + max(nl, 0)):
                        if line - 1 >= len(new_lines) or not new_lines[line - 1].strip():
                            continue  # blank lines never attribute a change to a symbol
                        s = _innermost(new_syms, line)
                        if s is not None:
                            modified[s.id] = s
                    if nl == 0:  # pure deletion: attribute to whichever old symbol lost the lines, if it survives
                        for line in range(os_, os_ + max(ol, 0)):
                            if line - 1 >= len(old_lines) or not old_lines[line - 1].strip():
                                continue
                            so = _innermost(old_syms, line)
                            if so is not None and (so.kind, so.qualname) in new_by_q:
                                sn = new_by_q[(so.kind, so.qualname)]
                                modified[sn.id] = sn
            for sid, s in modified.items():
                if (s.kind, s.qualname) not in old_by_q and status == "M":
                    pass  # newly added symbol: still "modifies" the file at this commit
                edges.append({"src": cid, "dst": sid, "kind": "MODIFIES", "confidence": 1.0})
                stats["modifies"] += 1
            removed = [s for k, s in old_by_q.items() if k not in new_by_q] if status in ("M", "D") else []
            for s in removed:
                edges.append({"src": cid, "dst": s.id, "kind": "REMOVES", "confidence": 1.0})
                stats["removes"] += 1
                if s.id not in live_ids:
                    nodes.append({"id": s.id, "kind": s.kind, "name": s.name, "qualname": s.qualname, "path": path,
                                  "service": own_f.service, "team": own_f.team, "tier": own_f.tier, "tier_rank": own_f.tier_rank,
                                  "meta": {"removed_in": c.sha, "removed_pr": pr, "removed_ts": c.ts, "subject": c.subject,
                                           "signature": s.signature, "start_line": s.start_line, "end_line": s.end_line}})
        done.add(c.sha)
    store.add_nodes(nodes, "temporal")
    store.add_edges(edges, "temporal")
    store.kv_set("temporal_done", json.dumps(sorted(done)))
    return stats
