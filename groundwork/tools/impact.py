"""graph_impact: who depends on this change?

Reverse call-graph BFS over CALLS + INSTANTIATES from the changed symbols, stopping at nodes the
principal cannot read. Results are aggregated by service with the best call path (file:line per hop),
corroborated against the architecture diagram, and complemented by the services that are NOT on any
path (`independent`). `withheld` says whether anything was cut off by permissions, never WHAT.
"""
from __future__ import annotations

import re
from collections import deque

from groundwork.ingest.ownership import Manifest

PR_REF = re.compile(r"^(?:PR\s*#?|pr:|#)\s*(\d+)$", re.I)
HEX_REF = re.compile(r"^[0-9a-f]{7,40}$", re.I)
KIND_RANK = {"function": 0, "method": 0, "class": 1, "constant": 1, "module": 2}


def _readable(ctx, n: dict) -> bool:
    return ctx.can_read(n.get("team", ""), int(n.get("tier_rank", 0)), n.get("service", ""))


def resolve_seeds(store, ctx, target: str) -> dict:
    """Map a target (PR#n, commit sha, symbol, service:x) to seed symbol nodes."""
    t = target.strip()
    info: dict = {"kind": "symbol", "label": t}
    seeds, removed, hidden = [], [], 0
    commit_id = None
    m = PR_REF.match(t)
    if m:
        pr = int(m.group(1))
        edges = store.edges_out(f"pr:{pr}", ("MERGED_AS",))
        if edges:
            commit_id = edges[0]["dst"]
        info = {"kind": "pr", "label": f"PR #{pr}", "pr": pr}
    elif t.startswith("commit:") or HEX_REF.match(t):
        sha = t.split(":", 1)[-1]
        rows = store.conn().execute("SELECT id FROM nodes WHERE kind='commit' AND id LIKE ?", (f"commit:{sha}%",)).fetchall()
        if rows:
            commit_id = rows[0]["id"]
        info = {"kind": "commit", "label": sha[:7]}
    if commit_id:
        cn = store.node(commit_id)
        if cn is None or not _readable(ctx, cn):
            return {"info": info, "seeds": [], "removed": [], "hidden": 1, "commit": None}
        info["commit"] = commit_id.split(":", 1)[1]
        info["subject"] = cn["meta"].get("subject", "")
        info["pr"] = cn["meta"].get("pr")
        for e in store.edges_out(commit_id, ("MODIFIES", "REMOVES")):
            n = store.node(e["dst"])
            if n is None:
                continue
            if not _readable(ctx, n):
                hidden += 1
                continue
            (removed if e["kind"] == "REMOVES" else seeds).append(n)
        return {"info": info, "seeds": seeds, "removed": removed, "hidden": hidden, "commit": commit_id}
    if t.startswith("service:"):
        svc = t.split(":", 1)[1]
        info = {"kind": "service", "label": svc}
        for n in store.nodes_where("service=? AND kind IN ('function','method','class')", (svc,)):
            if _readable(ctx, n):
                seeds.append(n)
            else:
                hidden += 1
        return {"info": info, "seeds": seeds, "removed": [], "hidden": hidden, "commit": None}
    rows = store.nodes_where("(id=? OR qualname=? OR name=?) AND kind IN ('function','method','class','constant')", (t, t, t))
    for n in rows:
        if n["meta"].get("removed_in"):
            if _readable(ctx, n):
                removed.append(n)
            else:
                hidden += 1
        elif _readable(ctx, n):
            seeds.append(n)
            if n["kind"] == "class":  # "who depends on the validator" means any use of the class, methods included
                for m in store.nodes_where("path=? AND kind='method' AND qualname LIKE ?", (n["path"], n["qualname"] + ".%")):
                    if not m["meta"].get("removed_in") and _readable(ctx, m):
                        seeds.append(m)
        else:
            hidden += 1
    return {"info": info, "seeds": seeds, "removed": removed, "hidden": hidden, "commit": None}


def graph_impact(store, manifest: Manifest, ctx, target: str, depth: int = 4, max_nodes: int = 600) -> dict:
    depth = max(1, min(int(depth), 6))
    res = resolve_seeds(store, ctx, target)
    seeds = [s for s in res["seeds"] if s["kind"] != "module"]
    withheld_nodes: set[str] = set()
    hidden_seed = res["hidden"]
    dist: dict[str, int] = {s["id"]: 0 for s in seeds}
    parent: dict[str, tuple[str, dict]] = {}
    nodes: dict[str, dict] = {s["id"]: s for s in seeds}
    q = deque(s["id"] for s in seeds)
    while q and len(dist) < max_nodes:
        cur = q.popleft()
        d = dist[cur]
        if d >= depth:
            continue
        in_edges = store.edges_in(cur, ("CALLS", "INSTANTIATES"))
        callers = store.nodes([e["src"] for e in in_edges])
        for e in sorted(in_edges, key=lambda e: (-e["confidence"], e["src"])):
            src = e["src"]
            if src in dist:
                continue
            n = callers.get(src)
            if n is None:
                continue
            if not _readable(ctx, n):
                withheld_nodes.add(src)  # traversal stops here; we only count what was cut off
                continue
            dist[src] = d + 1
            parent[src] = (cur, e)
            nodes[src] = n
            q.append(src)

    seed_services = sorted({s["service"] for s in seeds if s["service"]})

    def path_for(nid: str) -> list[dict]:
        steps = []
        while nid in parent:
            prev, e = parent[nid]
            a, b = nodes[nid], nodes[prev]
            steps.append({"caller": a["qualname"] if a["kind"] != "module" else f"{a['path'].rsplit('/', 1)[-1]} (module level)",
                          "caller_id": a["id"], "callee": b["qualname"], "callee_id": b["id"], "file": a["path"],
                          "line": e["line"], "kind": e["kind"], "confidence": e["confidence"]})
            nid = prev
        return steps

    by_service: dict[str, list[str]] = {}
    for nid, n in nodes.items():
        if nid in {s["id"] for s in seeds}:
            continue
        svc = n["service"]
        if svc and svc not in seed_services:
            by_service.setdefault(svc, []).append(nid)
        elif svc and svc in seed_services:
            by_service.setdefault(svc + "#internal", []).append(nid)

    def quality(nid: str):
        steps = path_for(nid)
        ctor_seed = 1 if steps and steps[-1]["callee"].endswith("__init__") else 0  # behaviour changes beat constructor plumbing
        return (dist[nid], ctor_seed, 1 if any(s["kind"] == "INSTANTIATES" for s in steps) else 0,
                -min([s["confidence"] for s in steps] or [1.0]), KIND_RANK.get(nodes[nid]["kind"], 3), nid)

    diagram = {(e["src"], e["dst"]) for e in store.edges_of_kind("DIAGRAM_CALLS")}
    depends = {(e["src"], e["dst"]) for e in store.edges_of_kind("DEPENDS_ON")}
    dependents = []
    for svc, ids in by_service.items():
        if svc.endswith("#internal"):
            continue
        best = min(ids, key=quality)
        steps = path_for(best)
        info = manifest.service_ownership(svc)
        meta = manifest.services.get(svc, {})
        dependents.append({
            "service": svc, "team": info.team if info else "", "depth": dist[best], "library": meta.get("kind") == "library",
            "confidence": round(min([s["confidence"] for s in steps] or [1.0]), 2), "path": steps,
            "entry": nodes[best]["qualname"], "entry_file": nodes[best]["path"], "entry_line": nodes[best]["meta"].get("start_line"),
            "n_symbols": len(ids),
            "entries": [{"caller": nodes[i]["qualname"], "callee": (path_for(i) or [{"callee": ""}])[-1]["callee"],
                         "file": nodes[i]["path"], "line": (path_for(i) or [{"line": 0}])[0]["line"]}
                        for i in sorted(ids, key=quality)[:4]],
            "diagram": any((f"service:{svc}", f"service:{t}") in diagram for t in seed_services),
            "code_dependency": any((f"service:{svc}", f"service:{t}") in depends for t in seed_services)})
    dependents.sort(key=lambda d: (d["depth"], d["service"]))
    reached = {d["service"] for d in dependents}
    independent = []
    for svc in manifest.real_services():
        if svc in reached or svc in seed_services:
            continue
        if ctx.can_read_service(svc):
            independent.append(svc)
    service_level = []
    for svc in seed_services:
        for e in store.edges_in(f"service:{svc}", ("DEPENDS_ON", "DIAGRAM_CALLS")):
            dep = e["src"].split(":", 1)[1]
            if dep not in service_level and dep not in seed_services and ctx.can_read_service(dep):
                service_level.append(dep)
    n_withheld = len(withheld_nodes) + hidden_seed
    return {
        "target": res["info"], "found": bool(seeds or res["removed"]),
        "seeds": [{"id": s["id"], "qualname": s["qualname"], "kind": s["kind"], "path": s["path"], "service": s["service"],
                   "start_line": s["meta"].get("start_line"), "end_line": s["meta"].get("end_line")} for s in seeds],
        "removed": [{"id": s["id"], "qualname": s["qualname"], "kind": s["kind"], "path": s["path"], "service": s["service"],
                     "removed_in": s["meta"].get("removed_in"), "removed_pr": s["meta"].get("removed_pr")} for s in res["removed"]],
        "seed_services": seed_services, "dependents": dependents, "service_level_dependents": sorted(service_level), "independent": sorted(independent),
        "withheld": n_withheld > 0, "withheld_count": n_withheld,
        "nodes_visited": len(dist), "depth": depth,
    }
