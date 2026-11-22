"""Scale benchmark on REAL code: index installed packages and measure ingest + retrieval.

    python scripts/scale_bench.py [--packages sqlglot,pydantic,...] [--queries 300] [--out eval/scale_bench.json]

Reports: files, LOC, chunks, graph edges; full-ingest time and chunks/s (one CPU, local embedder); a no-op
re-ingest (must re-embed 0 chunks); and ACL-filtered retrieval latency p50/p95 for hybrid + graph + rerank.
Queries are the first sentence of random docstrings, so they resemble real "what does X do" questions.
"""
from __future__ import annotations

import argparse
import json
import json
import os
import random
import re
import site
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from groundwork.authz.rebac import AccessContext, User  # noqa: E402
from groundwork.index.embeddings import LocalHashEmbedder  # noqa: E402
from groundwork.index.store import Store  # noqa: E402
from groundwork.ingest.ownership import Manifest  # noqa: E402
from groundwork.ingest.pipeline import ingest  # noqa: E402
from groundwork.retrieval.retriever import Retriever  # noqa: E402
from groundwork.util import percentile  # noqa: E402

DEFAULT_PACKAGES = "sqlglot,langchain_core,pydantic,langgraph,mcp,fastapi,starlette,httpx,anyio"


def site_packages() -> Path:
    for p in site.getsitepackages():
        if (Path(p) / "fastapi").exists():
            return Path(p)
    raise SystemExit("could not find site-packages with the benchmark packages installed")


def count_loc(root: Path, pkgs: list[str]) -> tuple[int, int]:
    loc = files = 0
    for pkg in pkgs:
        for dp, _dn, fn in os.walk(root / pkg):
            for f in fn:
                if f.endswith(".py"):
                    files += 1
                    with open(os.path.join(dp, f), encoding="utf-8", errors="ignore") as fh:
                        loc += sum(1 for _ in fh)
    return loc, files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packages", default=DEFAULT_PACKAGES)
    ap.add_argument("--queries", type=int, default=300)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "eval" / "scale_bench.json"))
    a = ap.parse_args()
    pkgs = a.packages.split(",")
    sp = site_packages()
    loc, nfiles = count_loc(sp, pkgs)
    print(f"corpus: {len(pkgs)} packages, {nfiles} files, {loc:,} LOC")
    emb = LocalHashEmbedder()
    tmp = tempfile.mkdtemp(prefix="gw_scale_")
    store = Store(Path(tmp) / "scale.db")
    t0 = time.perf_counter()
    rep = ingest(sp, store, emb, include=pkgs, repo_name="site-packages", manifest=Manifest({}), progress=lambda m: print("  " + m))
    full = time.perf_counter() - t0
    print(f"full ingest: {full:.1f}s  {rep.chunks:,} chunks ({rep.chunks / full:.0f} chunks/s)  {rep.edges:,} graph edges  embedded {rep.embedded:,}")
    t0 = time.perf_counter()
    rep2 = ingest(sp, store, emb, include=pkgs, repo_name="site-packages", manifest=Manifest({}))
    noop = time.perf_counter() - t0
    print(f"no-op re-ingest: {noop:.1f}s  re-embedded {rep2.embedded} chunks  rewritten {rep2.chunks_rewritten}")

    now = datetime.now(timezone.utc)
    ctx = AccessContext(User("bench", clearance="internal"), now, 1, True, (), {}, {}, Manifest({}))
    retr = Retriever(store, emb)
    rows = store.conn().execute("SELECT id, qualname, meta FROM chunks WHERE kind IN ('function','method','class') AND length(meta) > 60").fetchall()
    rnd = random.Random(7)
    qs: list[tuple[str, str]] = []
    for r in rnd.sample(rows, min(len(rows), a.queries * 3)):
        doc = (json.loads(r["meta"]).get("docstring") or "").strip().splitlines()
        first = re.split(r"(?<=[.!?])\s", doc[0])[0] if doc else ""
        if 5 <= len(first.split()) <= 18:
            qs.append((first, r["id"]))
        if len(qs) >= a.queries:
            break
    # warm caches (dense matrix, ACL mask, entity index, df)
    for q, _ in qs[:15]:
        retr.search(q, ctx, use_graph=True)
    out = {"packages": pkgs, "files": nfiles, "loc": loc, "chunks": rep.chunks, "edges": rep.edges, "nodes": rep.nodes,
           "ingest_seconds": round(full, 1), "chunks_per_second": round(rep.chunks / full, 1), "noop_reingest_seconds": round(noop, 1),
           "noop_reembedded": rep2.embedded, "queries": len(qs), "embedder": emb.name}
    # Latency is noisy on a shared machine, so each configuration is measured in several passes: the headline is the
    # MEDIAN pass and the full range is reported next to it.
    for label, graph in (("hybrid_graph_rerank", True), ("hybrid_rerank", False)):
        passes, hit10 = [], 0
        for _ in range(a.passes):
            lat = []
            hit10 = 0
            for q, want in qs:
                t = time.perf_counter()
                res = retr.search(q, ctx, use_graph=graph, k=30)
                lat.append((time.perf_counter() - t) * 1000)
                if want in [c.id for c in res.candidates[:10]]:
                    hit10 += 1
            passes.append((percentile(lat, 50), percentile(lat, 95)))
        p50s, p95s = sorted(p[0] for p in passes), sorted(p[1] for p in passes)
        out[label] = {"p50_ms": round(p50s[len(p50s) // 2], 1), "p95_ms": round(p95s[len(p95s) // 2], 1),
                      "p95_range_ms": [round(p95s[0], 1), round(p95s[-1], 1)], "passes": a.passes,
                      "chunk_recall_at_10": round(hit10 / len(qs), 3)}
        print(f"{label}: median-pass p50 {out[label]['p50_ms']} ms, p95 {out[label]['p95_ms']} ms "
              f"(p95 across {a.passes} passes {out[label]['p95_range_ms'][0]}-{out[label]['p95_range_ms'][1]} ms; docstring->chunk recall@10 {out[label]['chunk_recall_at_10']})")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":

    main()
