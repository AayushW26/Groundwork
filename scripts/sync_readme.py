"""Fill the generated benchmark block of README.md from eval/report.json and eval/scale_bench.json.

    python scripts/sync_readme.py            # rewrite README.md in place
    python scripts/sync_readme.py --check    # exit 1 if README.md is out of sync (a pre-commit check; CI does not run it
                                             # because `groundwork eval --gate` there rewrites report.json with its own latencies)

Everything between `<!-- BENCH:START -->`..`<!-- BENCH:END -->` is generated, so the README can never quote a
number that eval/REPORT.md does not contain. The "read these numbers honestly" bullets are generated from the
data as well (they flip wording if a result flips).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def f3(x: float) -> str:
    return f"{x:.3f}"


def load() -> tuple[dict, dict | None]:
    rep = json.loads((ROOT / "eval" / "report.json").read_text(encoding="utf-8"))
    sp = ROOT / "eval" / "scale_bench.json"
    return rep, (json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else None)


def render_bench(r: dict, s: dict | None) -> str:
    m, n, c = r["metrics"], r["naive"], r["cache"]
    L = [f"**Golden set: {r['items']} items** (lookup, docs, multi-hop, live metrics, incident root cause, security, abstention). "
         "Ground truth is independent of the system: code facts are hand-labelled from the repo, metric facts come from direct SQL on the "
         "telemetry DB, and security items carry canaries that must not appear in the answer **or in any evidence handed to the generator**. "
         "Full report: [`eval/REPORT.md`](eval/REPORT.md).", "",
         "| metric | naive RAG | **Groundwork** |", "|---|---|---|",
         f"| Recall@1 (source file) | {f3(n['recall_at_1'])} | **{f3(m['recall_at_1'])}** |",
         f"| Recall@5 | {f3(n['recall_at_5'])} | **{f3(m['recall_at_5'])}** |",
         f"| Recall@10 | {f3(n['recall_at_10'])} | **{f3(m['recall_at_10'])}** |",
         f"| MRR | {f3(n['mrr'])} | **{f3(m['mrr'])}** |",
         f"| Answer accuracy (all facts present, no leak; abstain items must abstain) | {f3(n['answer_accuracy'])} | **{f3(m['answer_accuracy'])}** |",
         f"| Claim support (deterministic verifier, before striking) | n/a | **{f3(m['faithfulness'])}** ({m['claims'] - m['claims_struck']}/{m['claims']}) |",
         f"| Leaking items (answer or evidence) | {n['leakage_items']} / {r['items']} | **{m['leakage_items']} / {r['items']}** |",
         f"| p50 / p95 latency, cache off | {n['latency_p50_ms']:.1f} / {n['latency_p95_ms']:.1f} ms | **{m['latency_p50_ms']:.0f} / {m['latency_p95_ms']:.0f} ms** |",
         f"| Cache hit rate · hit p50 / p95 | n/a | {c['hit_rate']:.2f} · {c['p50_ms']:.1f} / {c['p95_ms']:.1f} ms |", "",
         "| category | n | naive RAG | Groundwork |", "|---|---|---|---|"]
    for cat, v in sorted(r["by_category"].items()):
        L.append(f"| {cat} | {v['n']} | {f3(v['naive'])} | {f3(v['groundwork'])} |")
    if r.get("ablations"):
        a = r["ablations"]
        L += ["", "Retrieval ablations (same ACL, file-level ranks over the items that name a source file):", "",
              "| configuration | Recall@1 | Recall@5 | Recall@10 | MRR |", "|---|---|---|---|---|"]
        for name, x in a.items():
            L.append(f"| {name} | {f3(x['recall_at_1'])} | {f3(x['recall_at_5'])} | {f3(x['recall_at_10'])} | {f3(x['mrr'])} |")
    if s:
        g = s["hybrid_graph_rerank"]
        h = s["hybrid_rerank"]
        L += ["", f"**Scale benchmark** (`scripts/scale_bench.py`, real code: {', '.join(s['packages'])}). {s['files']} files / {s['loc']:,} LOC became "
              f"{s['chunks']:,} chunks, {s['nodes']:,} graph nodes and {s['edges']:,} edges. Full ingest {s['ingest_seconds']} s "
              f"({s['chunks_per_second']:.0f} chunks/s, one process, local embedder). A no-op re-ingest took {s['noop_reingest_seconds']} s and re-embedded "
              f"**{s['noop_reembedded']}** chunks. ACL-filtered retrieval over {s['queries']} docstring-derived queries, {g['passes']} passes: "
              f"**hybrid + graph + rerank p50 {g['p50_ms']} ms / p95 {g['p95_ms']} ms** (p95 range across passes {g['p95_range_ms'][0]}-{g['p95_range_ms'][1]} ms); "
              f"hybrid + rerank without the graph channel p50 {h['p50_ms']} ms / p95 {h['p95_ms']} ms (range {h['p95_range_ms'][0]}-{h['p95_range_ms'][1]}). "
              f"Latency was measured on a shared Windows laptop with browsers running, hence the pass-to-pass spread."]
    L += ["", "**Gates** (`eval/gates.yaml`): " + "; ".join(f"{k} {'<=' if k in ('leakage_items', 'latency_p95_ms') else '>='} {r['gates'][k]} → "
                                                            f"{'PASS' if ok else 'FAIL'} ({m[k]:.3f})" for k, ok in r["gate_results"].items()) + ".", ""]
    L += ["**Read these numbers honestly.**", "", *honest_notes(r, s)]
    return "\n".join(L)


def honest_notes(r: dict, s: dict | None) -> list[str]:
    m, a = r["metrics"], r.get("ablations") or {}
    out = [f"- The demo corpus is tiny (about 30 files), so file-level recall saturates: Recall@5 = {f3(m['recall_at_5'])} and Recall@10 = {f3(m['recall_at_10'])}. "
           "Recall@1 and MRR are the discriminating retrieval metrics."]
    if a:
        hy, gr, rr = a["Hybrid RRF"], a["+ graph channel"], a["+ rerank"]
        d = gr["recall_at_1"] - hy["recall_at_1"]
        out.append(f"- The graph channel {'raises' if d > 0 else 'lowers' if d < 0 else 'does not change'} Recall@1 on this set "
                   f"({f3(hy['recall_at_1'])} → {f3(gr['recall_at_1'])})"
                   + (", which is why the router only uses the graph for dependency and change questions and plain hybrid retrieval for lookups." if d < 0 else "."))
        d2 = rr["recall_at_1"] - gr["recall_at_1"]
        out.append(f"- The local reranker {'raises' if d2 > 0 else 'lowers' if d2 < 0 else 'does not change'} Recall@1 ({f3(gr['recall_at_1'])} → {f3(rr['recall_at_1'])}). "
                   "It is a hand-calibrated feature scorer, not a cross-encoder; managed or self-hosted rerankers are the intended production setting and were not run here (no keys).")
    fails = r["failures"]
    out.append(f"- {len(fails)} of {r['items']} golden items fail"
               + (": " + "; ".join(f"`{x['id']}` ({x['reasons'][0]})" for x in fails[:4]) + "." if fails else "."))
    out.append("- The golden set was used while developing the router, the CRAG thresholds and the composer, so it is a **development set, not a blind hold-out**. "
               "Expect lower numbers on questions written by someone else.")
    out.append("- Claim support comes from Groundwork's own deterministic verifier; the optional Ragas adapter (`groundwork eval --llm`) is the independent judge and was not run here (no API key).")
    return out


def splice(text: str, tag: str, body: str) -> str:
    pat = re.compile(rf"(<!-- {tag}:START -->)(.*?)(<!-- {tag}:END -->)", re.S)
    if not pat.search(text):
        raise SystemExit(f"README.md is missing the <!-- {tag}:START --> / <!-- {tag}:END --> markers")
    return pat.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(3)}", text)


def build(readme: str) -> str:
    r, s = load()
    return splice(readme, "BENCH", render_bench(r, s))


def main(argv: list[str]) -> int:
    p = ROOT / "README.md"
    cur = p.read_text(encoding="utf-8")
    new = build(cur)
    if "--check" in argv:
        if new != cur:
            print("README.md is out of sync with eval/report.json; run: python scripts/sync_readme.py")
            return 1
        print("README.md matches eval/report.json")
        return 0
    p.write_text(new, encoding="utf-8", newline="\n")
    print("README.md updated")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
