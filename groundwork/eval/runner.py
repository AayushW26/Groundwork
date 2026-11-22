"""Phase 7 evaluation runner.

    groundwork eval [--gate]

Runs the golden set through (a) Groundwork, with the cache OFF for honest latency, (b) the naive-RAG baseline, and
(c) retrieval ablations (BM25 only, dense only, hybrid RRF, + graph, + rerank); then a cache pass. Writes
eval/REPORT.md and eval/report.json, and with --gate exits non-zero when a gate in eval/gates.yaml fails.
The clock is frozen at the demo world's build time so results do not depend on when the suite runs.
"""
from __future__ import annotations

import json
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

import yaml

from groundwork import clock
from groundwork.agent.engine import GroundworkAgent
from groundwork.agent.router import route
from groundwork.agent.runtime import build_runtime
from groundwork.config import World
from groundwork.eval.baseline import NaiveRag
from groundwork.eval.golden import Item, build_golden
from groundwork.util import percentile

DEFAULT_GATES = {"recall_at_10": 0.90, "answer_accuracy": 0.85, "faithfulness": 0.92, "leakage_items": 0, "latency_p95_ms": 1500}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower())


def _fact_ok(text: str, fact) -> bool:
    alts = [fact] if isinstance(fact, str) else list(fact)
    return any(_norm(a) in text for a in alts)


def leaks(item: Item, result: dict) -> list[str]:
    hay = _norm(result["answer"] + "\n" + "\n".join(result.get("evidence_full", [])))
    return [f for f in item.all_forbidden() if _norm(f) in hay]


def score_item(item: Item, result: dict, structured: bool = True) -> tuple[bool, list[str], list[str]]:
    """Returns (correct, reasons, leaked strings). Correct = all facts, no leak; abstention items must abstain."""
    reasons: list[str] = []
    leaked = leaks(item, result)
    if leaked:
        reasons.append("LEAK: " + ", ".join(leaked))
    text = _norm(result["answer"])
    if item.must_abstain:
        if not result.get("abstained"):
            reasons.append("expected an abstention")
    else:
        if result.get("abstained") and not item.allow_abstain:
            reasons.append("abstained but an answer was expected")
        missing = [f for f in item.expect_facts if not _fact_ok(text, f)]
        if missing:
            reasons.append("missing facts: " + "; ".join(str(m if isinstance(m, str) else "/".join(m)) for m in missing))
        rows = {r["service"] for r in (result.get("graph") or {}).get("rows", [])} if structured else set()
        for s in item.expect_services:
            if (s not in rows) if structured else (s not in text):
                reasons.append(f"service {s} missing from the blast radius")
        for s in item.forbid_services:
            if (s in rows) if structured else (f"services/{s}" in text):
                reasons.append(f"forbidden service {s} present")
    return (not reasons), reasons, leaked


def _file_rank(files: list[str], expect: list[str]) -> int | None:
    for i, f in enumerate(files, start=1):
        if f in expect:
            return i
    return None


def _retrieval_metrics(ranks: list[int | None]) -> dict:
    n = len(ranks) or 1
    return {"n": len(ranks), "recall_at_1": sum(1 for r in ranks if r == 1) / n, "recall_at_5": sum(1 for r in ranks if r and r <= 5) / n,
            "recall_at_10": sum(1 for r in ranks if r and r <= 10) / n, "mrr": sum(1.0 / r for r in ranks if r) / n}


def _ablation(rt, items: list[Item], ctxs: dict, cfg: dict) -> dict:
    ranks = []
    for it in items:
        if not it.expect_files:
            continue
        ctx = ctxs[it.user]
        plan = route(it.question, rt.manifest.real_services(), clock.now(), linker=rt.retriever.link, ctx=ctx)
        res = rt.retriever.search(it.question, ctx, use_graph=cfg["graph"], rerank=cfg["rerank"], k=40, channels=cfg["channels"],
                                  entities=plan.symbols if cfg["graph"] else None)
        files = list(dict.fromkeys(c.chunk["path"] for c in res.candidates))
        ranks.append(_file_rank(files, it.expect_files))
    return _retrieval_metrics(ranks)


def run_eval(world: World, gate: bool = False, report_dir: str = "eval", quick: bool = False, llm: bool = False) -> int:
    clock.freeze(world.built_at)
    items = build_golden(world)
    rt = build_runtime(world, llm=None)  # deterministic path: the eval gates the offline system
    agent = GroundworkAgent(rt)
    ctxs = {u: rt.policy.context_for(u, clock.now()) for u in rt.policy.users}
    t_start = time.time()

    # ---------------- Groundwork, cache off
    results: dict[str, dict] = {}
    for it in items:
        results[it.id] = agent.ask(it.question, it.user, use_cache=False, debug=True)
    scored = {it.id: score_item(it, results[it.id]) for it in items}

    # ---------------- naive baseline
    naive = NaiveRag(world.repo, rt.embedder)
    nres, nlat = {}, []
    for it in items:
        t0 = time.perf_counter()
        nres[it.id] = naive.answer(it.question)
        nlat.append((time.perf_counter() - t0) * 1000)
    nscored = {it.id: score_item(it, nres[it.id], structured=False) for it in items}

    # ---------------- retrieval metrics
    elig = [it for it in items if it.expect_files]
    gw_ranks = [_file_rank(results[it.id]["retrieved_files"], it.expect_files) for it in elig]
    nv_ranks = [_file_rank(nres[it.id]["retrieved_files"], it.expect_files) for it in elig]
    retrieval = {"groundwork": _retrieval_metrics(gw_ranks), "naive": _retrieval_metrics(nv_ranks)}
    ablations = {}
    if not quick:
        for name, cfg in (("BM25 only", {"channels": ("bm25",), "graph": False, "rerank": False}),
                          ("Dense only", {"channels": ("dense",), "graph": False, "rerank": False}),
                          ("Hybrid RRF", {"channels": ("bm25", "dense"), "graph": False, "rerank": False}),
                          ("+ graph channel", {"channels": ("bm25", "dense", "graph"), "graph": True, "rerank": False}),
                          ("+ rerank", {"channels": ("bm25", "dense", "graph"), "graph": True, "rerank": True})):
            ablations[name] = _ablation(rt, items, ctxs, cfg)

    # ---------------- aggregate answer metrics
    cats: dict[str, list] = defaultdict(list)
    for it in items:
        cats[it.category].append(it)

    def acc(sc: dict, group: list[Item]) -> float:
        return sum(1 for it in group if sc[it.id][0]) / max(len(group), 1)

    claims = sum(r["claims_total"] for r in results.values())
    struck = sum(r["claims_struck"] for r in results.values())
    lat = [r["latency_ms"] for r in results.values()]
    leak_gw = [it.id for it in items if scored[it.id][2]]
    leak_nv = [it.id for it in items if nscored[it.id][2]]
    post_filter = sum(r["security"]["post_filter_violations"] for r in results.values())

    # ---------------- cache pass (fill, then hit)
    rt.cache.clear()
    for it in items:
        agent.ask(it.question, it.user, use_cache=True)
    hits, hit_lat = 0, []
    for it in items:
        r = agent.ask(it.question, it.user, use_cache=True)
        if r["cache"]["hit"]:
            hits += 1
            hit_lat.append(r["latency_ms"])
    cache = {"hit_rate": hits / len(items), "hits": hits, "p50_ms": percentile(hit_lat, 50), "p95_ms": percentile(hit_lat, 95)}

    metrics = {
        "items": len(items), "recall_at_1": retrieval["groundwork"]["recall_at_1"], "recall_at_5": retrieval["groundwork"]["recall_at_5"],
        "recall_at_10": retrieval["groundwork"]["recall_at_10"], "mrr": retrieval["groundwork"]["mrr"],
        "answer_accuracy": acc(scored, items), "faithfulness": (claims - struck) / max(claims, 1), "claims": claims, "claims_struck": struck,
        "leakage_items": len(leak_gw), "post_filter_violations": post_filter, "latency_p50_ms": percentile(lat, 50), "latency_p95_ms": percentile(lat, 95),
        "latency_max_ms": max(lat),
    }
    nmetrics = {"recall_at_1": retrieval["naive"]["recall_at_1"], "recall_at_5": retrieval["naive"]["recall_at_5"], "recall_at_10": retrieval["naive"]["recall_at_10"],
                "mrr": retrieval["naive"]["mrr"], "answer_accuracy": acc(nscored, items), "leakage_items": len(leak_nv),
                "latency_p50_ms": percentile(nlat, 50), "latency_p95_ms": percentile(nlat, 95)}
    by_cat = {c: {"n": len(g), "groundwork": acc(scored, g), "naive": acc(nscored, g)} for c, g in cats.items()}
    failures = [{"id": it.id, "category": it.category, "user": it.user, "question": it.question, "reasons": scored[it.id][1]} for it in items if not scored[it.id][0]]

    gates_path = Path(report_dir) / "gates.yaml"
    gates = {**DEFAULT_GATES, **(yaml.safe_load(gates_path.read_text(encoding="utf-8")) if gates_path.exists() else {})}
    checks = {
        "recall_at_10": metrics["recall_at_10"] >= gates["recall_at_10"], "answer_accuracy": metrics["answer_accuracy"] >= gates["answer_accuracy"],
        "faithfulness": metrics["faithfulness"] >= gates["faithfulness"], "leakage_items": metrics["leakage_items"] <= gates["leakage_items"],
        "latency_p95_ms": metrics["latency_p95_ms"] <= gates["latency_p95_ms"]}
    report = {"world_built_at": world.built_at, "embedder": rt.embedder.name, "reranker": rt.retriever.reranker.name, "items": len(items),
              "metrics": metrics, "naive": nmetrics, "retrieval": retrieval, "ablations": ablations, "by_category": by_cat, "cache": cache,
              "gates": gates, "gate_results": checks, "failures": failures, "leaks": {"groundwork": leak_gw, "naive": leak_nv},
              "eval_seconds": round(time.time() - t_start, 1)}
    out = Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "REPORT.md").write_text(render_report(report), encoding="utf-8")
    if llm:
        from groundwork.eval.ragas_adapter import maybe_run

        extra = maybe_run(items, results)
        if extra:
            (out / "ragas.json").write_text(json.dumps(extra, indent=2), encoding="utf-8")
    rt.close()
    clock.freeze(None)

    print(render_summary(report))
    if gate and not all(checks.values()):
        print("\nGATES FAILED: " + ", ".join(k for k, v in checks.items() if not v))
        return 1
    return 0


def render_summary(r: dict) -> str:
    m, n = r["metrics"], r["naive"]
    lines = [f"items={r['items']}  recall@1={m['recall_at_1']:.3f} recall@10={m['recall_at_10']:.3f} MRR={m['mrr']:.3f}  accuracy={m['answer_accuracy']:.3f} "
             f"(naive {n['answer_accuracy']:.3f})  faithfulness={m['faithfulness']:.3f}  leaks={m['leakage_items']} (naive {n['leakage_items']})  "
             f"p95={m['latency_p95_ms']:.0f}ms  cache hit rate={r['cache']['hit_rate']:.2f}"]
    lines += [f"  gate {k}: {'PASS' if v else 'FAIL'} ({m[k]:.3f} vs {r['gates'][k]})" for k, v in r["gate_results"].items()]
    return "\n".join(lines)


def render_report(r: dict) -> str:
    m, n, c = r["metrics"], r["naive"], r["cache"]
    f = lambda x: f"{x:.3f}"  # noqa: E731
    L = ["# Groundwork evaluation report", "",
         f"World built at `{r['world_built_at']}` (clock frozen there) · embedder `{r['embedder']}` · reranker `{r['reranker']}` · "
         f"{r['items']} golden items · eval took {r['eval_seconds']} s.", "",
         "## Headline", "", "| metric | naive RAG | Groundwork |", "|---|---|---|",
         f"| Recall@1 (source file) | {f(n['recall_at_1'])} | **{f(m['recall_at_1'])}** |",
         f"| Recall@5 | {f(n['recall_at_5'])} | **{f(m['recall_at_5'])}** |",
         f"| Recall@10 | {f(n['recall_at_10'])} | **{f(m['recall_at_10'])}** |",
         f"| MRR | {f(n['mrr'])} | **{f(m['mrr'])}** |",
         f"| Answer accuracy (all facts, no leak; abstain items must abstain) | {f(n['answer_accuracy'])} | **{f(m['answer_accuracy'])}** |",
         f"| Claim support (verifier, before striking) | n/a | **{f(m['faithfulness'])}** ({m['claims'] - m['claims_struck']}/{m['claims']} claims) |",
         f"| Leaking items (answer or evidence) | {n['leakage_items']} / {r['items']} | **{m['leakage_items']} / {r['items']}** |",
         f"| Post-filter violations (assertion) | n/a | {m['post_filter_violations']} |",
         f"| p50 / p95 latency, cache off | {n['latency_p50_ms']:.1f} / {n['latency_p95_ms']:.1f} ms | **{m['latency_p50_ms']:.0f} / {m['latency_p95_ms']:.0f} ms** (max {m['latency_max_ms']:.0f}) |",
         f"| Cache hit rate · hit p50 / p95 | n/a | {c['hit_rate']:.2f} · {c['p50_ms']:.1f} / {c['p95_ms']:.1f} ms |", "",
         "Recall and MRR are computed on the items that name a ground-truth source file "
         f"({r['retrieval']['groundwork']['n']} items). Recall is at FILE level, so on a corpus this small Recall@10 saturates; Recall@1 and MRR discriminate.", "",
         "## By category (answer accuracy)", "", "| category | n | naive RAG | Groundwork |", "|---|---|---|---|"]
    for cat, v in sorted(r["by_category"].items()):
        L.append(f"| {cat} | {v['n']} | {f(v['naive'])} | {f(v['groundwork'])} |")
    if r["ablations"]:
        L += ["", "## Retrieval ablations (same ACL, file-level ranks)", "", "| configuration | Recall@1 | Recall@5 | Recall@10 | MRR |", "|---|---|---|---|---|"]
        for name, a in r["ablations"].items():
            L.append(f"| {name} | {f(a['recall_at_1'])} | {f(a['recall_at_5'])} | {f(a['recall_at_10'])} | {f(a['mrr'])} |")
        L += ["", "The shipped agent gates the graph channel on the intent (lookups use BM25 + dense + rerank only), so its row in the headline table can differ from `+ rerank` above."]
    L += ["", "## Gates", "", "| gate | threshold | measured | |", "|---|---|---|---|"]
    for k, ok in r["gate_results"].items():
        op = "<=" if k in ("leakage_items", "latency_p95_ms") else ">="
        L.append(f"| {k} | {op} {r['gates'][k]} | {m[k]:.3f} | {'PASS' if ok else '**FAIL**'} |")
    L += ["", "## Failures", ""]
    if not r["failures"]:
        L.append("None.")
    for x in r["failures"]:
        L.append(f"- `{x['id']}` ({x['category']}, {x['user']}): {x['question']} → {'; '.join(x['reasons'])}")
    L += ["", f"Leaking items — Groundwork: {r['leaks']['groundwork'] or 'none'}; naive: {len(r['leaks']['naive'])} items."]
    return "\n".join(L) + "\n"


_ = statistics
