"""Gather: structured, tool-backed analyses that register evidence containing the exact numbers an answer will use.

    gather_change      deploys -> affected service -> change-point onset -> graph_impact per candidate -> attribution
                       -> latency_compare for every visible service -> call-rate jump -> git_show -> consistency -> drift
    gather_dependency  graph_impact on the linked entity (or PR) plus the diff
    gather_live        deploy/incident listings and series summaries with change points
"""
from __future__ import annotations

import re
from datetime import timedelta

from groundwork import clock
from groundwork.agent.analysis import (attribute_deploys, consistency as consistency_check, detect_change_point)
from groundwork.agent.evidence import Registry
from groundwork.agent.router import Plan, Window

_METRIC_WORDS = re.compile(r"latenc|p9\d|p50|error|rps|traffic|throughput")
CHANGE_LOOKBACK_H = 21 * 24
DEFAULT_SERIES_H = 72


def f0(x) -> str:
    return f"{x:.0f}"


def fd(x) -> str:
    return f"{x:+.0f}"


def fp(x) -> str:
    return f"{x:+.0f}%"


def rdelta(before: float, after: float) -> int:
    """Delta of the DISPLAYED (rounded) numbers, so 320 -> 881 always reads +561."""
    return int(f0(after)) - int(f0(before))


def metric_unit(metric: str) -> str:
    return {"p50_ms": "ms", "p95_ms": "ms", "p99_ms": "ms", "error_rate": "", "rps": "rps"}.get(metric, "")


def sha7(s: str | None) -> str:
    return (s or "")[:7]


def _ts(d: dict) -> "clock.datetime":
    return clock.parse_iso(d["ts"])


def _real_services(rt, ctx) -> list[str]:
    return [s for s in rt.manifest.real_services() if ctx.can_read_service(s)]


def isolated_windows(cands: list[dict]) -> dict[str, int]:
    """After-window length for each candidate: never extend past the NEXT candidate deploy, so a decoy is
    compared at its own time and not contaminated by the real regression that comes later."""
    order = sorted(cands, key=_ts)
    out = {}
    for i, d in enumerate(order):
        a_start = clock.ceil_hour(_ts(d))
        hrs = 6
        if i + 1 < len(order):
            hrs = int((_ts(order[i + 1]) - a_start).total_seconds() // 3600)
        out[d["id"]] = max(1, min(6, hrs))
    return out


def traced_many(gw, trace, calls: list, user: str) -> list:
    """Run a concurrent tool batch under one `tool.batch` span, then record one `tool.<name>` span per call
    (timed by the gateway) so every tool invocation is visible with its pinned gen_ai.tool.name."""
    with trace.span("tool.batch", n=len(calls), tools=",".join(n for n, _ in calls)):
        res = gw.call_many(calls, user)
    for r in res:
        trace.add(f"tool.{r.name}", r.ms, **{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": r.name})
    return res


def gather_change(rt, ctx, plan: Plan, reg: Registry, trace) -> dict:
    gw, user = rt.gateway, ctx.user.id
    now = clock.now()
    metric = plan.metric
    out: dict = {"kind": "change", "found": False, "metric": metric, "window": plan.window.as_dict() if plan.window else None,
                 "affected": plan.affected, "withheld": False, "withheld_count": 0, "candidates": []}

    def call(name, args):
        with trace.span(f"tool.{name}", **{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name}):
            return gw.call(name, args, user)

    def many(calls):
        return traced_many(gw, trace, calls, user)

    r = call("recent_deploys", {"since_hours": CHANGE_LOOKBACK_H})
    all_deploys = r.data.get("deploys", [])
    win = plan.window
    if plan.pr_refs:
        cands = [d for d in all_deploys if d.get("pr") in plan.pr_refs]
    elif win:
        cands = [d for d in all_deploys if win.start <= _ts(d) < win.end]
    else:
        cands = [d for d in all_deploys if _ts(d) >= now - timedelta(hours=DEFAULT_SERIES_H)]
    cands.sort(key=_ts)
    out["candidates"] = cands
    label = win.label if win else "the last 72 hours"
    if not cands:
        reg.add("deploy", "Deploys in window", f"No deploys were found in {label} (recent_deploys).", "recent_deploys", key="deploys")
        return out
    reg.add("deploy", "Deploys in window", f"Deploys in {label} (recent_deploys): " + "; ".join(
        f"{d['service']} {d['version']} (PR #{d['pr']}, {sha7(d['sha'])}) at {d['ts']}" for d in sorted(cands, key=_ts)) + ".",
        "recent_deploys", key="deploys")

    # affected service: named in the question, else the visible service with the largest regression
    services = _real_services(rt, ctx)
    affected = plan.affected
    if affected is None:
        res = many([("latency_series", {"service": s, "since": clock.iso(now - timedelta(hours=DEFAULT_SERIES_H)), "metric": metric}) for s in services])
        best, best_rel = None, 0.0
        for s, rr in zip(services, res):
            cp = detect_change_point(rr.data.get("points", []))
            if cp and cp.direction == "up" and cp.rel > best_rel:
                best, best_rel = s, cp.rel
        affected = best
    if affected is None:
        return out
    out["affected"] = affected
    if not ctx.can_read_service(affected):
        out["affected_withheld"] = True
        out["withheld"] = True
        return out

    windows = isolated_windows(cands)
    calls: list[tuple[str, dict]] = [("latency_series", {"service": affected, "since": clock.iso(now - timedelta(hours=DEFAULT_SERIES_H)), "metric": metric}),
                                     ("list_incidents", {"status": "open"})]
    for d in cands:
        target = f"PR#{d['pr']}" if d.get("pr") else f"service:{d['service']}"
        calls.append(("graph_impact", {"target": target}))
        calls.append(("latency_compare", {"service": affected, "at": d["ts"], "window_hours": windows[d["id"]], "metric": metric}))
        calls.append(("latency_compare", {"service": d["service"], "at": d["ts"], "window_hours": windows[d["id"]], "metric": metric}))
    res = many(calls)
    series = res[0].data
    incidents = res[1].data.get("incidents", [])
    impacts, compares, own_compares = {}, {}, {}
    for i, d in enumerate(cands):
        base = 2 + 3 * i
        impacts[d["id"]] = res[base].data
        compares[d["id"]] = res[base + 1].data
        own_compares[d["id"]] = res[base + 2].data
    cp = detect_change_point(series.get("points", []))
    out["series"] = {"service": affected, "points": series.get("points", []), "change_point": cp.as_dict() if cp else None, "metric": metric}
    attrs = attribute_deploys(cands, cp.onset if cp else None, affected, impacts, compares, own_compares)
    out["attribution"] = [a.as_dict() for a in attrs]
    out["impacts"] = impacts
    out["isolated_compares"] = compares
    withheld_count = sum(i.get("withheld_count", 0) for i in impacts.values())
    top = attrs[0] if attrs else None
    if top is None or top.score < 0.45 or cp is None:
        out["found"] = bool(cp)
        out["top"] = top.deploy if top else None
        out["confident"] = False
        out["incidents"] = incidents
        out["withheld"] = withheld_count > 0
        out["withheld_count"] = withheld_count
        _register_partial(reg, out, affected, metric)
        return out
    deploy = top.deploy
    out["top"] = deploy
    out["top_attr"] = top.as_dict()
    second = attrs[1].score if len(attrs) > 1 else 0.0
    out["margin"] = round(top.score - second, 3)
    out["confident"] = top.score >= 0.6 and (top.score - second) >= 0.2
    impact = impacts[deploy["id"]]
    out["impact"] = impact

    # round 3: observed effect on every readable service, call-rate jump, the diff
    ref = f"PR#{deploy['pr']}" if deploy.get("pr") else deploy.get("sha", "")
    calls3 = [("latency_compare", {"service": s, "at": deploy["ts"], "window_hours": 6, "metric": metric}) for s in services]
    calls3.append(("dependency_calls", {"target": deploy["service"], "at": deploy["ts"]}))
    calls3.append(("git_show", {"ref": ref}))
    calls3.extend(("latency_series", {"service": s, "since": clock.iso(now - timedelta(hours=DEFAULT_SERIES_H)), "metric": metric}) for s in services)
    res3 = many(calls3)
    out["all_series"] = {s: res3[len(services) + 2 + i].data for i, s in enumerate(services)}
    obs = {s: res3[i].data for i, s in enumerate(services)}
    calls_data = res3[len(services)].data
    diff = res3[len(services) + 1].data
    out["compares"] = obs
    out["calls"] = calls_data
    out["diff"] = diff
    out["incidents"] = incidents

    predicted = [x["service"] for x in impact.get("dependents", []) if not x.get("library")]
    cons = consistency_check(predicted, obs, deploy["service"])
    out["consistency"] = cons
    out["found"] = True
    out["withheld"] = impact.get("withheld", False) or withheld_count > 0
    out["withheld_count"] = impact.get("withheld_count", 0)

    # drift findings that name this PR (ACL-filtered by the principal's context)
    drift = [f for f in rt.store.findings(ctx, "doc_drift") if f["detail"].get("removed_pr") == deploy.get("pr")]
    out["drift"] = drift
    _register_full(reg, out, rt, ctx)
    return out


def _cmp_text(svc: str, cmp: dict, metric: str) -> str | None:
    if not cmp or cmp.get("withheld") or cmp.get("before_avg") is None or cmp.get("after_avg") is None:
        return None
    u = metric_unit(metric)
    return (f"{svc} {metric} around {cmp['at']}: average {f0(cmp['before_avg'])} {u} over {cmp['before_n']} hourly buckets before, "
            f"{f0(cmp['after_avg'])} {u} over {cmp['after_n']} after; change {fd(rdelta(cmp['before_avg'], cmp['after_avg']))} {u} ({fp(cmp['delta_pct'])}).")


def _register_partial(reg: Registry, out: dict, affected: str, metric: str) -> None:
    cp = out["series"].get("change_point")
    if cp:
        reg.add("series", f"{affected} change point", _series_text(affected, metric, cp), f"latency_series({affected})", key=f"series:{affected}")


def _series_text(svc: str, metric: str, cp: dict) -> str:
    u = metric_unit(metric)
    return (f"Change point in {svc} {metric}: onset at {cp['onset']}; mean {f0(cp['before_mean'])} {u} across {cp['n_before']} hourly buckets before, "
            f"{f0(cp['after_mean'])} {u} across {cp['n_after']} after; shift {fd(rdelta(cp['before_mean'], cp['after_mean']))} {u} ({fp(cp['rel'] * 100)}).")


def _register_full(reg: Registry, out: dict, rt, ctx) -> None:
    metric, affected = out["metric"], out["affected"]
    deploy, impact, diff, cons = out["top"], out["impact"], out["diff"], out["consistency"]
    u = metric_unit(metric)
    cp = out["series"].get("change_point")
    if cp:
        reg.add("series", f"{affected} change point", _series_text(affected, metric, cp), f"latency_series({affected})", key=f"series:{affected}")
    for s, cmp in out["compares"].items():
        t = _cmp_text(s, cmp, metric)
        if t:
            reg.add("latency", f"{s} {metric} before/after", t, f"latency_compare({s}, {deploy['ts']})", key=f"cmp:{s}")
    # diff
    if diff.get("found") and not diff.get("withheld", False) or (diff.get("found") and diff.get("files")):
        c = diff["commit"]
        mod = diff["symbols"]["modified"]
        rem = diff["symbols"]["removed"]
        parts = [f"PR #{c['pr']} ({c['short']}) \"{c['subject']}\" was committed at {c['ts']} and changed {len(diff['files'])} file(s): " + ", ".join(f["path"] for f in diff["files"]) + "."]
        if rem:
            parts.append("Removed symbols: " + "; ".join(
                f"{s['qualname']} ({s['kind']}, {s['path']}:{s['start_line']}-{s['end_line']} in the previous version)" for s in rem) + ".")
        if mod:
            parts.append("Modified symbols: " + "; ".join(
                f"{s['qualname']} ({s['kind']}, {s['path']}:{s['start_line']}-{s['end_line']})" for s in mod if s["kind"] != "module") + ".")
        if c.get("body"):
            parts.append("Commit message: " + " ".join(c["body"].split())[:400])
        reg.add("diff", f"PR #{c['pr']} diff", " ".join(parts), f"git_show(PR#{c['pr']})", key="diff", meta={"sha": c["sha"]})
    # documentation that names the changed or removed symbols (the docs this change makes relevant, or stale)
    doc_ids: list[str] = []
    for sym in (diff.get("symbols", {}).get("removed", []) + diff.get("symbols", {}).get("modified", [])):
        doc_ids.extend(e["src"] for e in rt.store.edges_in(sym["id"], ("MENTIONS",)))
    out["doc_chunks"] = []
    for cid, ch in rt.store.get_chunks(list(dict.fromkeys(doc_ids))).items():
        if ctx.can_read(ch["team"], ch["tier_rank"], ch["service"]):
            out["doc_chunks"].append(ch)
            reg.add("chunk", ch["symbol"] or ch["path"], ch["index_text"][:1800], f"{ch['path']}:{ch['start_line']}-{ch['end_line']}",
                    key=f"chunk:{ch['id']}", chunk_id=ch["id"], chunk_hash=ch["content_hash"], path=ch["path"], start_line=ch["start_line"],
                    end_line=ch["end_line"], meta={"kind": ch["kind"], "tier": ch["tier"], "service": ch["service"], "why": "mentions changed code"})
    # impact summary + per-service rows
    deps = impact.get("dependents", [])
    changed = ", ".join(s["qualname"] for s in impact.get("seeds", []))
    itext = (f"graph_impact(PR#{deploy['pr']}): changed symbols {changed}. {len(deps)} dependent services via reverse call graph: "
             + (", ".join(d["service"] for d in deps) or "none") + ". Services with no call path to the changed code: "
             + (", ".join(impact.get("independent", [])) or "none") + ".")
    reg.add("impact", "Blast radius summary", itext, f"graph_impact(PR#{deploy['pr']})", key="impact")
    for d in deps:
        e0 = d["path"][0] if d["path"] else {"caller": d["entry"], "callee": "", "file": d["entry_file"], "line": 0, "confidence": d["confidence"]}
        cmp = out["compares"].get(d["service"])
        txt = (f"{d['service']} (owner team {d['team']}) calls {e0['callee']} through {e0['caller']} ({e0['file']}:{e0['line']}), "
               f"depth {d['depth']}, call-graph confidence {d['confidence']:.2f}; the architecture diagram "
               + ("shows this dependency" if d["diagram"] else "does not show this dependency") + ".")
        ct = _cmp_text(d["service"], cmp, metric)
        if ct:
            txt += " Observed: " + ct
        reg.add("impact", f"{d['service']} dependency", txt, f"graph_impact(PR#{deploy['pr']})", key=f"svc:{d['service']}",
                meta={"service": d["service"], "path": d["path"]})
    ind = []
    for s in impact.get("independent", []):
        ct = _cmp_text(s, out["compares"].get(s), metric)
        ind.append(ct or f"{s}: no data")
    if ind:
        reg.add("impact", "Services not on the call path", "No call path from the changed code reaches: " + " ".join(ind), "latency_compare", key="indep")
    # call-rate jump
    calls = out["calls"]
    if calls.get("callers") and not calls.get("withheld"):
        rows = []
        for c in calls["callers"]:
            if c["before_per_min"] is not None and c["after_per_min"] is not None and c.get("ratio") is not None:
                rows.append(f"{c['src']} {c['before_per_min']:.0f} to {c['after_per_min']:.0f} calls/min (x{c['ratio']:.0f})")
        if rows:
            reg.add("call_rate", f"Calls into {deploy['service']}", f"Calls per minute into {deploy['service']} ({calls['callers'][0]['endpoint']}) around {calls['at']}: " + "; ".join(rows) + ".",
                    f"dependency_calls({deploy['service']})", key="calls")
    # attribution
    attr_rows = []
    for a in out["attribution"]:
        d = a["deploy"]
        attr_rows.append(f"{d['service']} {d['version']} (PR #{d['pr']}, {d['ts']}) scored {a['score']:.2f}: " + "; ".join(a["reasons"]))
    reg.add("attribution", "Deploy attribution", "Attribution of the regression to candidate deploys (temporal lead <= 2 h, structural link to "
            f"{affected}, effect at the deploy's own time, own-service flatness): " + " | ".join(attr_rows) + ".", "attribution", key="attr")
    # consistency
    reg.add("consistency", "Predicted vs observed", (
        "Predicted by the call graph to regress: " + (", ".join(cons["predicted"]) or "none")
        + ". Observed regressed (p95 up at least 25% and 20 ms): " + (", ".join(cons["observed_regressed"]) or "none")
        + f". Matched {len(cons['matched'])} of {len(cons['predicted'])}; unpredicted regressions: "
        + (", ".join(cons["unpredicted_regressions"]) or "none") + "; predicted but flat: " + (", ".join(cons["predicted_but_flat"]) or "none") + "."),
        "consistency", key="consistency")
    # ruled out decoys at their own time
    for a in out["attribution"][1:]:
        d = a["deploy"]
        cmp = out["isolated_compares"].get(d["id"])
        t = _cmp_text(affected, cmp, metric)
        reg.add("attribution", f"{d['service']} deploy ruled out",
                f"{d['service']} {d['version']} (PR #{d['pr']}) deployed at {d['ts']}, {a['lead_hours']:.1f} h before the regression onset. "
                + (f"Compared at its own time: " + t if t else "No comparison data.") + f" Attribution score {a['score']:.2f}.",
                "attribution", key=f"ruled:{d['id']}")
    # drift
    for i, f in enumerate(out.get("drift", [])):
        dt = f["detail"]
        reg.add("drift", "Stale documentation", f"{dt['doc']} (section {dt['heading']}) still references {dt['symbol']}, which was removed in PR #{dt['removed_pr']} ({sha7(dt['removed_in'])}) after the document was last updated.",
                dt["doc"], key=f"drift:{i}", meta=dt)
    # incidents (open, on affected or in the blast radius)
    related = {affected} | {d["service"] for d in deps} | {deploy["service"]}
    for inc in out.get("incidents", []):
        if inc["service"] in related:
            reg.add("incident", f"Incident {inc['id']}", f"{inc['id']} ({inc['severity']}, {inc['status']}) opened {inc['opened_at']}: {inc['title']}; commander {inc['commander']}; service {inc['service']}.",
                    "list_incidents", key=f"incident:{inc['id']}")
    if out.get("withheld"):
        reg.add("access", "Withheld results", "Some dependent code paths were withheld because they are outside the requester's permissions.", "access", key="access")


def gather_dependency(rt, ctx, plan: Plan, reg: Registry, trace) -> dict:
    gw, user = rt.gateway, ctx.user.id
    out: dict = {"kind": "dependency", "found": False, "target": None, "withheld": False, "withheld_count": 0}
    target = None
    if plan.pr_refs:
        target = f"PR#{plan.pr_refs[0]}"
    else:
        ents = [e for e in plan.symbols if e.kind in ("class", "function", "method", "constant")]
        if ents:
            target = ents[0].name
        elif plan.services:
            target = f"service:{plan.services[0]}"
    if target is None:
        return out
    out["target"] = target
    with trace.span("tool.graph_impact", **{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "graph_impact"}):
        impact = gw.call("graph_impact", {"target": target}, user).data
    out["impact"] = impact
    out["found"] = bool(impact.get("found"))
    out["withheld"] = impact.get("withheld", False)
    out["withheld_count"] = impact.get("withheld_count", 0)
    if not impact.get("found"):
        return out
    deps = impact.get("dependents", [])
    changed = ", ".join(s["qualname"] for s in impact.get("seeds", [])) or target
    removed = ", ".join(s["qualname"] for s in impact.get("removed", []) if s["kind"] in ("class", "function", "constant"))
    reg.add("impact", "Dependents summary", (
        (f"{impact['target']['label']} removed {removed}. " if removed and impact.get("target", {}).get("kind") == "pr" else "") +
        f"graph_impact({target}): reverse call graph from {changed}. {len(deps)} dependent services: "
        + (", ".join(d["service"] for d in deps) or "none") + ". Services with no call path: " + (", ".join(impact.get("independent", [])) or "none") + "."),
        f"graph_impact({target})", key="impact")
    for d in deps:
        e0 = d["path"][0] if d["path"] else {"caller": d["entry"], "callee": "", "file": d["entry_file"], "line": 0}
        reg.add("impact", f"{d['service']} dependency", (
            f"{d['service']} (owner team {d['team']}) calls {e0['callee']} through {e0['caller']} ({e0['file']}:{e0['line']}), depth {d['depth']}, "
            f"call-graph confidence {d['confidence']:.2f}; the architecture diagram " + ("shows this dependency" if d["diagram"] else "does not show this dependency") + "."),
            f"graph_impact({target})", key=f"svc:{d['service']}", meta={"service": d["service"]})
    if impact.get("independent"):
        reg.add("impact", "Services not on the call path", "No call path reaches: " + ", ".join(impact["independent"]) + ".", f"graph_impact({target})", key="indep")
    if impact.get("withheld"):
        reg.add("access", "Withheld results", "Some dependents were withheld because they are outside the requester's permissions.", "access", key="access")
    return out


def gather_live(rt, ctx, plan: Plan, reg: Registry, trace) -> dict:
    gw, user = rt.gateway, ctx.user.id
    now = clock.now()
    win = plan.window or Window(now - timedelta(hours=24), now, "last 24 hours")
    metric = plan.metric
    q = plan.question.lower()
    out: dict = {"kind": "live", "found": False, "window": win.as_dict(), "metric": metric, "series": {}, "deploys": None, "incidents": None}
    calls: list[tuple[str, dict]] = []
    want_deploys = "deploy" in q or "release" in q or "rollout" in q
    want_inc = "incident" in q or "commander" in q or "outage" in q
    want_metric = bool(_METRIC_WORDS.search(q)) or not (want_deploys or want_inc)
    if want_deploys:
        calls.append(("recent_deploys", {"since_iso": clock.iso(win.start), "until_iso": clock.iso(win.end)}))
    if want_inc:
        args = {"status": "open"} if "open" in q or "current" in q or "ongoing" in q else {}
        if plan.window and plan.window.label.startswith("last") and "open" not in q:
            args["since_hours"] = max(1.0, (win.end - win.start).total_seconds() / 3600.0)
        calls.append(("list_incidents", args))
    svcs = plan.services or ([] if not want_metric else [s for s in rt.manifest.real_services()][:7])
    if want_metric and plan.services:
        svcs = plan.services
    if want_metric:
        calls.extend(("latency_series", {"service": s, "since": clock.iso(win.start), "until": clock.iso(win.end), "metric": metric}) for s in svcs)
    if not calls:
        return out
    res = traced_many(gw, trace, calls, user)
    i = 0
    withheld = 0
    if want_deploys:
        d = res[i].data
        i += 1
        out["deploys"] = d.get("deploys", [])
        dl = out["deploys"]
        reg.add("deploy", "Deploys", (f"Deploys in {win.label} ({clock.iso(win.start)} to {clock.iso(win.end)}): " + "; ".join(
            f"{x['service']} {x['version']} (PR #{x['pr']}, {sha7(x['sha'])}) at {x['ts']}" for x in dl) + f". {len(dl)} deploys in total.") if dl else
            f"No deploys in {win.label} ({clock.iso(win.start)} to {clock.iso(win.end)}).", "recent_deploys", key="live:deploys")
        out["found"] = True
    if want_inc:
        d = res[i].data
        i += 1
        out["incidents"] = d.get("incidents", [])
        inc = out["incidents"]
        reg.add("incident", "Incidents", ("Incidents: " + "; ".join(
            f"{x['id']} ({x['severity']}, {x['status']}) opened {x['opened_at']}: {x['title']}, commander {x['commander']}, service {x['service']}" for x in inc) + f". {len(inc)} incidents in total.")
            if inc else "No matching incidents.", "list_incidents", key="live:incidents")
        out["found"] = True
    if want_metric:
        for s in svcs:
            d = res[i].data
            i += 1
            if d.get("withheld"):
                withheld += 1
                continue
            pts = d.get("points", [])
            vals = [p[1] for p in pts if p[1] is not None]
            if not vals:
                continue
            cpo = detect_change_point(pts)
            cp = cpo.as_dict() if cpo else None
            mx = max(pts, key=lambda p: p[1])
            u = metric_unit(metric)
            fmt = (lambda v: f"{v:.2f}") if metric in ("rps",) else (lambda v: f"{v * 100:.2f}%") if metric == "error_rate" else f0
            txt = (f"{s} {metric} over {win.label} ({len(vals)} hourly buckets): average {fmt(sum(vals) / len(vals))} {u}, minimum {fmt(min(vals))} {u}, "
                   f"maximum {fmt(mx[1])} {u} at {mx[0]}.")
            if cp:
                txt += " " + _series_text(s, metric, cp)
            out["series"][s] = {"avg": sum(vals) / len(vals), "min": min(vals), "max": mx[1], "max_ts": mx[0], "n": len(vals),
                                "change_point": cp}
            reg.add("series", f"{s} {metric} summary", txt, f"latency_series({s})", key=f"live:{s}")
            out["found"] = True
    out["withheld"] = withheld > 0
    out["withheld_count"] = withheld
    if withheld and not out["found"]:
        out["no_access"] = True  # everything asked for was outside the requester's permissions
    if withheld:
        reg.add("access", "Withheld results", "Some services were withheld because they are outside the requester's permissions.", "access", key="access")
    return out
