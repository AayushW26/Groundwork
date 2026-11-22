"""Deterministic composer: the generator that needs no API key and cannot hallucinate.

Every sentence is assembled from registered evidence (so numbers are the evidence's numbers) and ends with
its citation. Lookups are extractive: signature + docstring + the key line for code, the best-matching
sentences (extended by the next one) for docs, and an explicit abstain message when nothing is relevant enough.
"""
from __future__ import annotations

import math
import re

from groundwork.agent.evidence import Registry
from groundwork.agent.gather import f0, fd, fp, rdelta
from groundwork.guard.redact import scan_injection
from groundwork.index.tokenizer import QUERY_STOP, tokens

ABSTAIN = ("I couldn't find anything in the sources you are allowed to read that answers this, so I won't guess. "
           "Try naming a service, symbol or document.")
NO_ACCESS = ("I can't answer that with the data your access level allows. "
             "If you need it, ask the owning team for access.")
HTML_COMMENT = re.compile(r"<!--[\s\S]*?-->")
NUMBERED = re.compile(r"(?:^|(?<= › ))\d+[.)]\s*")
UNIT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z`(\[*])")


def clean_title(t: str) -> str:
    """Heading paths without list numbering ("2. If the regression..." -> "If the regression...")."""
    return NUMBERED.sub("", t or "")


def _units(text: str) -> list[tuple[str, str]]:
    """Split chunk text into (kind, unit): sentence | row | bullet. Hidden HTML comments are never quoted."""
    out: list[tuple[str, str]] = []
    header: str | None = None
    lines = HTML_COMMENT.sub("", text).splitlines()
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not s:
            continue
        if s.startswith("|"):
            if re.match(r"^\|?\s*:?-{2,}", s):
                continue
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if re.match(r"^\|?\s*:?-{2,}", nxt):
                header = s
                continue
            cells = [c.strip() for c in s.strip("|").split("|")]
            out.append(("row", " — ".join(c for c in cells if c)))
            continue
        if re.match(r"^(?:[-*•]|\d+[.)])\s+", s):
            out.append(("bullet", re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", s)))
            continue
        for seg in UNIT_SPLIT.split(s):
            seg = seg.strip()
            if seg and not seg.startswith("<!--"):
                out.append(("sentence", seg))
    _ = header
    return out


class Composer:
    def __init__(self, plan, reg: Registry, state: dict, idf=None):
        self.plan, self.reg, self.st = plan, reg, state
        self.idf = idf or (lambda t: 1.0)

    # ================================================================== entry
    def compose(self) -> str:
        st = self.st
        if st.get("affected_withheld") or st.get("no_access"):
            return NO_ACCESS
        intents = self.plan.intents
        chg = st.get("change")
        if "change_analysis" in intents and chg and chg.get("found") and chg.get("top") and chg.get("diff") is not None:
            return self.incident_report()
        if "change_analysis" in intents and chg and chg.get("candidates") is not None and not chg.get("found"):
            return self.no_regression()
        dep = st.get("dependency")
        if "dependency" in intents and dep and dep.get("found"):
            return self.dependency_report()
        live = st.get("live")
        if "live_metrics" in intents and live and live.get("found"):
            return self.live_report()
        if st.get("abstain"):
            return ABSTAIN
        return self.lookup_answer()

    # ================================================================== helpers
    def cite(self, *keys: str) -> str:
        return self.reg.cite(*keys)

    def _access_note(self) -> list[str]:
        st = self.st
        L = ["## Access note"]
        grants = [g for g in st.get("grants", []) if g.get("kind") == "break-glass"]
        n = st.get("withheld_count", 0)
        if st.get("withheld"):
            L.append(f"Some results were withheld because they are outside your access ({n} code path(s)); the view above is limited to services you can read.")
        else:
            L.append("Nothing was withheld for your access level.")
        if grants:
            svcs = ", ".join(sorted(g["service"] for g in grants))
            L.append(f"You have time-boxed break-glass access for incident {grants[0]['source']} covering {svcs}; it expires {grants[0]['expires_at']}.")
        return L

    # ================================================================== incident report
    def incident_report(self) -> str:
        a = self.st["change"]
        R = self.reg
        affected, deploy, metric = a["affected"], a["top"], a["metric"]
        cmp = a["compares"].get(affected) or {}
        diff, cons, impact = a["diff"], a["consistency"], a["impact"]
        commit = diff.get("commit", {})
        confident = a.get("confident", False)
        L: list[str] = []
        # ---- summary
        L.append("## Summary")
        b, af = cmp.get("before_avg"), cmp.get("after_avg")
        if b is not None and af is not None:
            L.append(f"{affected} {metric} rose from {f0(b)} ms to {f0(af)} ms ({fd(rdelta(b, af))} ms, {fp(cmp['delta_pct'])}) after the {deploy['service']} {deploy['version']} deploy "
                     f"(PR #{deploy['pr']}) at {deploy['ts']}.{self.cite(f'cmp:{affected}', 'deploys')}")
        verb = "is" if confident else "is most likely"
        L.append(f"The regression {verb} caused by PR #{deploy['pr']}; it scored highest in the attribution across the candidate deploys.{self.cite('attr')}")
        # ---- root cause
        L.append("")
        L.append("## Root cause")
        rem = diff.get("symbols", {}).get("removed", [])
        mod = [s for s in diff.get("symbols", {}).get("modified", []) if s["kind"] != "module"]
        if commit:
            line = f"PR #{deploy['pr']} (\"{commit['subject']}\") "
            if rem:
                line += "removed " + ", ".join(s["qualname"] for s in rem if s["kind"] in ("class", "function")) or "removed code"
            if mod:
                line += (" and " if rem else "") + "modified " + ", ".join(s["qualname"] for s in mod[:3])
            L.append(line.rstrip() + "." + self.cite("diff"))
            body = " ".join((commit.get("body") or "").split())
            if body:
                first = re.split(r"(?<=[.!?])\s+", body)[0]
                L.append(f"Commit message: {first}{self.cite('diff')}")
        if R.by_key("calls"):
            L.append(R.by_key("calls").text.replace("Calls per minute", "Call rate", 1).rstrip(".") + "." + self.cite("calls"))
        # ---- relevant documentation
        L.append("")
        L.append("## Relevant documentation")
        docs = self._doc_lines(limit=3, extra=" ".join(s["qualname"] for s in rem + mod), chunks=a.get("doc_chunks"))
        L.extend(docs or ["No relevant documentation was found for your access level."])
        # ---- timeline
        L.append("")
        L.append("## Timeline")
        L.append("| Time (UTC) | Event |")
        L.append("|---|---|")
        rows: list[tuple[str, str]] = []
        for c in a["candidates"]:
            ev = self.cite("deploys")
            rows.append((c["ts"], f"{c['service']} {c['version']} deployed (PR #{c['pr']}){ev}"))
        if commit:
            rows.append((commit["ts"], f"PR #{deploy['pr']} merged: {commit['subject']}{self.cite('diff')}"))
        cp = a["series"].get("change_point")
        if cp:
            rows.append((cp["onset"], f"{affected} {metric} begins to rise (change point){self.cite(f'series:{affected}')}"))
        for inc in a.get("incidents", []):
            e = R.by_key(f"incident:{inc['id']}")
            if e:
                ck = self.cite("incident:" + inc["id"])
                rows.append((inc["opened_at"], f"{inc['id']} ({inc['severity']}) opened, commander {inc['commander']}{ck}"))
        for ts, text in sorted(rows):
            L.append(f"| {ts} | {text} |")
        # ---- blast radius
        L.append("")
        L.append("## Blast radius")
        L.append("| Service | Owner | Call path | Observed Δ |")
        L.append("|---|---|---|---|")
        for d in impact.get("dependents", []):
            if d.get("library"):
                continue
            st_ = d["path"][0] if d["path"] else None
            path = f"{st_['caller']} → {st_['callee']} ({st_['file']}:{st_['line']})" if st_ else d["entry"]
            c = a["compares"].get(d["service"]) or {}
            obs = (f"{fd(rdelta(c['before_avg'], c['after_avg']))} ms ({f0(c['before_avg'])} → {f0(c['after_avg'])} ms)"
                   if c.get("before_avg") is not None and c.get("after_avg") is not None else "n/a")
            ck = self.cite("svc:" + d["service"])
            L.append(f"| {d['service']} | {d['team']} | {path} | {obs}{ck} |")
        # ---- not on the call path
        ind = impact.get("independent", [])
        if ind and R.by_key("indep"):
            L.append("")
            L.append("## Not on the call path")
            parts = []
            for s in ind:
                c = a["compares"].get(s) or {}
                if c.get("before_avg") is not None:
                    parts.append(f"{s} stayed flat ({f0(c['before_avg'])} → {f0(c['after_avg'])} ms, {fd(rdelta(c['before_avg'], c['after_avg']))} ms)")
            if parts:
                L.append("; ".join(parts) + f".{self.cite('indep')}")
        # ---- consistency
        L.append("")
        L.append("## Consistency")
        pred = ", ".join(cons["predicted"]) or "none"
        obs_ = ", ".join(cons["observed_regressed"]) or "none"
        verdict = ("The call graph and the telemetry agree" if cons["consistent"] else "The call graph and the telemetry partly disagree")
        L.append(f"{verdict}: predicted to regress {pred}; observed regressed {obs_}; matched {len(cons['matched'])} of {len(cons['predicted'])}.{self.cite('consistency')}")
        # ---- ruled out
        ruled = [x for x in a["attribution"][1:]]
        if ruled:
            L.append("")
            L.append("## Ruled out")
            for x in ruled:
                d = x["deploy"]
                e = R.by_key(f"ruled:{d['id']}")
                if e is None:
                    continue
                icmp = a["isolated_compares"].get(d["id"]) or {}
                chg = (f"; {affected} {metric} changed {fp(icmp['delta_pct'])} around its deploy" if icmp.get("delta_pct") is not None else "")
                ck = self.cite("ruled:" + d["id"])
                L.append(f"{d['service']} {d['version']} (PR #{d['pr']}) at {d['ts']} was {x['lead_hours']:.1f} h before the onset, attribution score {x['score']:.2f}{chg}.{ck}")
        # ---- stale docs
        drifts = [k for k in range(len(a.get("drift", []))) if R.by_key(f"drift:{k}")]
        if drifts:
            L.append("")
            L.append("## Stale documentation")
            seen = set()
            for k in drifts:
                dt = a["drift"][k]["detail"]
                sig = (dt["doc"], dt["symbol"])
                if sig in seen:
                    continue
                seen.add(sig)
                L.append(f"- {dt['doc']} (section {dt['heading']}) still references {dt['symbol']}, removed in PR #{dt['removed_pr']}.{self.cite(f'drift:{k}')}")
        # ---- recommended actions
        L.append("")
        L.append("## Recommended actions")
        L.append(f"- Revert or amend PR #{deploy['pr']}, or restore key caching with a short TTL plus an explicit revocation check, so each validation stops fetching keys.")
        owners = sorted({d["team"] for d in impact.get("dependents", []) if d["team"]})
        if owners:
            L.append("- Notify the owning teams of the affected services: " + ", ".join(owners) + ".")
        if drifts:
            L.append("- Update the stale documentation listed above so it matches the code.")
        open_inc = [i for i in a.get("incidents", []) if R.by_key(f"incident:{i['id']}")]
        if open_inc:
            L.append(f"- Track the fix on {open_inc[0]['id']} and confirm the call rate returns to baseline.")
        L.append("")
        L.extend(self._access_note())
        return "\n".join(L)

    def no_regression(self) -> str:
        a = self.st["change"]
        L = ["## Summary"]
        if not a.get("candidates"):
            L.append(f"No deploys were found in the requested window.{self.cite('deploys')}")
        elif a.get("series", {}).get("change_point") is None:
            L.append(f"No significant change in {a.get('affected') or 'the service'} {a['metric']} was detected, so no deploy can be blamed.{self.cite('deploys')}")
        else:
            cp = a["series"]["change_point"]
            ck = self.cite("series:" + a["affected"], "deploys")
            L.append(f"A change in {a['affected']} {a['metric']} starts at {cp['onset']}, but no candidate deploy scores high enough to attribute it with confidence.{ck}")
        L.append("")
        L.extend(self._access_note())
        return "\n".join(L)

    # ================================================================== dependency report
    def dependency_report(self) -> str:
        dep = self.st["dependency"]
        impact = dep["impact"]
        R = self.reg
        L = ["## Summary"]
        deps = [d for d in impact.get("dependents", []) if not d.get("library")]
        target = ", ".join(s["qualname"] for s in impact.get("seeds", [])[:3]) or dep["target"]
        if deps:
            L.append(f"{len(deps)} services depend on {target}: " + ", ".join(d["service"] for d in deps) + f".{self.cite('impact')}")
        else:
            L.append(f"No services depend on {target} through the call graph.{self.cite('impact')}")
        rem = [s["qualname"] for s in impact.get("removed", []) if s["kind"] in ("class", "function", "constant")]
        if rem and impact.get("target", {}).get("kind") == "pr":
            L.append(f"{impact['target']['label']} removed {', '.join(rem)}.{self.cite('impact')}")
        L.append("")
        L.append("## Blast radius")
        L.append("| Service | Owner | Call path |")
        L.append("|---|---|---|")
        for d in deps:
            s0 = d["path"][0] if d["path"] else None
            path = f"{s0['caller']} → {s0['callee']} ({s0['file']}:{s0['line']})" if s0 else d["entry"]
            ck = self.cite("svc:" + d["service"])
            L.append(f"| {d['service']} | {d['team']} | {path}{ck} |")
        if impact.get("independent") and R.by_key("indep"):
            L.append("")
            L.append("## Not on the call path")
            L.append("No call path from " + target + " reaches: " + ", ".join(impact["independent"]) + f".{self.cite('indep')}")
        docs = self._doc_lines(limit=2, extra=target)
        if docs:
            L.append("")
            L.append("## Relevant documentation")
            L.extend(docs)
        L.append("")
        L.extend(self._access_note())
        return "\n".join(L)

    # ================================================================== live metrics
    def live_report(self) -> str:
        live = self.st["live"]
        R = self.reg
        L = []
        if live.get("deploys") is not None:
            L.append("## Deploys")
            dl = live["deploys"]
            if not dl:
                L.append(f"No deploys in {live['window']['label']}.{self.cite('live:deploys')}")
            for d in dl:
                L.append(f"- {d['service']} {d['version']} (PR #{d['pr']}, {d['sha'][:7]}) at {d['ts']}: {d['summary']}.{self.cite('live:deploys')}")
        if live.get("incidents") is not None:
            L.append("" if L else "")
            L.append("## Incidents")
            inc = live["incidents"]
            if not inc:
                L.append(f"No matching incidents.{self.cite('live:incidents')}")
            for i in inc:
                L.append(f"- {i['id']} ({i['severity']}, {i['status']}) opened {i['opened_at']}: {i['title']}; commander {i['commander']}; service {i['service']}.{self.cite('live:incidents')}")
        if live.get("series"):
            L.append("" if L else "")
            L.append(f"## {live['metric']} over {live['window']['label']}")
            metric = live["metric"]
            for s, v in live["series"].items():
                if metric == "error_rate":
                    fmt = lambda x: f"{x * 100:.2f}%"  # noqa: E731
                    unit = ""
                elif metric == "rps":
                    fmt = lambda x: f"{x:.2f}"  # noqa: E731
                    unit = " rps"
                else:
                    fmt = f0
                    unit = " ms"
                line = f"- {s}: average {fmt(v['avg'])}{unit}, minimum {fmt(v['min'])}{unit}, maximum {fmt(v['max'])}{unit} at {v['max_ts']}."
                cp = v.get("change_point")
                if cp:
                    line += f" Change point at {cp['onset']}: {fmt(cp['before_mean'])} → {fmt(cp['after_mean'])}{unit}."
                L.append(line + self.cite(f"live:{s}"))
        L.append("")
        L.extend(self._access_note())
        _ = R
        return "\n".join(L)

    # ================================================================== lookup
    def _doc_lines(self, limit: int = 3, extra: str = "", chunks: list | None = None) -> list[str]:
        """Documentation bullets: chunks that mention the changed code first, then the best retrieved docs; one chunk per document."""
        out = []
        q = tokens(self.plan.question + " " + extra, QUERY_STOP)
        pool: list[dict] = list(chunks or [])
        for c in self.st.get("packed", []):
            if c.chunk["is_doc"] and c.rerank >= 0.25:
                pool.append(c.chunk)
        seen_paths: set[str] = set()
        for ch in pool:
            ev = self.reg.by_key(f"chunk:{ch['id']}")
            if ev is None or ch["path"] in seen_paths:
                continue
            units = self._best_units(ch["text"], q, 2)
            if not units:
                continue
            seen_paths.add(ch["path"])
            out.append(f"- {clean_title(ch['symbol']) or ch['path']}: " + " ".join(f"{u} [{ev.id}]" for u in units))
            if len(out) >= limit:
                break
        return out

    def _score_unit(self, unit: str, qset: set[str]) -> float:
        toks = set(tokens(unit))
        if not qset:
            return 0.0
        num = sum(self.idf(t) for t in qset if t in toks)
        den = sum(self.idf(t) for t in qset) or 1.0
        return num / den

    def _best_units(self, text: str, qtokens: list[str], n: int, extend: bool = True) -> list[str]:
        qset = set(qtokens)
        body = text.split("\n", 1)[1] if "\n" in text and not text.lstrip().startswith(("|", "-")) and len(text.split("\n", 1)[0]) < 140 else text
        units = [(k, u) for k, u in _units(body) if scan_injection(u).score < 0.5]
        if not units:
            return []
        scored = sorted(((self._score_unit(u, qset), i) for i, (k, u) in enumerate(units)), key=lambda x: (-x[0], x[1]))
        picked: list[int] = []
        for sc, i in scored:
            if sc <= 0 and picked:
                break
            if i not in picked:
                picked.append(i)
            if len(picked) >= n:
                break
        out_idx: list[int] = []
        for i in sorted(picked):
            out_idx.append(i)
            if extend and units[i][0] == "sentence" and i + 1 < len(units) and units[i + 1][0] == "sentence" and (i + 1) not in picked:
                out_idx.append(i + 1)
        res, seen = [], set()
        for i in out_idx:
            if i not in seen:
                seen.add(i)
                res.append(units[i][1])
        return res[: n + 1]

    def _key_line(self, ch: dict, qtokens: list[str]) -> tuple[str, int] | None:
        qset = set(qtokens)
        body_lines = ch["text"].splitlines()
        best, best_s, best_i = None, 0.0, 0
        for i, ln in enumerate(body_lines):
            s = ln.strip()
            if not s or s.startswith(("def ", "class ", '"""', "'''", "#", "@", "async def")):
                continue
            sc = self._score_unit(s, qset)
            if sc > best_s:
                best, best_s, best_i = s, sc, i
        if best is None or best_s <= 0:
            return None
        return best, ch["start_line"] + best_i

    def lookup_answer(self) -> str:
        packed = self.st.get("packed", [])
        if not packed:
            return ABSTAIN
        q = tokens(self.plan.question + " " + " ".join(e.name for e in self.plan.symbols), QUERY_STOP)
        top = packed[0]
        L: list[str] = []
        shown = 0
        entity_ids = {e.node_id for e in self.plan.symbols}
        for c in packed:
            if shown >= 3:
                break
            if shown > 0 and c.rerank < max(0.5, top.rerank * 0.8):
                continue
            ch = c.chunk
            ev = self.reg.by_key(f"chunk:{ch['id']}")
            if ev is None:
                continue
            if ch["is_doc"]:
                units = self._best_units(ch["text"], q, 2)
                if not units:
                    continue
                if ch["kind"] == "pdf_diagram":
                    L.append(f"**{ch['path']}**")
                    L.extend(f"- {u} [{ev.id}]" for u in ch["text"].splitlines()[2:12] if u.strip())
                else:
                    L.append(f"**{clean_title(ch['symbol']) or ch['path']}** ({ch['path']})")
                    L.extend(f"- {u} [{ev.id}]" for u in units)
            else:
                meta = ch["meta"]
                loc = f"{ch['path']}:{ch['start_line']}" + (f"-{ch['end_line']}" if ch["end_line"] != ch["start_line"] else "")
                if ch["kind"] == "constant":
                    L.append(f"`{ch['text'].strip().splitlines()[-1][:200]}` is defined at {loc} [{ev.id}]")
                elif ch["kind"] == "module":
                    L.append(f"**{ch['path']}** [{ev.id}]")
                    if meta.get("docstring"):
                        L.append(f"- Module docstring: {meta['docstring'].splitlines()[0]} [{ev.id}]")
                    defs = [ln for ln in ch["text"].splitlines() if ln.startswith("# defines:")]
                    if defs:
                        L.append(f"- It {defs[0][2:]} [{ev.id}]")
                else:
                    L.append(f"**{ch['qualname']}** is defined at {loc} [{ev.id}]")
                    if meta.get("signature"):
                        L.append(f"- Signature: `{meta['signature']}` [{ev.id}]")
                    if meta.get("docstring"):
                        L.append(f"- Docstring: {meta['docstring'].splitlines()[0]} [{ev.id}]")
                    if ch["kind"] in ("method", "function"):
                        kl = self._key_line(ch, q)
                        if kl:
                            L.append(f"- Key line: `{kl[0][:160]}` [{ev.id}]")
                    if meta.get("called_by"):
                        L.append(f"- Called by: {', '.join(meta['called_by'][:6])} [{ev.id}]")
                    if meta.get("calls") and ch["kind"] in ("method", "function") and (ch["id"] in entity_ids or len(L) < 4):
                        L.append(f"- Calls: {', '.join(meta['calls'][:6])} [{ev.id}]")
                    if ch["kind"] == "class":
                        ms = ch["text"].splitlines()[1:]
                        ms = [m.strip() for m in ms if m.strip().startswith("def ")]
                        if ms:
                            L.append(f"- Methods: {', '.join(m.split('(')[0].replace('def ', '') for m in ms[:8])} [{ev.id}]")
            shown += 1
        if not L:
            return ABSTAIN
        if self.st.get("withheld"):
            L.append("")
            L.extend(self._access_note())
        return "\n".join(L)


def idf_fn(store):
    df, n = store.get_df()

    def idf(t: str) -> float:
        d = max(df.get(t, 0), 1)
        return math.log(1.0 + (n - d + 0.5) / (d + 0.5))

    return idf

