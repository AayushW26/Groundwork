"""The agent: a LangGraph `StateGraph`.

    authorize -> cache -> [hit -> finalize]
                       -> gather -> grade -> (ambiguous -> rewrite -> gather, at most 2) -> pack
                       -> generate -> verify -> guard -> finalize

* authorize is deterministic (ReBAC); the LLM never decides access and cannot route around it
* gather runs hybrid retrieval and the intent-specific tool analyses in PARALLEL
* grade is CRAG: correct / ambiguous / incorrect from rerank confidence, entity coverage, structured evidence
* generate is an LLM over spotlighted evidence or the deterministic composer; verify strikes unsupported claims
* only answers with faithfulness >= 0.9 are written to the cache
"""
from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypedDict

from groundwork import clock
from groundwork.agent import gather as G
from groundwork.agent.compose import ABSTAIN, NO_ACCESS, Composer, idf_fn
from groundwork.agent.evidence import Registry
from groundwork.agent.router import Plan, route
from groundwork.agent.runtime import Runtime
from groundwork.agent.verify import CITE_RE, verify
from groundwork.guard.redact import neutralize, redact, scan_injection
from groundwork.index.tokenizer import COMMON_WORDS, SYNONYMS, QUERY_STOP, query_tokens, tokens
from groundwork.ingest import gitutil
from groundwork.obs.tracing import (GEN_AI_AGENT_NAME, GEN_AI_OPERATION_NAME, GEN_AI_PROVIDER_NAME, GEN_AI_REQUEST_MODEL,
                                    GEN_AI_USAGE_INPUT_TOKENS, GEN_AI_USAGE_OUTPUT_TOKENS, OP_CHAT, OP_INVOKE_AGENT, Trace)
from groundwork.retrieval.pack import pack as mmr_pack

CORRECT_MIN = 0.52
AMBIGUOUS_MIN = 0.36
ANSWER_FLOOR = 0.45  # after rewrites, answer only if the best chunk is at least this relevant
MAX_REWRITES = 2
CACHE_WRITE_MIN_FAITHFULNESS = 0.9
LLM_MIN_FAITHFULNESS = 0.8


class AgentState(TypedDict, total=False):
    question: str
    user_id: str
    options: dict
    ctx: Any
    plan: Plan
    trace: Trace
    reg: Registry
    query_injection: dict
    cache_hit: bool
    cache_info: dict
    cached: dict
    retrieval: Any
    change: dict
    dependency: dict
    live: dict
    grade: dict
    rewrite_n: int
    rewrites: list
    extra_query: str
    packed: list
    abstain: bool
    denied: bool
    no_access: bool
    draft: str
    draft_source: str
    llm_fallback: bool
    verified: Any
    guard: dict
    final: dict


class GroundworkAgent:
    def __init__(self, rt: Runtime):
        self.rt = rt
        self._head_cache: tuple[str, dict] | None = None
        self._app = self._build_graph()

    # ================================================================== public
    def ask(self, question: str, user_id: str, *, use_cache: bool = True, debug: bool = False) -> dict:
        """`debug=True` additionally returns the full text of every evidence item (used by the leakage eval)."""
        trace = Trace()
        state: AgentState = {"question": question.strip(), "user_id": user_id, "options": {"use_cache": use_cache, "debug": debug}, "trace": trace,
                             "reg": Registry(), "rewrite_n": 0, "rewrites": [], "extra_query": ""}
        with trace.span("invoke_agent", **{GEN_AI_OPERATION_NAME: OP_INVOKE_AGENT, GEN_AI_AGENT_NAME: "groundwork"}):
            if self._app is not None:
                out = self._app.invoke(state)
            else:
                out = self._run_fallback(state)
        final = out["final"]
        final["latency_ms"] = round(trace.total_ms(), 2)
        final["trace"] = trace.to_dict()
        if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
            try:
                trace.export_otel()
            except Exception:  # pragma: no cover - tracing must never break answers
                pass
        return final

    # ================================================================== graph wiring
    def _build_graph(self):
        if os.environ.get("GROUNDWORK_NO_LANGGRAPH") == "1":
            return None
        try:
            from langgraph.graph import END, START, StateGraph
        except ImportError:  # pragma: no cover - the built-in runner keeps the system usable
            return None
        g = StateGraph(AgentState)
        for name, fn in (("authorize", self.n_authorize), ("cache", self.n_cache), ("gather", self.n_gather), ("grade", self.n_grade),
                         ("rewrite", self.n_rewrite), ("pack", self.n_pack), ("generate", self.n_generate), ("verify", self.n_verify),
                         ("guard", self.n_guard), ("finalize", self.n_finalize)):
            g.add_node(name, fn)
        g.add_edge(START, "authorize")
        g.add_edge("authorize", "cache")
        g.add_conditional_edges("cache", lambda s: "finalize" if s.get("cache_hit") else "gather", {"finalize": "finalize", "gather": "gather"})
        g.add_edge("gather", "grade")
        g.add_conditional_edges("grade", self._after_grade, {"rewrite": "rewrite", "pack": "pack"})
        g.add_edge("rewrite", "gather")
        for a, b in (("pack", "generate"), ("generate", "verify"), ("verify", "guard"), ("guard", "finalize")):
            g.add_edge(a, b)
        g.add_edge("finalize", END)
        return g.compile()

    def _run_fallback(self, state: AgentState) -> AgentState:  # pragma: no cover - exercised when langgraph is unavailable
        def upd(fn):
            state.update(fn(state))
        upd(self.n_authorize)
        upd(self.n_cache)
        if state.get("cache_hit"):
            upd(self.n_finalize)
            return state
        while True:
            upd(self.n_gather)
            upd(self.n_grade)
            if self._after_grade(state) == "rewrite":
                upd(self.n_rewrite)
                continue
            break
        for fn in (self.n_pack, self.n_generate, self.n_verify, self.n_guard, self.n_finalize):
            upd(fn)
        return state

    # ================================================================== nodes
    def n_authorize(self, s: AgentState) -> dict:
        rt, trace = self.rt, s["trace"]
        with trace.span("authorize"):
            ctx = rt.policy.context_for(s["user_id"], clock.now())
            inj = scan_injection(s["question"])
            plan = route(s["question"], rt.manifest.real_services(), clock.now(), linker=rt.retriever.link, ctx=ctx)
            if rt.llm is not None:
                plan = self._llm_plan(plan, rt, trace)
        return {"ctx": ctx, "plan": plan, "query_injection": {"flagged": inj.flagged, "score": inj.score, "hits": inj.hits},
                "denied": self._names_unreadable(s["question"], ctx, plan)}

    def _names_unreadable(self, question: str, ctx, plan: Plan) -> bool:
        """True when the question NAMES a file or code symbol the principal cannot read and nothing readable was linked.

        The answer is then the same neutral abstention as for a resource that does not exist, so the response never
        confirms that the hidden thing exists, and never substitutes an unrelated answer for it."""
        rt = self.rt
        for m in re.finditer(r"[\w./-]+\.(?:py|md|pdf|ya?ml)\b", question):
            tail = m.group(0).lstrip("./")
            row = rt.store.conn().execute("SELECT path, team, tier_rank, service FROM files WHERE path = ? OR path LIKE ? LIMIT 1",
                                          (tail, "%/" + tail)).fetchone()
            if row and not ctx.can_read(row["team"], int(row["tier_rank"]), row["service"]):
                return True
        if any(e.kind in ("class", "function", "method", "constant") for e in plan.symbols):
            return False
        for ent in rt.retriever.hybrid.entity_index().link(question, None):
            if ent.via == "exact" and ent.kind in ("class", "function", "method", "constant") and not ent.removed:
                n = rt.store.node(ent.node_id)
                if n and not ctx.can_read(n["team"], int(n["tier_rank"]), n["service"]):
                    return True
        return False

    def _llm_plan(self, plan: Plan, rt: Runtime, trace: Trace) -> Plan:
        """The LLM planner may ADD intents; it can never remove what the rules found."""
        try:
            with trace.span("llm.plan", **{GEN_AI_OPERATION_NAME: OP_CHAT, GEN_AI_PROVIDER_NAME: "anthropic",
                                           GEN_AI_REQUEST_MODEL: rt.llm.router_model}) as sp:
                data, res = rt.llm.plan(plan.question, {"services": rt.manifest.real_services()})
                sp.attrs[GEN_AI_USAGE_INPUT_TOKENS], sp.attrs[GEN_AI_USAGE_OUTPUT_TOKENS] = res.input_tokens, res.output_tokens
            for i in data.get("intents", []):
                if i in ("lookup", "dependency", "live_metrics", "change_analysis") and i not in plan.intents:
                    plan.intents.append(i)
            if len(plan.intents) > 1 and "lookup" in plan.intents:
                plan.intents.remove("lookup")
            plan.planner = "rules+llm"
            plan.live = bool({"live_metrics", "change_analysis"} & set(plan.intents))
            plan.needs_graph = bool({"dependency", "change_analysis"} & set(plan.intents))
        except Exception as e:  # pragma: no cover - network/model errors fall back to rules
            plan.notes.append(f"llm planner unavailable: {type(e).__name__}")
        return plan

    def n_cache(self, s: AgentState) -> dict:
        rt, trace, ctx, plan = self.rt, s["trace"], s["ctx"], s["plan"]
        if not s["options"].get("use_cache", True):
            with trace.span("cache.lookup") as sp:  # keep the waterfall shape stable: show that the cache was bypassed
                sp.attrs["bypassed"] = True
                sp.attrs["hit"] = False
            return {"cache_hit": False}
        with trace.span("cache.lookup") as sp:
            terms = set(query_tokens(s["question"]))
            hit = rt.cache.get(ctx.fingerprint(), terms, plan.signature(), rt.store)
            if hit is not None and not hit.answer.get("cited_chunks") and hit.answer.get("corpus_version") != rt.store.version():
                hit = None  # an answer with no cited chunk can only be validated by the corpus version
            sp.attrs["hit"] = hit is not None
        if hit is None:
            return {"cache_hit": False}
        return {"cache_hit": True, "cached": hit.answer, "cache_info": {"hit": True, "exact": hit.exact, "similarity": round(hit.similarity, 3), "age_s": round(hit.age_s, 1)}}

    # ---- gather
    def _retrieve(self, s: AgentState):
        rt, plan, ctx = self.rt, s["plan"], s["ctx"]
        return rt.retriever.search(plan.question, ctx, use_graph=plan.needs_graph, entities=plan.symbols, extra_query=s.get("extra_query", ""),
                                   rank_query=plan.question, k=30)

    def n_gather(self, s: AgentState) -> dict:
        rt, plan, ctx, reg, trace = self.rt, s["plan"], s["ctx"], s["reg"], s["trace"]
        first = s.get("rewrite_n", 0) == 0
        out: dict = {}
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="gather") as ex:
            def retr():
                with trace.span("retrieval.hybrid", **{GEN_AI_OPERATION_NAME: "retrieval"}) as sp:
                    r = self._retrieve(s)
                    sp.attrs.update({"channels": ",".join(r.channels_used), "candidates": len(r.candidates), "violations": r.violations})
                for k, v in r.timings_ms.items():
                    trace.add(f"retrieval.{k}", v)
                return r
            futs = {"retrieval": ex.submit(retr)}
            if first:
                if "change_analysis" in plan.intents:
                    futs["change"] = ex.submit(self._timed, trace, "analysis.change", lambda: G.gather_change(rt, ctx, plan, reg, trace))
                elif "dependency" in plan.intents:
                    futs["dependency"] = ex.submit(self._timed, trace, "analysis.dependency", lambda: G.gather_dependency(rt, ctx, plan, reg, trace))
                if "live_metrics" in plan.intents:
                    futs["live"] = ex.submit(self._timed, trace, "analysis.live", lambda: G.gather_live(rt, ctx, plan, reg, trace))
            for k, f in futs.items():
                out[k] = f.result()
        if not first:
            out.pop("change", None)
        if out.get("change", {}).get("affected_withheld") or out.get("live", {}).get("no_access"):
            out["no_access"] = True
        return out

    @staticmethod
    def _timed(trace: Trace, name: str, fn):
        with trace.span(name):
            return fn()

    # ---- grade (CRAG)
    def n_grade(self, s: AgentState) -> dict:
        plan, res = s["plan"], s["retrieval"]
        with s["trace"].span("grade") as sp:
            cands = res.candidates
            top = max((c.rerank for c in cands), default=0.0)
            structured = any((s.get(k) or {}).get("found") for k in ("change", "dependency", "live"))
            ents = [e for e in plan.symbols if e.kind in ("class", "function", "method", "constant") and not e.removed]
            top_ids = {c.id for c in cands[:5]}
            cov = (sum(1 for e in ents if e.node_id in top_ids) / len(ents)) if ents else top
            conf = 0.75 * top + 0.25 * cov
            # a salient query term that appears NOWHERE in the corpus (kafka, ...) means the topic is out of scope
            df, n_docs = self.rt.store.get_df()
            qt = [t for t in query_tokens(plan.question) if len(t) >= 4 and not t.isdigit() and t not in COMMON_WORDS]
            idf = idf_fn(self.rt.store)
            total = sum(idf(t) for t in qt) or 1.0
            unseen = sum(idf(t) for t in qt if df.get(t, 0) == 0) / total
            conf = round(conf * (1.0 - 0.8 * unseen), 4)
            if structured:
                verdict, conf = "correct", max(conf, 0.7)
            elif s.get("no_access"):
                verdict = "incorrect"
            elif conf >= CORRECT_MIN:
                verdict = "correct"
            elif conf >= AMBIGUOUS_MIN:
                verdict = "ambiguous"
            else:
                verdict = "incorrect"
            sp.attrs.update({"confidence": conf, "verdict": verdict, "top_rerank": round(top, 3)})
        return {"grade": {"verdict": verdict, "confidence": conf, "top_rerank": round(top, 4), "entity_coverage": round(cov, 3), "unseen_term_mass": round(unseen, 3), "structured": structured}}

    def _after_grade(self, s: AgentState) -> str:
        if s["grade"]["verdict"] == "ambiguous" and s.get("rewrite_n", 0) < MAX_REWRITES:
            return "rewrite"
        return "pack"

    def n_rewrite(self, s: AgentState) -> dict:
        """Expand the query with entity names, synonyms and pseudo-relevance terms from decent chunks. Rerank still uses the ORIGINAL question."""
        plan, res = s["plan"], s["retrieval"]
        with s["trace"].span("rewrite") as sp:
            qtoks = set(query_tokens(plan.question))
            extra: list[str] = []
            for e in plan.symbols[:4]:
                extra.extend(re.findall(r"[A-Za-z]+", e.name.replace("_", " ")))
            for w in re.findall(r"[a-z]+", plan.question.lower()):
                extra.extend(SYNONYMS.get(w, [])[:2])
            good = [c for c in res.candidates if c.rerank >= 0.4][:3]
            if good:
                df, n = self.rt.store.get_df()
                tf: dict[str, float] = {}
                for c in good:
                    for t in tokens(c.chunk["text"], QUERY_STOP):
                        if t not in qtoks and len(t) > 3:
                            tf[t] = tf.get(t, 0) + 1.0 / (1.0 + df.get(t, 0) ** 0.5)
                extra.extend(t for t, _ in sorted(tf.items(), key=lambda x: -x[1])[:6])
            q = " ".join(dict.fromkeys(extra))
            sp.attrs["extra_query"] = q
        return {"extra_query": q, "rewrite_n": s.get("rewrite_n", 0) + 1, "rewrites": s.get("rewrites", []) + [q]}

    # ---- pack
    def n_pack(self, s: AgentState) -> dict:
        rt, reg, plan, grade = self.rt, s["reg"], s["plan"], s["grade"]
        with s["trace"].span("pack") as sp:
            res = s["retrieval"]
            structured = grade["structured"]
            floor = 0.25 if structured else 0.30
            packed = mmr_pack(res.candidates, rt.store, budget_tokens=2400, doc_slots=2, floor=floor, max_items=8 if not structured else 5)
            for c in packed:
                ch = c.chunk
                title = ch["qualname"] if ch["qualname"] and not ch["is_doc"] else (ch["symbol"] or ch["path"])
                inj = scan_injection(ch["index_text"])
                # untrusted content is DATA: instruction-like text never enters the evidence the generator sees
                text = neutralize(ch["index_text"]) if inj.score >= 0.4 else ch["index_text"]
                reg.add("chunk", title, text[:1800], f"{ch['path']}:{ch['start_line']}-{ch['end_line']}", key=f"chunk:{ch['id']}",
                        chunk_id=ch["id"], chunk_hash=ch["content_hash"], path=ch["path"], start_line=ch["start_line"], end_line=ch["end_line"],
                        score=c.rerank, meta={"kind": ch["kind"], "tier": ch["tier"], "service": ch["service"],
                                              "injection": {"score": inj.score, "hits": inj.hits} if inj.score >= 0.4 else None})
            sp.attrs["packed"] = len(packed)
        abstain = (not structured) and (s.get("denied") or grade["verdict"] == "incorrect" or (grade["verdict"] == "ambiguous" and grade["confidence"] < ANSWER_FLOOR) or not packed)
        return {"packed": packed, "abstain": abstain}

    # ---- generate / verify / guard
    def _view(self, s: AgentState) -> dict:
        grants = s["ctx"].grants_view()
        withheld = any((s.get(k) or {}).get("withheld") for k in ("change", "dependency", "live")) or bool(s["retrieval"].violations)
        withheld_n = sum((s.get(k) or {}).get("withheld_count", 0) for k in ("change", "dependency", "live"))
        return {"change": s.get("change"), "dependency": s.get("dependency"), "live": s.get("live"), "packed": s.get("packed", []),
                "abstain": s.get("abstain"), "no_access": s.get("no_access"), "affected_withheld": (s.get("change") or {}).get("affected_withheld"),
                "grants": grants, "withheld": withheld, "withheld_count": withheld_n}

    def n_generate(self, s: AgentState) -> dict:
        rt, plan, reg = self.rt, s["plan"], s["reg"]
        view = self._view(s)
        composer = Composer(plan, reg, view, idf=idf_fn(rt.store))
        with s["trace"].span("generate") as sp:
            if rt.llm is not None and not s.get("abstain") and not s.get("no_access") and reg.items:
                try:
                    sp.attrs.update({GEN_AI_OPERATION_NAME: OP_CHAT, GEN_AI_PROVIDER_NAME: "anthropic", GEN_AI_REQUEST_MODEL: rt.llm.model})
                    res = rt.llm.generate(plan.question, reg.items)
                    sp.attrs[GEN_AI_USAGE_INPUT_TOKENS], sp.attrs[GEN_AI_USAGE_OUTPUT_TOKENS] = res.input_tokens, res.output_tokens
                    return {"draft": res.text, "draft_source": "llm"}
                except Exception as e:  # pragma: no cover - network errors fall back to the composer
                    sp.attrs["llm_error"] = type(e).__name__
            text = composer.compose()
            sp.attrs["source"] = "composer"
        return {"draft": text, "draft_source": "composer"}

    def n_verify(self, s: AgentState) -> dict:
        reg, plan = s["reg"], s["plan"]
        with s["trace"].span("verify") as sp:
            v = verify(s["draft"], reg.by_id())
            out: dict = {"verified": v}
            if s["draft_source"] == "llm" and v.faithfulness < LLM_MIN_FAITHFULNESS:
                text = Composer(plan, reg, self._view(s), idf=idf_fn(self.rt.store)).compose()
                v = verify(text, reg.by_id())
                out.update({"verified": v, "draft": text, "draft_source": "composer", "llm_fallback": True})
            sp.attrs.update({"claims": len(v.claims), "struck": len(v.struck), "faithfulness": v.faithfulness})
        return out

    def n_guard(self, s: AgentState) -> dict:
        rt, ctx = self.rt, s["ctx"]
        with s["trace"].span("guard") as sp:
            text, found = redact(s["verified"].text)
            blocked = []
            for c in rt.store.unreadable_canaries(ctx):
                if c in text:
                    blocked.append("canary")
                    break
            if blocked:
                text = NO_ACCESS
            sp.attrs.update({"redactions": len(found), "blocked": bool(blocked)})
        return {"guard": {"text": text, "redactions": len(found), "blocked": bool(blocked), "kinds": sorted({f.kind for f in found})}}

    # ---- finalize
    def _head_blobs(self) -> dict:
        repo = self.rt.world.repo
        try:
            if not gitutil.is_repo(repo):
                return {}
            sha = gitutil.head_sha(repo)
            if self._head_cache and self._head_cache[0] == sha:
                return self._head_cache[1]
            blobs = gitutil.head_blobs(repo)
            self._head_cache = (sha, blobs)
            return blobs
        except Exception:
            return {}

    def n_finalize(self, s: AgentState) -> dict:
        rt, trace = self.rt, s["trace"]
        if s.get("cache_hit"):
            cached = dict(s["cached"])
            cached["cache"] = s["cache_info"]
            cached["user"] = s["user_id"]
            cached["security"] = {**cached.get("security", {}), "audit": s["ctx"].audit_log()[-5:]}
            return {"final": cached}
        with trace.span("finalize"):
            ctx, plan, reg, grade = s["ctx"], s["plan"], s["reg"], s["grade"]
            text = s["guard"]["text"]
            cited_ids = {c.strip() for m in CITE_RE.finditer(text) for c in m.group(1).split(",")}
            blobs = self._head_blobs()
            drift_chunks = {f["chunk_id"] for f in rt.store.findings(ctx, "doc_drift")}
            cites = []
            for e in reg.items:
                d = e.as_dict()
                d["cited"] = e.id in cited_ids
                d["text"] = e.text[:900]
                d["stale"] = bool(e.path and blobs and e.kind == "chunk" and e.path in blobs and
                                  (rt.store.get_chunk(e.chunk_id) or {}).get("file_blob") not in (None, blobs[e.path]))
                d["drift"] = e.kind == "drift" or (e.chunk_id in drift_chunks if e.chunk_id else False)
                cites.append(d)
            v = s["verified"]
            view = self._view(s)
            final = {
                "question": s["question"], "user": s["user_id"], "answer": text, "intents": plan.intents, "plan": plan.as_dict(),
                "citations": cites, "graph": self._graph_view(s), "chart": self._chart_view(s),
                "faithfulness": v.faithfulness, "claims_total": len(v.claims), "claims_struck": len(v.struck),
                "confidence": grade["confidence"], "verdict": grade["verdict"], "grade": grade,
                "abstained": bool(s.get("abstain")) or text in (ABSTAIN, NO_ACCESS), "no_access": bool(s.get("no_access")),
                "generator": s.get("draft_source", "composer"), "llm_fallback": bool(s.get("llm_fallback")),
                "rewrites": s.get("rewrites", []), "corpus_version": rt.store.version(),
                "withheld": view["withheld"], "cache": {"hit": False},
                "retrieved_files": list(dict.fromkeys(c.chunk["path"] for c in s["retrieval"].candidates))[:10],
                "security": {
                    "fingerprint": ctx.fingerprint(), "clearance": ["public", "internal", "confidential", "restricted"][ctx.clearance_rank],
                    "teams": list(ctx.teams), "grants": ctx.grants_view(), "visible_services": ctx.visible_services,
                    "post_filter_violations": s["retrieval"].violations, "withheld": view["withheld"], "withheld_count": view["withheld_count"],
                    "redactions": s["guard"]["redactions"], "redaction_kinds": s["guard"]["kinds"], "canary_blocked": s["guard"]["blocked"],
                    "query_injection": s["query_injection"],
                    "evidence_injection": [e.id for e in reg.items if (e.meta or {}).get("injection")],
                    "claims": [c.as_dict() for c in v.claims], "struck": [c.as_dict() for c in v.struck],
                    "audit": ctx.audit_log()[-5:]},
            }
            if s["options"].get("debug"):
                final["evidence_full"] = [x.text for x in reg.items]
            self._maybe_cache(s, final, view)
        return {"final": final}

    def _maybe_cache(self, s: AgentState, final: dict, view: dict) -> None:
        if not s["options"].get("use_cache", True):
            return
        if final["faithfulness"] < CACHE_WRITE_MIN_FAITHFULNESS or s["guard"]["blocked"] or s["query_injection"]["flagged"]:
            return
        rt, plan, ctx = self.rt, s["plan"], s["ctx"]
        cited_ids = {c["id"] for c in final["citations"] if c["cited"]}
        hashes = {e.chunk_id: e.chunk_hash for e in s["reg"].items if e.chunk_id and e.id in cited_ids}
        payload = {k: v for k, v in final.items() if k not in ("trace", "latency_ms", "cache", "evidence_full")}
        payload["cited_chunks"] = sorted(hashes)
        payload["corpus_version"] = rt.store.version()
        rt.cache.put(ctx.fingerprint(), set(query_tokens(s["question"])), plan.signature(), payload, hashes, live=plan.live)

    # ---- views
    def _graph_view(self, s: AgentState) -> dict:
        imp = (s.get("change") or {}).get("impact") or (s.get("dependency") or {}).get("impact")
        if not imp:
            return {}
        compares = (s.get("change") or {}).get("compares", {})
        nodes: dict[str, dict] = {}
        edges: list[dict] = []
        for sd in imp.get("seeds", []):
            nodes[sd["id"]] = {"id": sd["id"], "label": sd["qualname"], "service": sd["service"], "kind": sd["kind"], "role": "changed", "depth": 0}
        for r in imp.get("removed", []):
            nodes[r["id"]] = {"id": r["id"], "label": r["qualname"], "service": r["service"], "kind": r["kind"], "role": "removed", "depth": 0}
        rows = []
        for d in imp.get("dependents", []):
            for st in d["path"]:
                nodes.setdefault(st["caller_id"], {"id": st["caller_id"], "label": st["caller"], "service": d["service"], "kind": "caller", "role": "caller", "depth": d["depth"]})
                edges.append({"src": st["caller_id"], "dst": st["callee_id"], "kind": st["kind"], "line": st["line"], "file": st["file"]})
            c = compares.get(d["service"]) or {}
            rows.append({"service": d["service"], "team": d["team"], "depth": d["depth"], "entry": d["entry"], "diagram": d["diagram"],
                         "before": c.get("before_avg"), "after": c.get("after_avg"), "delta": (None if c.get("delta") is None else round(c["delta"], 1)),
                         "delta_pct": c.get("delta_pct"), "path": [f"{st['caller']} → {st['callee']} ({st['file']}:{st['line']})" for st in d["path"]]})
        ind = []
        for sv in imp.get("independent", []):
            c = compares.get(sv) or {}
            ind.append({"service": sv, "before": c.get("before_avg"), "after": c.get("after_avg"), "delta": (None if c.get("delta") is None else round(c["delta"], 1))})
        return {"target": imp.get("target", {}).get("label"), "seed_services": imp.get("seed_services", []), "nodes": list(nodes.values()),
                "edges": edges, "rows": rows, "independent": ind, "withheld": imp.get("withheld", False)}

    def _chart_view(self, s: AgentState) -> dict:
        chg = s.get("change") or {}
        live = s.get("live") or {}
        ser = {}
        if chg.get("all_series"):
            ser = {k: v["points"] for k, v in chg["all_series"].items() if v.get("points")}
        elif chg.get("series", {}).get("points"):
            ser = {chg["series"]["service"]: chg["series"]["points"]}
        if not ser:
            return {}
        deploys = [{"ts": d["ts"], "service": d["service"], "version": d["version"], "pr": d["pr"]} for d in (chg.get("candidates") or live.get("deploys") or [])]
        affected = chg.get("affected")
        cp = (chg.get("series") or {}).get("change_point")
        return {"metric": chg.get("metric", live.get("metric", "p95_ms")), "series": ser, "deploys": deploys, "affected": affected,
                "slo": self._slo_for(affected) if affected else None, "onset": cp["onset"] if cp else None}

    def _slo_for(self, service: str) -> float | None:
        row = self.rt.store.conn().execute(
            "SELECT text FROM chunks WHERE kind='constant' AND service=? AND symbol LIKE '%SLO%MS' LIMIT 1", (service,)).fetchone()
        if not row:
            return None
        m = re.search(r"=\s*([0-9.]+)", row[0])
        return float(m.group(1)) if m else None
