"""Intent router: pick the cheapest sufficient path.

    lookup           hybrid retrieval only (BM25 + dense, rerank). Procedural "how do I / should we" lives here.
    dependency       + reverse call-graph impact (multi-hop)
    live_metrics     + telemetry tools. "Live" needs a time phrase or a listing of deploys/incidents.
    change_analysis  + deploys, change-point onset, attribution, impact, consistency (the full report)

Plain GraphRAG-Bench-style evidence: graphs help multi-hop and change questions and HURT simple lookups,
so graph work is gated on the intent instead of always-on. An optional LLM planner may ADD steps, never remove them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from groundwork import clock

PERF = re.compile(r"\b(latenc\w*|slow\w*|p9[059]|p50|response time|timeouts?|error rates?|errors?|degrad\w*|regress\w*|spik\w*|outage|incident|broke\w*|fail\w*|jump\w*|increas\w*)\b", re.I)
CAUSAL = re.compile(r"\b(why|cause[ds]?|root cause|after|since|following|what changed|which (?:deploy|release|pr|change)|because|due to|responsible|blame)\b", re.I)
DEPLOY_WORDS = re.compile(r"\b(deploy\w*|releas\w*|rollout|rolled out|shipped|merge[d]?|PR\s*#?\d+|pull request)\b", re.I)
DEPENDENCY = re.compile(r"\b(depend\w*|downstream|upstream|callers?|who calls|who uses|what uses|blast radius|impacted?|affected by|call path|call graph|which services (?:call|use)|what breaks|used by|affect(?:s|ed)?|impact(?:s|ed)?|break(?:s)?)\b", re.I)
PROCEDURAL = re.compile(r"^\s*(?:how (?:do|can|should|would) (?:i|we|you)\b|how to\b|should (?:we|i)\b|what should (?:we|i)\b|can (?:we|i)\b|steps to\b)", re.I)
METRIC = re.compile(r"\b(latenc\w*|p9[059]|p50|rps|requests? per|error rates?|call rates?|calls? per min\w*|throughput|traffic)\b", re.I)
LISTING = re.compile(r"\b(deploy\w*|incidents?|outages?|commander|on-?call)\b", re.I)
LIST_VERB = re.compile(r"\b(list|show|which|what|any|how many|who|are there|recent|latest|current)\b", re.I)
TIME_PHRASE = re.compile(
    r"\b(yesterday|today|tonight|this (?:morning|afternoon|week)|last night|right now|currently|at the moment|"
    r"(?:in |over |during )?the (?:last|past) (?:\d+ )?(?:hour|day|week|minute)s?|last \d+ (?:hours?|days?|weeks?|minutes?)|"
    r"past \d+ (?:hours?|days?|weeks?)|last (?:hour|day|week)|past (?:hour|day|week)|since \d{4}-\d{2}-\d{2})\b", re.I)
PR_RE = re.compile(r"(?:\bPR\s*#?\s*|\bpull request\s*#?\s*|(?<![\w&])#)(\d{2,6})\b", re.I)
DEPLOY_OF = [
    re.compile(r"\b([a-z][a-z0-9_-]+)['’]s (?:latest |recent |last |yesterday['’]s )?(?:deploy\w*|release|rollout)", re.I),
    re.compile(r"\b(?:the |a |that )?([a-z][a-z0-9_-]+) (?:service )?(?:deploy\w*|release|rollout)\b", re.I),
    re.compile(r"\bdeploy\w* (?:of|to|for) (?:the )?([a-z][a-z0-9_-]+)\b", re.I),
]
HINT_STOP = {"the", "a", "an", "this", "that", "last", "latest", "recent", "yesterday", "yesterday's", "which", "what", "any", "new", "every",
             "each", "recently", "today", "our", "their", "its", "after", "since", "before", "that's"}
METRIC_NAMES = [(re.compile(r"\bp99\b", re.I), "p99_ms"), (re.compile(r"\bp50\b|\bmedian\b", re.I), "p50_ms"),
                (re.compile(r"\berror rates?\b|\berrors?\b", re.I), "error_rate"), (re.compile(r"\brps\b|requests? per second|throughput", re.I), "rps")]


@dataclass
class Window:
    start: datetime
    end: datetime
    label: str

    def as_dict(self) -> dict:
        return {"start": clock.iso(self.start), "end": clock.iso(self.end), "label": self.label}


@dataclass
class Plan:
    question: str
    intents: list[str] = field(default_factory=lambda: ["lookup"])
    window: Window | None = None
    services: list[str] = field(default_factory=list)
    affected: str | None = None
    deploy_hint: str | None = None
    symbols: list = field(default_factory=list)  # Entity objects
    pr_refs: list[int] = field(default_factory=list)
    metric: str = "p95_ms"
    live: bool = False
    needs_graph: bool = False
    planner: str = "rules"
    notes: list[str] = field(default_factory=list)

    @property
    def primary(self) -> str:
        return self.intents[0]

    def signature(self) -> str:
        w = ""
        if self.window:
            w = f"{clock.iso(self.window.start)[:13]}/{clock.iso(self.window.end)[:13]}"
        ents = ",".join(sorted(e.node_id for e in self.symbols))
        return "|".join(["+".join(sorted(self.intents)), ents, w, ",".join(map(str, sorted(self.pr_refs))), ",".join(sorted(self.services))])

    def as_dict(self) -> dict:
        return {"intents": self.intents, "window": self.window.as_dict() if self.window else None, "services": self.services,
                "affected_service": self.affected, "deploy_hint": self.deploy_hint, "pr_refs": self.pr_refs, "metric": self.metric,
                "live": self.live, "needs_graph": self.needs_graph, "planner": self.planner,
                "entities": [e.as_dict() for e in self.symbols], "notes": self.notes}


def resolve_window(q: str, now: datetime) -> Window | None:
    low = q.lower()
    today = clock.day_start(now)
    if re.search(r"\byesterday\b", low):
        return Window(today - timedelta(days=1), today, "yesterday")
    m = re.search(r"\b(?:last|past) (\d+) (minute|hour|day|week)s?\b", low) or re.search(r"\bin the (?:last|past) (\d+) (minute|hour|day|week)s?\b", low)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        delta = {"minute": timedelta(minutes=n), "hour": timedelta(hours=n), "day": timedelta(days=n), "week": timedelta(weeks=n)}[unit]
        return Window(now - delta, now, f"last {n} {unit}{'s' if n != 1 else ''}")
    m = re.search(r"\b(?:last|past) (hour|day|week)\b", low)
    if m:
        unit = m.group(1)
        delta = {"hour": timedelta(hours=1), "day": timedelta(days=1), "week": timedelta(weeks=1)}[unit]
        return Window(now - delta, now, f"last {unit}")
    if re.search(r"\blast night\b", low):
        return Window(today - timedelta(hours=6), today + timedelta(hours=6), "last night")
    if re.search(r"\b(today|this morning|this afternoon|tonight)\b", low):
        return Window(today, now, "today")
    m = re.search(r"\bsince (\d{4}-\d{2}-\d{2}(?:[t ]\d{2}:\d{2}(?::\d{2})?z?)?)", low)
    if m:
        try:
            return Window(clock.parse_iso(m.group(1).replace(" ", "T")), now, f"since {m.group(1)}")
        except ValueError:
            return None
    if re.search(r"\b(right now|currently|at the moment|latest)\b", low):
        return Window(now - timedelta(hours=6), now, "right now")
    return None


def route(question: str, known_services: list[str], now: datetime, linker=None, ctx=None) -> Plan:
    q = question.strip()
    plan = Plan(question=q)
    low = q.lower()
    plan.window = resolve_window(q, now)
    has_time = TIME_PHRASE.search(q) is not None or plan.window is not None
    # services mentioned
    svc_pat = {s: re.compile(r"\b" + re.escape(s) + r"(?:'s|’s|s)?\b", re.I) for s in known_services}
    plan.services = [s for s, p in svc_pat.items() if p.search(q)]
    plan.pr_refs = sorted({int(m.group(1)) for m in PR_RE.finditer(q)})
    # deploy service hint ("auth's deploy", "the auth deploy")
    for rx in DEPLOY_OF:
        m = rx.search(q)
        if m:
            cand = m.group(1).lower()
            if cand in HINT_STOP:
                continue
            if cand in known_services:
                plan.deploy_hint = cand
                break
    others = [s for s in plan.services if s != plan.deploy_hint]
    # the affected service is the one named with the symptom ("checkout latency"), not the one that deployed
    for s in others:
        if re.search(rf"\b{re.escape(s)}\b[^,.?]{{0,24}}\b(latenc|p9|slow|error|timeout|degrad|regress|spik|rps|traffic)", low) or \
           re.search(rf"\b(latenc\w*|p9\d|error\w*|slow\w*) (?:of|for|in|on) (?:the )?{re.escape(s)}\b", low):
            plan.affected = s
            break
    if plan.affected is None and others:
        plan.affected = others[0]
    for rx, name in METRIC_NAMES:
        if rx.search(q):
            plan.metric = name
            break

    procedural = PROCEDURAL.match(q) is not None
    intents: list[str] = []
    perf, causal, deploy_words = PERF.search(q), CAUSAL.search(q), DEPLOY_WORDS.search(q)
    explicit_cause = re.search(r"\b(root cause|what (?:caused|changed|broke)|why did|why is|why was|which (?:deploy|release|pr|change))\b", low) is not None
    if not procedural or has_time:
        if (perf and causal and (has_time or deploy_words or plan.pr_refs or explicit_cause)) or (plan.pr_refs and re.search(r"\b(cause\w*|why|broke|regress\w*|spik\w*)\b", low)):
            intents.append("change_analysis")
    if DEPENDENCY.search(q):
        intents.append("dependency")
    if not procedural or has_time:
        live_listing = LISTING.search(q) and LIST_VERB.search(q) and (has_time or re.search(r"\b(open|latest|current|recent)\b", low))
        live_metric = METRIC.search(q) and (has_time or re.search(r"\b(current|now|latest)\b", low))
        if (live_listing or live_metric) and "change_analysis" not in intents:
            intents.append("live_metrics")
    if not intents:
        intents = ["lookup"]
    plan.intents = intents
    plan.live = bool({"live_metrics", "change_analysis"} & set(intents))
    plan.needs_graph = bool({"dependency", "change_analysis"} & set(intents))
    if linker is not None:
        plan.symbols = linker(q, ctx)
    if "dependency" in intents and not plan.symbols and not plan.pr_refs and not plan.services:
        plan.notes.append("dependency question without a resolvable entity")
    return plan
