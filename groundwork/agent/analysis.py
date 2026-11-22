"""Pure analysis functions for change questions (no I/O, easy to test).

* `detect_change_point`  least-squares single mean-shift with onset refinement (a half-affected bucket
                         at the deploy hour is attributed to the change, not to the baseline)
* `attribute_deploys`    score each candidate deploy: temporal lead <= 2 h, structural link to the affected
                         service, observed effect at the deploy's OWN time, own-service flatness
* `consistency`          do the services the call graph PREDICTS would regress match the ones that DID?
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta

from groundwork import clock

MIN_SEGMENT = 4


@dataclass
class ChangePoint:
    index: int  # first affected bucket
    onset: str  # ISO ts of that bucket
    before_mean: float
    after_mean: float
    delta: float
    rel: float
    z: float
    direction: str
    n_before: int
    n_after: int

    def as_dict(self) -> dict:
        return asdict(self)


def _mean(v: list[float]) -> float:
    return sum(v) / len(v) if v else 0.0


def _std(v: list[float]) -> float:
    if len(v) < 2:
        return 0.0
    m = _mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def detect_change_point(points: list, min_rel: float = 0.15, min_z: float = 3.0) -> ChangePoint | None:
    """points: [[ts, value], ...] in time order. Returns None for flat series."""
    vals = [float(p[1]) for p in points if p[1] is not None]
    ts = [p[0] for p in points if p[1] is not None]
    n = len(vals)
    if n < 2 * MIN_SEGMENT:
        return None
    best_k, best_sse = None, float("inf")
    for k in range(MIN_SEGMENT, n - MIN_SEGMENT + 1):
        a, b = vals[:k], vals[k:]
        ma, mb = _mean(a), _mean(b)
        sse = sum((x - ma) ** 2 for x in a) + sum((x - mb) ** 2 for x in b)
        if sse < best_sse:
            best_sse, best_k = sse, k
    if best_k is None:
        return None
    k = best_k
    ma, mb = _mean(vals[:k]), _mean(vals[k:])
    delta = mb - ma
    if ma <= 0 or abs(delta) / ma < min_rel:
        return None
    resid = math.sqrt(best_sse / max(n - 2, 1))
    z = abs(delta) / max(resid, 1e-9)
    if z < min_z:
        return None
    sign = 1 if delta > 0 else -1
    # onset refinement: walk back while buckets already sit >= 25% of the way to the new level
    onset = k
    while onset - 1 >= MIN_SEGMENT and sign * (vals[onset - 1] - ma) >= 0.25 * abs(delta):
        onset -= 1
    # a partial bucket just after the split that is still near baseline belongs to the baseline
    before = vals[:onset]
    after = vals[onset + 1:] if onset + 1 < n else vals[onset:]
    bm, am = _mean(before), _mean(after)
    return ChangePoint(onset, ts[onset], round(bm, 1), round(am, 1), round(am - bm, 1), round((am - bm) / bm, 3) if bm else 0.0,
                       round(z, 1), "up" if sign > 0 else "down", len(before), len(after))


@dataclass
class Attribution:
    deploy: dict
    score: float
    temporal: float
    structural: float
    effect: float
    flat: float
    lead_hours: float | None
    structural_kind: str
    effect_rel: float | None
    own_flat: bool | None
    reasons: list = field(default_factory=list)

    def as_dict(self) -> dict:
        d = asdict(self)
        return d


def temporal_score(deploy_ts: datetime, onset: datetime | None) -> tuple[float, float | None]:
    """(score, lead hours). The deploy must precede (or sit in) the onset bucket; a lead > 2 h is weak."""
    if onset is None:
        return 0.0, None
    if deploy_ts >= onset + timedelta(hours=1):
        return 0.0, None  # deployed after the regression had already started
    lead = max(0.0, (onset - deploy_ts).total_seconds() / 3600.0)
    if lead <= 2.0:
        return round(1.0 - 0.25 * (lead / 2.0), 3), round(lead, 2)
    if lead <= 6.0:
        return 0.2, round(lead, 2)
    return 0.05, round(lead, 2)


def attribute_deploys(deploys: list[dict], onset_iso: str | None, affected: str, impacts: dict, compares: dict,
                      own_compares: dict, flat_pct: float = 15.0) -> list[Attribution]:
    """Rank candidate deploys.

    impacts[deploy_id]      graph_impact output for that deploy's PR (or {})
    compares[deploy_id]     latency_compare(affected) at that deploy's own time, isolated from later deploys
    own_compares[deploy_id] latency_compare(deploy.service) at that deploy's time
    """
    onset = clock.parse_iso(onset_iso) if onset_iso else None
    out: list[Attribution] = []
    for d in deploys:
        dts = clock.parse_iso(d["ts"])
        t, lead = temporal_score(dts, onset)
        imp = impacts.get(d["id"]) or {}
        deps = {x["service"] for x in imp.get("dependents", [])}
        if d["service"] == affected:
            s, kind = 1.0, "same service"
        elif affected in deps:
            s, kind = 1.0, "call path"
        elif affected in set(imp.get("service_level_dependents", [])):
            s, kind = 0.4, "service dependency only"
        else:
            s, kind = 0.0, "none"
        cmp = compares.get(d["id"]) or {}
        rel = cmp.get("delta_pct")
        if rel is None:
            eff = 0.0
        elif rel >= 25.0:
            eff = 1.0
        elif rel >= 10.0:
            eff = 0.5
        else:
            eff = 0.0
        own = own_compares.get(d["id"]) or {}
        own_rel = own.get("delta_pct")
        own_flat = (abs(own_rel) < flat_pct) if own_rel is not None else None
        flat = 1.0 if (s >= 1.0 and own_flat and d["service"] != affected) else 0.0
        score = round(0.30 * t + 0.30 * s + 0.30 * eff + 0.10 * flat, 3)
        reasons = []
        reasons.append(f"temporal lead {lead:.1f} h" if lead is not None else "deployed after onset" if onset else "no onset")
        reasons.append(f"structural link: {kind}")
        reasons.append("observed effect at its own deploy time: " + (f"{rel:+.0f}%" if rel is not None else "n/a"))
        if own_flat is not None:
            reasons.append("own service " + ("flat" if own_flat else "also changed"))
        out.append(Attribution(d, score, t, s, eff, flat, lead, kind, rel, own_flat, reasons))
    out.sort(key=lambda a: (-a.score, a.deploy["ts"]))
    return out


def consistency(predicted: list[str], observed: dict[str, dict], deploy_service: str, min_rel: float = 25.0, min_abs: float = 20.0) -> dict:
    """Compare services the call graph predicts will regress with those whose latency actually did."""
    regressed, flat = [], []
    for svc, cmp in sorted(observed.items()):
        if cmp.get("withheld") or cmp.get("delta") is None:
            continue
        if cmp.get("delta_pct") is not None and cmp["delta_pct"] >= min_rel and cmp["delta"] >= min_abs:
            regressed.append(svc)
        else:
            flat.append(svc)
    pred = sorted(set(predicted))
    matched = sorted(set(pred) & set(regressed))
    unpredicted = sorted(set(regressed) - set(pred) - {deploy_service})
    predicted_flat = sorted(set(pred) - set(regressed))
    flat_unpredicted = sorted(s for s in flat if s not in pred and s != deploy_service)
    return {"predicted": pred, "observed_regressed": regressed, "matched": matched, "unpredicted_regressions": unpredicted,
            "predicted_but_flat": predicted_flat, "correctly_flat": flat_unpredicted,
            "consistent": not unpredicted and not predicted_flat and bool(pred)}
