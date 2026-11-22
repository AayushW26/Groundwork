"""Phase 2: deterministic authorization (Zanzibar-style ReBAC), compiled to SQL.

The LLM never decides access. A user's `AccessContext` is derived from relationship tuples:

    team:payments#member@user:bob          group membership
    org:acme#member@user:alice             employees
    tier:internal#reader@user:alice        clearance (one tuple per tier <= clearance)
    service:payments#viewer@team:payments#member   explicit need-to-know
    service:payments#viewer@user:sam       DERIVED incident break-glass (expires 72 h after open)

and compiled to one parameterized SQL predicate that every retrieval channel applies as a
pre-filter. The Python `can_read` is the same rule; a property test asserts they agree.

Rule (team, tier, service):
    public                      -> everyone
    internal                    -> employees with clearance >= internal
    confidential / restricted   -> clearance >= tier AND (team member OR explicit viewer grant)
    break-glass                 -> viewer on the incident's services up to `confidential`,
                                   regardless of clearance, until it expires. Never `restricted`.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from groundwork import clock
from groundwork.config import BREAK_GLASS_HOURS, TIER_RANK, TIERS, World
from groundwork.ingest.ownership import Manifest

BREAK_GLASS_MAX_RANK = TIER_RANK["confidential"]


@dataclass(frozen=True)
class User:
    id: str
    name: str = ""
    teams: tuple = ()
    clearance: str = "public"
    roles: tuple = ()
    employee: bool = True


@dataclass(frozen=True)
class Tuple:
    obj: str
    relation: str
    subject: str  # "user:alice" | "team:payments#member" | "user:*"
    expires_at: datetime | None = None
    derived_from: str = ""

    def __str__(self) -> str:
        return f"{self.obj}#{self.relation}@{self.subject}"


class TupleStore:
    """A tiny relationship-tuple store with userset expansion."""

    def __init__(self) -> None:
        self._tuples: list[Tuple] = []
        self._lock = threading.Lock()

    def add(self, obj: str, relation: str, subject: str, expires_at: datetime | None = None, derived_from: str = "") -> None:
        with self._lock:
            self._tuples.append(Tuple(obj, relation, subject, expires_at, derived_from))

    def all(self) -> list[Tuple]:
        return list(self._tuples)

    def _live(self, now: datetime):
        return [t for t in self._tuples if t.expires_at is None or now < t.expires_at]

    def _is_member(self, userset: str, user: str, now: datetime, seen: frozenset = frozenset()) -> bool:
        # userset like "team:payments#member"
        if userset in seen:
            return False
        obj, _, rel = userset.partition("#")
        for t in self._live(now):
            if t.obj == obj and t.relation == (rel or "member"):
                if t.subject in (f"user:{user}", "user:*"):
                    return True
                if "#" in t.subject and self._is_member(t.subject, user, now, seen | {userset}):
                    return True
        return False

    def check(self, obj: str, relation: str, user: str, now: datetime) -> bool:
        return self._is_member(f"{obj}#{relation}", user, now)

    def grants(self, obj_type: str, relation: str, user: str, now: datetime) -> list[Tuple]:
        """Direct or userset-expanded tuples of a type that grant `relation` to the user."""
        out = []
        for t in self._live(now):
            if t.obj.startswith(obj_type + ":") and t.relation == relation:
                if t.subject in (f"user:{user}", "user:*"):
                    out.append(t)
                elif "#" in t.subject and self._is_member(t.subject, user, now):
                    out.append(t)
        return out


@dataclass
class AuditEvent:
    ts: str
    user: str
    action: str
    detail: dict


class AccessContext:
    """Everything the system needs to know about what one user may read, at one instant."""

    def __init__(self, user: User, now: datetime, clearance_rank: int, employee: bool, teams: tuple,
                 granted: dict[str, str], breakglass: dict[str, dict], manifest: Manifest):
        self.user = user
        self.now = now
        self.clearance_rank = clearance_rank
        self.employee = employee
        self.teams = tuple(sorted(teams))
        self.granted = dict(granted)  # service -> source (explicit viewer grants)
        self.breakglass = dict(breakglass)  # service -> {incident, expires_at}
        self.manifest = manifest
        self._audit: list[AuditEvent] = []
        self._lock = threading.Lock()
        self._open_rank = min(clearance_rank, TIER_RANK["internal"]) if employee else 0
        self.record("context", clearance=TIERS[clearance_rank], teams=list(self.teams),
                    grants=sorted(self.granted), breakglass=sorted(self.breakglass))

    # ----------------------------------------------------------------- decision
    def can_read(self, team: str, tier: str, service: str = "") -> bool:
        rank = TIER_RANK[tier] if isinstance(tier, str) else int(tier)
        if rank <= self._open_rank:
            return True
        if service and service in self.breakglass and rank <= BREAK_GLASS_MAX_RANK:
            return True
        if rank > self.clearance_rank:
            return False
        if team in self.teams:
            return True
        return bool(service and service in self.granted)

    def can_read_service(self, service: str) -> bool:
        o = self.manifest.service_ownership(service)
        if o is None:
            return False
        return self.can_read(o.team, o.tier, service)

    def can_read_path(self, path: str) -> bool:
        o = self.manifest.resolve(path)
        return self.can_read(o.team, o.tier, o.service)

    @property
    def visible_services(self) -> list[str]:
        return sorted(s for s in self.manifest.services if self.can_read_service(s))

    @property
    def hidden_services(self) -> list[str]:
        vis = set(self.visible_services)
        return sorted(s for s in self.manifest.services if s not in vis)

    # ----------------------------------------------------------------- compile to SQL
    def sql_predicate(self, alias: str = "", prefix: str = "acl") -> tuple[str, dict]:
        """Parameterized predicate over columns tier_rank, team, service of `alias`."""
        a = f"{alias}." if alias else ""
        params: dict = {f"{prefix}_open": self._open_rank, f"{prefix}_clr": self.clearance_rank,
                        f"{prefix}_bg": BREAK_GLASS_MAX_RANK}
        clauses = [f"{a}tier_rank <= :{prefix}_open"]
        if self.teams:
            names = []
            for i, t in enumerate(self.teams):
                params[f"{prefix}_t{i}"] = t
                names.append(f":{prefix}_t{i}")
            clauses.append(f"({a}tier_rank <= :{prefix}_clr AND {a}team IN ({','.join(names)}))")
        if self.granted:
            names = []
            for i, s in enumerate(sorted(self.granted)):
                params[f"{prefix}_g{i}"] = s
                names.append(f":{prefix}_g{i}")
            clauses.append(f"({a}tier_rank <= :{prefix}_clr AND {a}service IN ({','.join(names)}))")
        if self.breakglass:
            names = []
            for i, s in enumerate(sorted(self.breakglass)):
                params[f"{prefix}_b{i}"] = s
                names.append(f":{prefix}_b{i}")
            clauses.append(f"({a}tier_rank <= :{prefix}_bg AND {a}service IN ({','.join(names)}))")
        return "(" + " OR ".join(clauses) + ")", params

    # ----------------------------------------------------------------- identity of a policy
    def fingerprint(self) -> str:
        """Stable hash of (clearance, employee, teams, grants). Scopes caches."""
        blob = json.dumps({"c": self.clearance_rank, "e": self.employee, "t": list(self.teams),
                           "g": sorted(self.granted), "b": sorted(self.breakglass)}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def grants_view(self) -> list[dict]:
        out = [{"service": s, "source": src, "kind": "explicit"} for s, src in sorted(self.granted.items())]
        for s, g in sorted(self.breakglass.items()):
            out.append({"service": s, "source": g["incident"], "kind": "break-glass",
                        "expires_at": clock.iso(g["expires_at"])})
        return out

    # ----------------------------------------------------------------- audit
    def record(self, action: str, **detail) -> None:
        with self._lock:
            self._audit.append(AuditEvent(clock.iso(self.now), self.user.id, action, detail))
            if len(self._audit) > 2000:
                del self._audit[:1000]

    def audit_log(self) -> list[dict]:
        with self._lock:
            return [{"ts": e.ts, "user": e.user, "action": e.action, **e.detail} for e in self._audit]


class PolicyEngine:
    """Builds `AccessContext`s from users.json, the ownership manifest and the incident feed."""

    def __init__(self, world: World, manifest: Manifest | None = None):
        self.world = world
        self.manifest = manifest or Manifest.load(world.repo)
        self.users = self._load_users(world.users_json)
        self.base = TupleStore()
        self._build_base_tuples()

    @staticmethod
    def _load_users(path: Path) -> dict[str, User]:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        out = {}
        for u in data["users"]:
            out[u["id"]] = User(u["id"], u.get("name", ""), tuple(u.get("teams", [])), u.get("clearance", "public"),
                                tuple(u.get("roles", [])), bool(u.get("employee", True)))
        return out

    def _build_base_tuples(self) -> None:
        t = self.base
        t.add("tier:public", "reader", "user:*")
        for u in self.users.values():
            for team in u.teams:
                t.add(f"team:{team}", "member", f"user:{u.id}")
            if u.employee:
                t.add("org:acme", "member", f"user:{u.id}")
            else:
                t.add("org:acme", "contractor", f"user:{u.id}")
            for tier in TIERS[: TIER_RANK[u.clearance] + 1]:
                t.add(f"tier:{tier}", "reader", f"user:{u.id}")
        for name, s in self.manifest.services.items():
            t.add(f"service:{name}", "viewer", f"team:{s['team']}#member")

    def list_users(self) -> list[User]:
        return list(self.users.values())

    def incident_grants(self, now: datetime) -> list[dict]:
        """Open incidents -> [{id, commander, opened_at, expires_at, services}]."""
        db = self.world.telemetry_db
        if not Path(db).exists():
            return []
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            rows = con.execute("SELECT id, commander, opened_at FROM incidents WHERE status='open'").fetchall()
            out = []
            for iid, commander, opened in rows:
                services = [r[0] for r in con.execute("SELECT service FROM incident_services WHERE incident_id=?", (iid,))]
                opened_dt = clock.parse_iso(opened)
                out.append({"id": iid, "commander": commander, "opened_at": opened_dt,
                            "expires_at": opened_dt + timedelta(hours=BREAK_GLASS_HOURS), "services": services})
            return out
        finally:
            con.close()

    def context_for(self, user_id: str, now: datetime | None = None) -> AccessContext:
        now = now or clock.now()
        user = self.users.get(user_id)
        if user is None:
            raise KeyError(f"unknown user {user_id!r}")
        store = TupleStore()
        for tup in self.base.all():
            store.add(tup.obj, tup.relation, tup.subject, tup.expires_at, tup.derived_from)
        for inc in self.incident_grants(now):  # derived break-glass tuples
            for svc in inc["services"]:
                store.add(f"service:{svc}", "viewer", f"user:{inc['commander']}", inc["expires_at"], f"incident:{inc['id']}")
        clearance_rank = max([TIER_RANK[tt] for tt in TIERS if store.check(f"tier:{tt}", "reader", user.id, now)] or [0])
        employee = store.check("org:acme", "member", user.id, now)
        teams = tuple(t for t in {tt for u in [user] for tt in u.teams} if store.check(f"team:{t}", "member", user.id, now))
        granted: dict[str, str] = {}
        breakglass: dict[str, dict] = {}
        for g in store.grants("service", "viewer", user.id, now):
            svc = g.obj.split(":", 1)[1]
            if g.derived_from:
                breakglass[svc] = {"incident": g.derived_from.split(":", 1)[1], "expires_at": g.expires_at}
            elif g.subject.startswith("user:"):
                granted[svc] = "grant"
            # team-userset viewer tuples are the owner-team relationship, covered by `teams`
        return AccessContext(user, now, clearance_rank, employee, teams, granted, breakglass, self.manifest)

    def grant(self, user_id: str, service: str) -> None:
        """Add an explicit (non-derived) viewer grant. Used by tests and admin tooling."""
        self.base.add(f"service:{service}", "viewer", f"user:{user_id}")
