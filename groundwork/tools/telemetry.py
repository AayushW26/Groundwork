"""Telemetry access: sqlglot SQL guard with row-level-security rewriting, plus typed query helpers.

The guard accepts LLM- or user-authored SQL and returns SQL that is safe to run for ONE principal:
  * exactly one statement, SELECT / set-operation only, no DML/DDL/PRAGMA/ATTACH/INTO
  * every table must be on the allowlist (CTE references allowed; CTE names may not shadow real tables)
  * no table-valued functions, no dangerous functions (load_extension, readfile, pragma_*, ...)
  * `alias.service IN (<visible services>)` is injected into EVERY SELECT scope: CTE bodies, UNION arms,
    sub-selects and joins (service_edges additionally filters its `src` column)
  * LIMIT is clamped
Execution uses a read-only connection, `PRAGMA query_only`, a SQLite authorizer allowlist and a time budget.
"""
from __future__ import annotations

import re
import sqlite3
import time
from datetime import timedelta

import sqlglot
from sqlglot import exp

from groundwork import clock
from groundwork.config import TELEMETRY_TABLES

ALLOWED_TABLES = frozenset(TELEMETRY_TABLES)
ROW_COLUMNS = {"service_edges": ("service", "src")}
DEFAULT_COLUMNS = ("service",)
MAX_ROWS = 500
TIME_BUDGET_S = 1.5
SAFE_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

FORBIDDEN_NODES = tuple(getattr(exp, n) for n in (
    "Insert", "Update", "Delete", "Drop", "Create", "Alter", "Command", "Pragma", "Attach", "Detach", "Merge",
    "Transaction", "Commit", "Rollback", "Set", "Use", "Copy", "TruncateTable", "Into", "Analyze", "Describe", "Show",
    "AlterTable", "LoadData") if hasattr(exp, n))
FORBIDDEN_FUNCS = frozenset({"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer", "zipfile", "sqlar_compress",
                             "sqlar_uncompress", "randomblob", "zeroblob", "sqlite_compileoption_used", "sqlite_compileoption_get",
                             "sqlite_source_id", "sqlite_version", "sqlite_offset", "load_file", "system", "shell"})
SAFE_FUNCS = frozenset("""abs avg count sum total min max round coalesce ifnull nullif lower upper length substr substring instr
replace trim ltrim rtrim strftime datetime date time julianday unixepoch iif typeof group_concat like glob row_number rank
dense_rank lag lead first_value last_value ntile cume_dist percent_rank nth_value printf format likely unlikely sign
cast quote hex""".split())


class SqlGuardError(ValueError):
    pass


def _set_op():
    return getattr(exp, "SetOperation", exp.Union)


def _cte_names(root: exp.Expression) -> set[str]:
    names = set()
    for cte in root.find_all(exp.CTE):
        names.add(cte.alias_or_name.lower())
    return names


def _scope_tables(select: exp.Select) -> list[exp.Table]:
    """Tables that appear directly in this SELECT's FROM / JOIN clauses (not inside sub-selects)."""
    out: list[exp.Table] = []
    frm = select.args.get("from_") or select.args.get("from")
    if frm is not None:
        items = [frm.this]
    else:
        items = []
    for j in select.args.get("joins") or []:
        items.append(j.this)
    for it in items:
        if isinstance(it, exp.Table):
            out.append(it)
    return out


def guard_sql(sql: str, visible_services: list[str], *, max_rows: int = MAX_ROWS) -> str:
    """Validate and rewrite `sql` for a principal who may see `visible_services`. Raises SqlGuardError."""
    if not sql or len(sql) > 4000:
        raise SqlGuardError("empty or oversized SQL")
    for s in visible_services:
        if not SAFE_NAME.match(s):
            raise SqlGuardError(f"unsafe service name {s!r}")
    try:
        parsed = [p for p in sqlglot.parse(sql, read="sqlite") if p is not None]
    except sqlglot.errors.SqlglotError as e:
        raise SqlGuardError(f"could not parse SQL: {str(e).splitlines()[0]}") from None
    if len(parsed) != 1:
        raise SqlGuardError("exactly one statement is allowed")
    root = parsed[0]
    if not isinstance(root, (exp.Select, _set_op())):
        raise SqlGuardError(f"only SELECT statements are allowed (got {type(root).__name__})")
    bad = root.find(*FORBIDDEN_NODES)
    if bad is not None:
        raise SqlGuardError(f"forbidden operation {type(bad).__name__}")

    ctes = _cte_names(root)
    for name in ctes:
        if name in ALLOWED_TABLES:
            raise SqlGuardError(f"CTE name {name!r} shadows a real table")
    for t in root.find_all(exp.Table):
        if not isinstance(t.this, exp.Identifier):
            raise SqlGuardError("table-valued functions are not allowed")
        name = t.name.lower()
        if t.args.get("db") or t.args.get("catalog"):
            raise SqlGuardError("schema-qualified tables are not allowed")
        if name in ctes:
            continue
        if name not in ALLOWED_TABLES:
            raise SqlGuardError(f"table {t.name!r} is not allowed (allowed: {', '.join(sorted(ALLOWED_TABLES))})")
    for f in root.find_all(exp.Func):
        fname = (f.name if isinstance(f, exp.Anonymous) else f.sql_name()).lower()
        if fname in FORBIDDEN_FUNCS or fname.startswith(("pragma_", "sqlite_", "fts")):
            raise SqlGuardError(f"function {fname!r} is not allowed")

    in_list = [exp.Literal.string(s) for s in sorted(visible_services)] or [exp.Literal.string("\u0000none")]
    for select in list(root.find_all(exp.Select)):
        conds = []
        for t in _scope_tables(select):
            if t.name.lower() in ctes:
                continue
            alias = t.alias_or_name
            for col in ROW_COLUMNS.get(t.name.lower(), DEFAULT_COLUMNS):
                conds.append(exp.In(this=exp.column(col, table=alias), expressions=[e.copy() for e in in_list]))
        if not conds:
            continue
        cond = conds[0]
        for c in conds[1:]:
            cond = exp.and_(cond, c)
        existing = select.args.get("where")
        if existing is not None:
            cond = exp.and_(exp.paren(existing.this), cond)
        select.set("where", exp.Where(this=cond))

    if isinstance(root, exp.Select):
        lim = root.args.get("limit")
        n = None
        if lim is not None:
            try:
                n = int(lim.expression.name)
            except (ValueError, AttributeError, TypeError):
                n = None
        if n is None or n > max_rows or n < 0:
            root.set("limit", exp.Limit(expression=exp.Literal.number(max_rows)))
        out = root
    else:
        out = exp.select("*").from_(root.subquery("q")).limit(max_rows)
    return out.sql(dialect="sqlite")


_AUTH_OK = 0
_AUTH_DENY = 1


def _authorizer(allowed_tables: frozenset):
    def cb(action, arg1, arg2, dbname, source):
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
            return _AUTH_OK
        if action == sqlite3.SQLITE_READ:
            return _AUTH_OK if (arg1 or "").lower() in allowed_tables else _AUTH_DENY
        if action == sqlite3.SQLITE_FUNCTION:
            return _AUTH_OK if (arg2 or "").lower() in SAFE_FUNCS else _AUTH_DENY
        return _AUTH_DENY
    return cb


def run_select(db_path, sql: str, *, max_rows: int = MAX_ROWS, budget_s: float = TIME_BUDGET_S) -> dict:
    """Run already-guarded SQL on a read-only connection with an authorizer and a time budget."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2)
    try:
        con.execute("PRAGMA query_only=ON")
        try:  # CTE names are readable "tables" for the duration of this statement only
            extra = frozenset(_cte_names(sqlglot.parse_one(sql, read="sqlite")))
        except sqlglot.errors.SqlglotError:
            extra = frozenset()
        con.set_authorizer(_authorizer(ALLOWED_TABLES | extra))
        deadline = time.monotonic() + budget_s
        con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 2000)
        try:
            cur = con.execute(sql)
            cols = [d[0] for d in cur.description or []]
            rows = cur.fetchmany(max_rows + 1)
        except sqlite3.DatabaseError as e:
            if "interrupted" in str(e):
                raise SqlGuardError(f"query exceeded the {budget_s}s time budget") from None
            raise SqlGuardError(f"query failed: {e}") from None
        truncated = len(rows) > max_rows
        rows = rows[:max_rows]
        return {"columns": cols, "rows": [list(r) for r in rows], "row_count": len(rows), "truncated": truncated}
    finally:
        con.close()


class Telemetry:
    """Typed, principal-scoped telemetry helpers. Everything goes through `guard_sql`."""

    def __init__(self, db_path, ctx):
        self.db = db_path
        self.ctx = ctx
        self.visible = list(ctx.visible_services)

    # ---- generic
    def query(self, sql: str) -> dict:
        safe = guard_sql(sql, self.visible)
        res = run_select(self.db, safe)
        res["sql_executed"] = safe
        return res

    def _q(self, sql: str) -> list[dict]:
        res = run_select(self.db, guard_sql(sql, self.visible))
        cols = res["columns"]
        return [dict(zip(cols, r)) for r in res["rows"]]

    def can_see(self, service: str) -> bool:
        return service in self.visible

    @staticmethod
    def _svc(service: str) -> str:
        s = (service or "").strip().lower()
        if not SAFE_NAME.match(s):
            raise SqlGuardError(f"invalid service name {service!r}")
        return s

    @staticmethod
    def _ts(value: str) -> str:
        return clock.iso(clock.parse_iso(value))

    # ---- helpers
    def latency_series(self, service: str, since: str | None = None, until: str | None = None, metric: str = "p95_ms") -> dict:
        service = self._svc(service)
        if metric not in ("p50_ms", "p95_ms", "p99_ms", "error_rate", "rps"):
            raise SqlGuardError("unknown metric")
        if not self.can_see(service):
            return {"service": service, "withheld": True, "points": []}
        now = clock.now()
        since = self._ts(since) if since else clock.iso(now - timedelta(hours=72))
        until = self._ts(until) if until else clock.iso(now + timedelta(hours=1))
        rows = self._q(f"SELECT ts, {metric} AS v FROM service_latency WHERE service='{service}' AND ts >= '{since}' AND ts < '{until}' ORDER BY ts")
        pts = [[r["ts"], r["v"]] for r in rows]
        vals = [p[1] for p in pts]
        return {"service": service, "metric": metric, "points": pts, "n": len(pts),
                "min": min(vals) if vals else None, "max": max(vals) if vals else None,
                "avg": round(sum(vals) / len(vals), 2) if vals else None, "withheld": False}

    def latency_compare(self, service: str, at: str, window_hours: int = 6, metric: str = "p95_ms") -> dict:
        service = self._svc(service)
        if metric not in ("p50_ms", "p95_ms", "p99_ms", "error_rate", "rps"):
            raise SqlGuardError("unknown metric")
        window_hours = max(1, min(int(window_hours), 48))
        if not self.can_see(service):
            return {"service": service, "withheld": True}
        at_dt = clock.parse_iso(at)
        b_end = clock.floor_hour(at_dt)
        a_start = clock.ceil_hour(at_dt)
        if a_start == at_dt:  # deploy exactly on the hour: its own bucket counts as "after"
            b_end = at_dt
        b_start = b_end - timedelta(hours=window_hours)
        a_end = a_start + timedelta(hours=window_hours)
        row = self._q(
            f"SELECT (SELECT AVG({metric}) FROM service_latency WHERE service='{service}' AND ts >= '{clock.iso(b_start)}' AND ts < '{clock.iso(b_end)}') AS before_avg, "
            f"(SELECT COUNT(*) FROM service_latency WHERE service='{service}' AND ts >= '{clock.iso(b_start)}' AND ts < '{clock.iso(b_end)}') AS before_n, "
            f"(SELECT AVG({metric}) FROM service_latency WHERE service='{service}' AND ts >= '{clock.iso(a_start)}' AND ts < '{clock.iso(a_end)}') AS after_avg, "
            f"(SELECT COUNT(*) FROM service_latency WHERE service='{service}' AND ts >= '{clock.iso(a_start)}' AND ts < '{clock.iso(a_end)}') AS after_n")
        r = row[0] if row else {}
        b, a = r.get("before_avg"), r.get("after_avg")
        out = {"service": service, "metric": metric, "at": clock.iso(at_dt), "window_hours": window_hours,
               "before_avg": round(b, 4) if b is not None else None, "after_avg": round(a, 4) if a is not None else None,
               "before_n": r.get("before_n"), "after_n": r.get("after_n"),
               "before_window": [clock.iso(b_start), clock.iso(b_end)], "after_window": [clock.iso(a_start), clock.iso(a_end)],
               "withheld": False}
        if b is not None and a is not None:
            out["delta"] = round(a - b, 4)
            out["delta_pct"] = round((a - b) / b * 100.0, 1) if b else None
        return out

    def dependency_calls(self, target: str, at: str, window_hours: int = 6, endpoint: str | None = None) -> dict:
        target = self._svc(target)
        window_hours = max(1, min(int(window_hours), 48))
        if not self.can_see(target):
            return {"target": target, "withheld": True, "callers": []}
        at_dt = clock.parse_iso(at)
        b_end, a_start = clock.floor_hour(at_dt), clock.ceil_hour(at_dt)
        b_start, a_end = b_end - timedelta(hours=window_hours), a_start + timedelta(hours=window_hours)
        ep = ""
        if endpoint:
            if not re.fullmatch(r"[a-z_]{1,32}", endpoint):
                raise SqlGuardError("invalid endpoint")
            ep = f" AND e.endpoint='{endpoint}'"
        rows = self._q(
            f"SELECT e.src AS src, e.endpoint AS endpoint, "
            f"AVG(CASE WHEN e.ts >= '{clock.iso(b_start)}' AND e.ts < '{clock.iso(b_end)}' THEN e.calls_per_min END) AS before_avg, "
            f"AVG(CASE WHEN e.ts >= '{clock.iso(a_start)}' AND e.ts < '{clock.iso(a_end)}' THEN e.calls_per_min END) AS after_avg "
            f"FROM service_edges e WHERE e.service='{target}'{ep} GROUP BY e.src, e.endpoint ORDER BY e.src, e.endpoint")
        callers = []
        for r in rows:
            b, a = r["before_avg"], r["after_avg"]
            callers.append({"src": r["src"], "endpoint": r["endpoint"], "before_per_min": round(b, 4) if b is not None else None,
                            "after_per_min": round(a, 4) if a is not None else None,
                            "ratio": round(a / b, 1) if b and a is not None else None})
        return {"target": target, "at": clock.iso(at_dt), "callers": callers, "withheld": False}

    def recent_deploys(self, since_hours: float | None = None, since_iso: str | None = None, service: str | None = None,
                       until_iso: str | None = None, limit: int = 50) -> dict:
        now = clock.now()
        if since_iso:
            since = clock.iso(clock.parse_iso(since_iso))
        else:
            since = clock.iso(now - timedelta(hours=float(since_hours if since_hours is not None else 24)))
        until = clock.iso(clock.parse_iso(until_iso)) if until_iso else clock.iso(now + timedelta(hours=1))
        where = f"ts >= '{since}' AND ts <= '{until}'"
        if service:
            where += f" AND service='{self._svc(service)}'"
        rows = self._q(f"SELECT id, ts, service, version, pr, sha, author, summary FROM deploys WHERE {where} ORDER BY ts DESC LIMIT {max(1, min(int(limit), 200))}")
        return {"deploys": rows, "since": since, "until": until, "count": len(rows)}

    def list_incidents(self, status: str | None = None, since_hours: float | None = None, limit: int = 50) -> dict:
        where = ["1=1"]
        if status:
            if status not in ("open", "closed"):
                raise SqlGuardError("status must be open or closed")
            where.append(f"status='{status}'")
        if since_hours is not None:
            where.append(f"opened_at >= '{clock.iso(clock.now() - timedelta(hours=float(since_hours)))}'")
        rows = self._q("SELECT id, opened_at, closed_at, status, severity, title, commander, service FROM incidents "
                       f"WHERE {' AND '.join(where)} ORDER BY opened_at DESC LIMIT {max(1, min(int(limit), 200))}")
        return {"incidents": rows, "count": len(rows)}
