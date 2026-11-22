"""Phase 0: build the demo world.

    python demo/build_corpus.py [--out demo_world] [--now 2026-11-22T10:00:00Z]

Generates, relative to "now" (UTC) so that "yesterday" always works:
  * a git monorepo `acme-shop` with real history ending in PR #482 (the regression)
  * RFCs, a runbook, a restricted postmortem, a vector-drawn architecture PDF
  * telemetry.db (hourly latency for 72 h, deploys, incidents, service edges)
  * users.json and world.json
Prints the regression SHA.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sqlite3
import stat
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo import repo_files as rf  # noqa: E402
from groundwork import clock  # noqa: E402
from groundwork.config import World  # noqa: E402

FETCH_MS = 188.0
BASE_P95 = {"gateway": 85.0, "auth": 14.0, "checkout": 312.0, "cart": 61.0,
            "orders": 138.0, "inventory": 47.0, "payments": 208.0}
# number of validate() calls on each service's request path (a checkout validates three times)
VALIDATES = {"gateway": 1, "checkout": 3, "orders": 1, "payments": 1, "auth": 0, "cart": 0, "inventory": 0}
BASE_RPS = {"gateway": 70.0, "auth": 12.0, "checkout": 7.0, "cart": 22.0, "orders": 6.0,
            "inventory": 14.0, "payments": 6.4}

USERS = {
    "users": [
        {"id": "alice", "name": "Alice Chen", "teams": ["checkout"], "clearance": "internal", "roles": [], "employee": True},
        {"id": "bob", "name": "Bob Rao", "teams": ["payments"], "clearance": "confidential", "roles": [], "employee": True},
        {"id": "carol", "name": "Carol Diaz", "teams": ["auth"], "clearance": "internal", "roles": [], "employee": True},
        {"id": "sam", "name": "Sam Okafor", "teams": ["sre"], "clearance": "internal", "roles": ["incident-responder"], "employee": True},
        {"id": "erin", "name": "Erin Walsh", "teams": ["security"], "clearance": "restricted", "roles": [], "employee": True},
        {"id": "dave", "name": "Dave Moore (contractor)", "teams": ["contractors"], "clearance": "public", "roles": [], "employee": False},
    ]
}


# --------------------------------------------------------------------------- git helpers
def _rm_readonly(func, path, _exc):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def git(repo: Path, *args: str, date: str | None = None, check: bool = True) -> str:
    env = dict(os.environ)
    env.update({
        "GIT_AUTHOR_NAME": "Acme Dev", "GIT_AUTHOR_EMAIL": "dev@acme.example",
        "GIT_COMMITTER_NAME": "Acme Dev", "GIT_COMMITTER_EMAIL": "dev@acme.example",
        "GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0",
    })
    if date:
        env["GIT_AUTHOR_DATE"] = date
        env["GIT_COMMITTER_DATE"] = date
    cmd = ["git", "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false", "-c", "core.safecrlf=false",
           "-c", "init.defaultBranch=main", *args]
    r = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True, encoding="utf-8")
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def write_files(repo: Path, files: dict[str, str | bytes | None]) -> None:
    for rel, content in files.items():
        p = repo / rel
        if content is None:
            if p.exists():
                p.unlink()
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_bytes(content.encode("utf-8"))


def commit(repo: Path, files: dict, message: str, when: datetime) -> str:
    write_files(repo, files)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message, date=when.strftime("%Y-%m-%dT%H:%M:%S+0000"))
    return git(repo, "rev-parse", "HEAD")


# --------------------------------------------------------------------------- PDF
BOXES = {  # service -> (cx, cy)
    "gateway": (421, 520), "checkout": (200, 390), "auth": (640, 390),
    "cart": (80, 230), "inventory": (240, 230), "payments": (420, 230), "orders": (600, 230),
}
BOX_W, BOX_H = 120, 44
# (src, dst, (x1,y1), (x2,y2)): explicit anchor points on the box outlines (PDF coordinates)
ARROWS = [
    ("gateway", "checkout", (381, 498), (230, 412)),
    ("gateway", "auth", (461, 498), (610, 412)),
    ("checkout", "auth", (260, 390), (580, 390)),
    ("checkout", "cart", (170, 368), (95, 252)),
    ("checkout", "inventory", (205, 368), (230, 252)),
    ("checkout", "payments", (240, 368), (390, 252)),
    ("checkout", "orders", (255, 368), (570, 252)),
    ("payments", "auth", (450, 252), (620, 368)),
    ("orders", "auth", (640, 252), (640, 368)),
]


def build_architecture_pdf(path: Path) -> None:
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path), pagesize=landscape(A4), pageCompression=0)
    c.setTitle("Acme Shop architecture")
    c.setFont("Helvetica-Bold", 18)
    c.drawString(40, 560, "Acme Shop: service architecture")
    c.setFont("Helvetica", 10)
    c.drawString(40, 543, "Arrows point from caller to callee. Every service that validates a token calls auth.")
    c.setLineWidth(1.2)
    for name, (cx, cy) in BOXES.items():
        c.rect(cx - BOX_W / 2, cy - BOX_H / 2, BOX_W, BOX_H, stroke=1, fill=0)
        c.setFont("Helvetica-Bold", 12)
        c.drawCentredString(cx, cy - 4, name)
    for _src, _dst, (x1, y1), (x2, y2) in ARROWS:
        c.line(x1, y1, x2, y2)
        ang = math.atan2(y2 - y1, x2 - x1)
        for sign in (-1, 1):
            a = ang + math.pi + sign * math.radians(25)
            c.line(x2, y2, x2 + 10 * math.cos(a), y2 + 10 * math.sin(a))
    c.showPage()
    c.setFont("Helvetica-Bold", 16)
    c.drawString(40, 540, "Token validation on the checkout path")
    c.setFont("Helvetica", 11)
    lines = [
        "A checkout validates the token three times: once at the gateway, once in",
        "CheckoutAuth.verify_request and once in the payments charge_endpoint.",
        "Every validation runs TokenValidator.validate() from the auth service.",
        "The validator budget is 2 ms per call (RFC-012), so three calls cost 6 ms in total.",
        "Orders also validates the token when a customer reads an order.",
    ]
    y = 510
    for ln in lines:
        c.drawString(40, y, ln)
        y -= 18
    c.showPage()
    c.save()


# --------------------------------------------------------------------------- telemetry
def _diurnal(dt: datetime) -> float:
    return 1.0 + 0.05 * math.sin(2 * math.pi * (dt.hour + dt.minute / 60 - 8) / 24)


def _effect_fraction(bucket: datetime, deploy: datetime) -> float:
    end = bucket + timedelta(hours=1)
    if end <= deploy:
        return 0.0
    if bucket >= deploy:
        return 1.0
    return (end - deploy).total_seconds() / 3600.0


def build_telemetry(db: Path, now: datetime, deploys: list[dict], incidents: list[dict]) -> None:
    rng = random.Random(482)
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    con.executescript("""
    CREATE TABLE service_latency(ts TEXT NOT NULL, service TEXT NOT NULL, p50_ms REAL, p95_ms REAL, p99_ms REAL,
                                 error_rate REAL, rps REAL, PRIMARY KEY(service, ts));
    CREATE TABLE deploys(id TEXT PRIMARY KEY, ts TEXT NOT NULL, service TEXT NOT NULL, version TEXT, pr INTEGER,
                         sha TEXT, author TEXT, summary TEXT);
    CREATE TABLE incidents(id TEXT PRIMARY KEY, opened_at TEXT NOT NULL, closed_at TEXT, status TEXT, severity TEXT,
                           title TEXT, commander TEXT, service TEXT NOT NULL);
    CREATE TABLE incident_services(incident_id TEXT, service TEXT);
    CREATE TABLE service_edges(ts TEXT NOT NULL, service TEXT NOT NULL, src TEXT NOT NULL, dst TEXT NOT NULL,
                               endpoint TEXT, calls_per_min REAL);
    CREATE INDEX ix_lat_ts ON service_latency(ts);
    CREATE INDEX ix_edges ON service_edges(service, ts);
    """)
    auth_deploy = next(d for d in deploys if d["service"] == "auth" and d["pr"] == 482)
    adt = clock.parse_iso(auth_deploy["ts"])
    start = clock.floor_hour(now) - timedelta(hours=71)
    buckets = [start + timedelta(hours=i) for i in range(72)]
    lat_rows = []
    edge_rows = []
    for svc, base in BASE_P95.items():
        for b in buckets:
            f = _effect_fraction(b, adt)
            n = VALIDATES[svc]
            effect = f * n * (FETCH_MS + rng.gauss(0, 3.0))
            p95 = base * _diurnal(b) + rng.gauss(0, base * 0.012) + effect
            p50 = p95 * 0.52 - effect * 0.05
            p99 = p95 * 1.55 + effect * 0.25
            err = 0.002 + (0.011 * f if svc == "checkout" else 0.0) + abs(rng.gauss(0, 0.0003))
            rps = BASE_RPS[svc] * _diurnal(b) * (1 + rng.gauss(0, 0.02))
            lat_rows.append((clock.iso(b), svc, round(p50, 1), round(p95, 1), round(p99, 1), round(err, 4), round(rps, 2)))
    for b in buckets:
        f = _effect_fraction(b, adt)
        for src in ("gateway", "checkout", "orders", "payments"):
            rpm = BASE_RPS[src] * 60 * _diurnal(b) * (1 + rng.gauss(0, 0.02))
            before = 3.0 + abs(rng.gauss(0, 0.5))
            after = rpm * 1.0
            edge_rows.append((clock.iso(b), "auth", src, "auth", "jwks_fetch", round(before * (1 - f) + after * f, 1)))
        for src, dst, k in (("gateway", "checkout", 6.0), ("checkout", "cart", 5.7), ("checkout", "inventory", 11.5),
                            ("checkout", "payments", 5.4), ("checkout", "orders", 5.1)):
            rate = k * 60 * _diurnal(b) * (1 + rng.gauss(0, 0.02))
            edge_rows.append((clock.iso(b), dst, src, dst, "rpc", round(rate, 1)))
    con.executemany("INSERT INTO service_latency VALUES (?,?,?,?,?,?,?)", lat_rows)
    con.executemany("INSERT INTO service_edges VALUES (?,?,?,?,?,?)", edge_rows)
    con.executemany("INSERT INTO deploys VALUES (?,?,?,?,?,?,?,?)",
                    [(d["id"], d["ts"], d["service"], d["version"], d["pr"], d["sha"], d["author"], d["summary"]) for d in deploys])
    for inc in incidents:
        con.execute("INSERT INTO incidents VALUES (?,?,?,?,?,?,?,?)",
                    (inc["id"], inc["opened_at"], inc.get("closed_at"), inc["status"], inc["severity"], inc["title"],
                     inc["commander"], inc["service"]))
        for s in inc["services"]:
            con.execute("INSERT INTO incident_services VALUES (?,?)", (inc["id"], s))
    con.commit()
    con.close()


# --------------------------------------------------------------------------- main build
def build(out: str | Path, now: datetime | None = None, quiet: bool = False) -> dict:
    out = Path(out).resolve()
    now = (now or clock.now()).astimezone(timezone.utc).replace(second=0, microsecond=0)
    if out.exists():
        if any(out.iterdir()) and not (out / "world.json").exists():
            raise SystemExit(f"refusing to overwrite non-world directory {out}")
        shutil.rmtree(out, onerror=_rm_readonly)
    out.mkdir(parents=True)
    repo = out / "acme-shop"
    repo.mkdir()
    git(repo, "init", "-q")

    yesterday = clock.day_start(now) - timedelta(days=1)
    t_pr482 = yesterday.replace(hour=13, minute=50)
    t_deploy_auth = yesterday.replace(hour=14, minute=30)
    t_pr479 = yesterday.replace(hour=10, minute=40)
    t_deploy_inv = t_deploy_auth - timedelta(hours=3, minutes=30)  # the decoy: 3.5 h earlier

    pdf_path = out / "_architecture.pdf"
    build_architecture_pdf(pdf_path)
    initial = dict(rf.INITIAL_FILES)
    initial["docs/architecture.pdf"] = pdf_path.read_bytes()
    pdf_path.unlink()

    sha1 = commit(repo, initial, "Initial import of acme-shop", now - timedelta(days=30))
    sha2 = commit(repo, {"services/checkout/handler.py": rf.CHECKOUT_HANDLER_V2},
                  "checkout: add idempotency keys to place_order (#431)", now - timedelta(days=20))
    sha3 = commit(repo, {"docs/rfcs/RFC-019-checkout-latency-slo.md": rf.RFC_019},
                  "docs: add RFC-019 checkout latency SLO (#455)", now - timedelta(days=14))
    sha4 = commit(repo, {"services/payments/fraud_rules.py": rf.FRAUD_RULES_V2},
                  "payments: tune fraud review threshold (#470)", now - timedelta(days=6))
    sha5 = commit(repo, {"services/inventory/stock.py": rf.INVENTORY_STOCK_V2},
                  "inventory: batch stock lookups (#479)", t_pr479)
    sha6 = commit(repo, {"services/auth/token_validator.py": rf.AUTH_TOKEN_VALIDATOR_V2},
                  "refresh JWKS on every request (SEC-311) (#482)\n\nRemoves JwksCache so TokenValidator.validate() "
                  "calls JwksClient.fetch_keys() on every request, so revoked keys stop working immediately.",
                  t_pr482)

    deploys = [
        {"id": "dep-3101", "ts": clock.iso(now - timedelta(days=20) + timedelta(hours=1)), "service": "checkout", "version": "v5.2.0",
         "pr": 431, "sha": sha2, "author": "alice", "summary": "checkout: add idempotency keys to place_order"},
        {"id": "dep-3118", "ts": clock.iso(now - timedelta(days=6) + timedelta(hours=2)), "service": "payments", "version": "v1.7.4",
         "pr": 470, "sha": sha4, "author": "bob", "summary": "payments: tune fraud review threshold"},
        {"id": "dep-3140", "ts": clock.iso(t_deploy_inv), "service": "inventory", "version": "v3.8.1",
         "pr": 479, "sha": sha5, "author": "frank", "summary": "inventory: batch stock lookups"},
        {"id": "dep-3141", "ts": clock.iso(t_deploy_auth), "service": "auth", "version": "v2.14.0",
         "pr": 482, "sha": sha6, "author": "carol", "summary": "refresh JWKS on every request (SEC-311)"},
    ]
    incidents = [
        {"id": "INC-2291", "opened_at": clock.iso(yesterday.replace(hour=14, minute=55)), "closed_at": None, "status": "open",
         "severity": "SEV2", "title": "Checkout p95 latency above SLO", "commander": "sam", "service": "checkout",
         "services": ["checkout", "auth", "gateway", "orders", "payments"]},
        {"id": "INC-2250", "opened_at": clock.iso(now - timedelta(days=5)), "closed_at": clock.iso(now - timedelta(days=5) + timedelta(hours=2)),
         "status": "closed", "severity": "SEV3", "title": "Cart add-to-cart timeouts", "commander": "carol", "service": "cart",
         "services": ["cart", "checkout"]},
        {"id": "INC-2204", "opened_at": clock.iso(now - timedelta(days=12)), "closed_at": clock.iso(now - timedelta(days=12) + timedelta(hours=5)),
         "status": "closed", "severity": "SEV2", "title": "Payment processor webhook retries", "commander": "bob", "service": "payments",
         "services": ["payments"]},
    ]
    build_telemetry(out / "telemetry.db", now, deploys, incidents)
    (out / "users.json").write_text(json.dumps(USERS, indent=2), encoding="utf-8")

    world = World.paths_for(out)
    world.save_meta(built_at=clock.iso(now), regression_sha=sha6, regression_pr=482, decoy_pr=479,
                    commits=[sha1, sha2, sha3, sha4, sha5, sha6],
                    deploy_auth_ts=clock.iso(t_deploy_auth), deploy_decoy_ts=clock.iso(t_deploy_inv))
    log = git(repo, "log", "--format=%h %ad %s", "--date=iso-strict", "-n", "3")
    if not quiet:
        print(f"world built at {world.root}")
        print(git(repo, "log", "--oneline", "-n", "6"))
        print(f"REGRESSION_SHA={sha6}")
    assert "(#482)" in log
    return {"world": world, "regression_sha": sha6, "now": now}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the Groundwork demo world")
    ap.add_argument("--out", default=str(Path.cwd() / "demo_world"))
    ap.add_argument("--now", default=None, help="ISO timestamp to use as 'now' (default: real now)")
    a = ap.parse_args()
    build(a.out, clock.parse_iso(a.now) if a.now else None)


if __name__ == "__main__":
    main()
