"""FastAPI service + the single-file web console.

    GET  /                  the console
    GET  /api/health        liveness + index/runtime facts
    GET  /api/users         demo identities (replace with OIDC in production)
    POST /api/ask           {question, user, use_cache?}  -> cited, verified, permission-scoped answer
    POST /api/ingest        HMAC-verified webhook (X-Hub-Signature-256) that re-indexes the repo incrementally
    GET  /api/findings      doc drift / secrets findings visible to the user
    GET  /api/impact        graph_impact through the MCP gateway for a target (PR#482, symbol, service:x)

Identity: the demo trusts the `user` field. In production put an OIDC/JWT verifier in `identify()`; everything
downstream (ReBAC, signed principal handles, the SQL guard) already treats identity as an explicit input.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from groundwork import clock
from groundwork.agent.engine import GroundworkAgent
from groundwork.agent.runtime import Runtime, build_runtime
from groundwork.config import World
from groundwork.ingest.pipeline import ingest as run_ingest

CONSOLE = Path(__file__).with_name("console.html")
VERSION = "1.0.0"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    user: str = Field(min_length=1, max_length=64)
    use_cache: bool = True


def verify_signature(secret: str, body: bytes, header: str | None) -> bool:
    if not secret or not header or not header.startswith("sha256="):
        return False
    want = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(header, want)


def create_app(world: World | None = None, runtime: Runtime | None = None) -> FastAPI:
    state: dict = {}
    ingest_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        rt = runtime or build_runtime(world or World.load())
        state["rt"], state["agent"] = rt, GroundworkAgent(rt)
        yield
        if runtime is None:
            rt.close()

    app = FastAPI(title="Groundwork", version=VERSION, lifespan=lifespan)

    def rt() -> Runtime:
        return state["rt"]

    def identify(user: str | None):
        """Demo identity. Swap for an OIDC verifier; must return a user id known to the policy engine."""
        if not user or user not in rt().policy.users:
            raise HTTPException(status_code=401, detail="unknown user")
        return user

    @app.get("/", response_class=HTMLResponse)
    def console() -> str:
        return CONSOLE.read_text(encoding="utf-8")

    @app.get("/api/health")
    def health() -> dict:
        r = rt()
        st = r.store.stats()
        built = r.world.built_at
        age_h = None
        if built:
            age_h = round((clock.now() - clock.parse_iso(built)).total_seconds() / 3600.0, 1)
        return {"status": "ok", "version": VERSION, "corpus_version": st["version"], "chunks": st["chunks"], "nodes": st["nodes"],
                "edges": st["edges"], "findings": st["findings"], "embedder": r.embedder.name, "reranker": r.retriever.reranker.name,
                "llm": getattr(r.llm, "model", None), "mcp_protocol": r.gateway.protocol, "mcp_transport": r.gateway.transport,
                "mcp_tools": sorted(r.gateway.manifest), "cache": dict(r.cache.stats), "world_built_at": built, "world_age_hours": age_h,
                "stale_world": bool(age_h is not None and age_h > 24)}

    @app.get("/api/users")
    def users() -> list[dict]:
        out = []
        for u in rt().policy.list_users():
            ctx = rt().policy.context_for(u.id)
            out.append({"id": u.id, "name": u.name, "teams": list(u.teams), "clearance": u.clearance, "roles": list(u.roles),
                        "employee": u.employee, "grants": ctx.grants_view(), "visible_services": ctx.visible_services})
        return out

    @app.post("/api/ask")
    async def ask(req: AskRequest) -> dict:
        user = identify(req.user)
        return await run_in_threadpool(lambda: state["agent"].ask(req.question, user, use_cache=req.use_cache))

    @app.get("/api/findings")
    def findings(user: str = Query(...), kind: str | None = None) -> dict:
        ctx = rt().policy.context_for(identify(user))
        rows = rt().store.findings(ctx, kind)
        return {"user": user, "count": len(rows), "findings": rows}

    @app.get("/api/impact")
    async def impact(target: str = Query(..., min_length=2, max_length=200), user: str = Query(...), depth: int = 4) -> dict:
        user = identify(user)
        res = await run_in_threadpool(lambda: rt().gateway.call("graph_impact", {"target": target, "depth": depth}, user))
        return res.data

    @app.post("/api/ingest")
    async def ingest_webhook(request: Request, x_hub_signature_256: str | None = Header(default=None)) -> dict:
        secret = os.environ.get("GROUNDWORK_WEBHOOK_SECRET", "")
        body = await request.body()
        if not secret and os.environ.get("GROUNDWORK_ALLOW_UNSIGNED_WEBHOOK") != "1":
            raise HTTPException(status_code=503, detail="webhook secret not configured (set GROUNDWORK_WEBHOOK_SECRET)")
        if secret and not verify_signature(secret, body, x_hub_signature_256):
            raise HTTPException(status_code=401, detail="bad signature")

        def work():
            with ingest_lock:
                r = rt()
                rep = run_ingest(r.world.repo, r.store, r.embedder)
                return rep.as_dict()

        return {"status": "ok", "report": await run_in_threadpool(work)}

    return app
