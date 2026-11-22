"""Groundwork MCP tool server (spec 2026-07-28, stateless core; Python SDK 2.x `MCPServer`).

Ten read-only tools. Each takes a signed `principal` handle first; the server verifies it and re-derives
the caller's AccessContext itself. Nothing the client says about permissions is trusted, and every
string in every result passes through secret redaction.

    python -m groundwork.tools.mcp_server --world demo_world                 # stdio
    python -m groundwork.tools.mcp_server --world demo_world --http :8765    # streamable HTTP
"""
from __future__ import annotations

import argparse
import threading
from typing import Any

import anyio
from mcp.server.mcpserver import MCPServer

from groundwork import clock
from groundwork.authz.rebac import AccessContext, PolicyEngine
from groundwork.config import World
from groundwork.guard.redact import redact
from groundwork.index.store import Store
from groundwork.ingest.ownership import Manifest
from groundwork.tools.gitops import GitOps
from groundwork.tools.impact import graph_impact as compute_impact
from groundwork.tools.principal import InvalidPrincipal, verify_handle
from groundwork.tools.telemetry import SqlGuardError, Telemetry

INSTRUCTIONS = (
    "Groundwork read-only tools over an engineering org's telemetry, git history and code graph. "
    "Pass the signed `principal` handle you were issued with every call. Results are filtered to what that "
    "principal may read; `withheld: true` means something was cut off by permissions."
)


def redact_tree(o: Any) -> Any:
    if isinstance(o, str):
        return redact(o)[0]
    if isinstance(o, list):
        return [redact_tree(x) for x in o]
    if isinstance(o, dict):
        return {k: redact_tree(v) for k, v in o.items()}
    return o


class ToolRuntime:
    """Shared server-side state: store, manifest, policy engine."""

    def __init__(self, world: World):
        self.world = world
        self.store = Store(world.index_db)
        self.manifest = Manifest.load(world.repo)
        self.policy = PolicyEngine(world, self.manifest)
        self._lock = threading.Lock()

    def principal_ctx(self, handle: str) -> AccessContext:
        payload = verify_handle(self.world.secret, handle)
        return self.policy.context_for(payload["sub"], clock.now())

    def run(self, handle: str, fn) -> dict:
        try:
            ctx = self.principal_ctx(handle)
        except InvalidPrincipal as e:
            return {"error": str(e), "code": "unauthorized"}
        except KeyError as e:
            return {"error": str(e), "code": "unauthorized"}
        try:
            out = fn(ctx)
        except SqlGuardError as e:
            return {"error": str(e), "code": "rejected"}
        except Exception as e:  # keep the protocol healthy; surface a typed error to the agent
            return {"error": f"{type(e).__name__}: {e}", "code": "internal"}
        out = redact_tree(out)
        out.setdefault("principal", ctx.user.id)
        return out


def build_server(world: World, name: str = "groundwork-tools") -> MCPServer:
    rt = ToolRuntime(world)
    server = MCPServer(name, instructions=INSTRUCTIONS, version="1.0.0")

    async def offload(handle: str, fn) -> dict:
        return await anyio.to_thread.run_sync(lambda: rt.run(handle, fn))

    @server.tool()
    async def telemetry_query(principal: str, sql: str) -> dict:
        """Run ONE read-only SELECT against telemetry tables (service_latency, deploys, incidents, service_edges).
        Every table has a `service` column; rows are filtered to the services the principal may read.
        Columns: service_latency(ts, service, p50_ms, p95_ms, p99_ms, error_rate, rps); deploys(id, ts, service,
        version, pr, sha, author, summary); incidents(id, opened_at, closed_at, status, severity, title, commander,
        service); service_edges(ts, service, src, dst, endpoint, calls_per_min). Max 500 rows."""
        return await offload(principal, lambda c: Telemetry(world.telemetry_db, c).query(sql))

    @server.tool()
    async def latency_compare(principal: str, service: str, at: str, window_hours: int = 6, metric: str = "p95_ms") -> dict:
        """Average of a latency metric for a service in the N hourly buckets before vs after a timestamp (ISO-8601 UTC).
        The bucket containing `at` is excluded from both sides. Returns before_avg, after_avg, delta, delta_pct."""
        return await offload(principal, lambda c: Telemetry(world.telemetry_db, c).latency_compare(service, at, window_hours, metric))

    @server.tool()
    async def latency_series(principal: str, service: str, since: str | None = None, until: str | None = None,
                             metric: str = "p95_ms") -> dict:
        """Hourly time series of a latency metric (p50_ms, p95_ms, p99_ms, error_rate, rps) for one service, default last 72 h."""
        return await offload(principal, lambda c: Telemetry(world.telemetry_db, c).latency_series(service, since, until, metric))

    @server.tool()
    async def dependency_calls(principal: str, target: str, at: str, window_hours: int = 6, endpoint: str | None = None) -> dict:
        """Calls per minute INTO a target service from each caller, averaged before vs after a timestamp, with the ratio."""
        return await offload(principal, lambda c: Telemetry(world.telemetry_db, c).dependency_calls(target, at, window_hours, endpoint))

    @server.tool()
    async def recent_deploys(principal: str, since_hours: float | None = None, since_iso: str | None = None,
                             service: str | None = None, until_iso: str | None = None) -> dict:
        """List deploys since N hours ago or since an ISO timestamp (optionally one service, optionally until a time)."""
        return await offload(principal, lambda c: Telemetry(world.telemetry_db, c).recent_deploys(since_hours, since_iso, service, until_iso))

    @server.tool()
    async def list_incidents(principal: str, status: str | None = None, since_hours: float | None = None) -> dict:
        """List incidents, optionally filtered by status (open|closed) and recency."""
        return await offload(principal, lambda c: Telemetry(world.telemetry_db, c).list_incidents(status, since_hours))

    @server.tool()
    async def git_log(principal: str, n: int = 20, path: str | None = None, since_iso: str | None = None) -> dict:
        """Recent commits (newest first) with PR numbers and the files you may read; commits touching only unreadable files are withheld."""
        return await offload(principal, lambda c: GitOps(world.repo, rt.store, rt.manifest, c).git_log(n, path, since_iso))

    @server.tool()
    async def git_show(principal: str, ref: str) -> dict:
        """Show one commit by sha or by PR reference like `PR#482`: message, changed line ranges, changed/removed symbols and diffs.
        Hunks of files the principal may not read are withheld."""
        return await offload(principal, lambda c: GitOps(world.repo, rt.store, rt.manifest, c).git_show(ref))

    @server.tool()
    async def code_grep(principal: str, pattern: str, path_glob: str | None = None, max_results: int = 40, fixed: bool = False) -> dict:
        """Case-insensitive grep over the LIVE HEAD of the repository (not the index); unreadable files are skipped and counted."""
        return await offload(principal, lambda c: GitOps(world.repo, rt.store, rt.manifest, c).code_grep(pattern, path_glob, max_results, fixed))

    @server.tool()
    async def graph_impact(principal: str, target: str, depth: int = 4) -> dict:
        """Blast radius of a change: reverse call-graph BFS (CALLS + INSTANTIATES) from the symbols changed by `PR#n`, a commit sha,
        a symbol name or `service:<name>`. Aggregated by service with the best call path (file:line), diagram corroboration,
        independent services and a `withheld` flag. Stops at nodes the principal cannot read."""
        return await offload(principal, lambda c: compute_impact(rt.store, rt.manifest, c, target, depth))

    return server


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="groundwork-mcp")
    ap.add_argument("--world", default=None)
    ap.add_argument("--http", default=None, help="serve streamable HTTP at host:port (e.g. :8765) instead of stdio")
    a = ap.parse_args(argv)
    world = World.load(a.world)
    server = build_server(world)
    if a.http:
        host, _, port = a.http.rpartition(":")
        server.run("streamable-http", host=host or "127.0.0.1", port=int(port))
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
