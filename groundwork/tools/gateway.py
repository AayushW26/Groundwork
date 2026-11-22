"""MCP gateway: how the agent talks to the tool server.

* runs an MCP `Client` inside a background event loop, so synchronous agent code can fan out parallel calls
* transports: in-process (default), stdio subprocess, or streamable HTTP (`GROUNDWORK_MCP_TRANSPORT`)
* TOOL-MANIFEST PINNING: sha256(name + description + input schema) per tool is compared with a lockfile.
  A changed description is how "rug pull" tool poisoning works, so any mismatch refuses to start unless an
  explicit override is given. `groundwork mcp-lock` re-pins after a reviewed change.
* every result is scanned for injected instructions before it can reach a generator
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import threading
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path

from mcp.client.client import Client, StdioServerParameters

from groundwork.config import World
from groundwork.guard.redact import InjectionResult, scan_injection
from groundwork.tools.principal import issue_handle

EXPECTED_PROTOCOL = "2026-07-28"


class ManifestMismatch(RuntimeError):
    pass


class ToolAuthError(RuntimeError):
    pass


def tool_hash(tool) -> str:
    schema = json.dumps(tool.input_schema if hasattr(tool, "input_schema") else tool.inputSchema, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256("\x1f".join([tool.name, tool.description or "", schema]).encode()).hexdigest()


def manifest_of(tools) -> dict[str, str]:
    return {t.name: tool_hash(t) for t in sorted(tools, key=lambda t: t.name)}


def write_lock(path: str | Path, manifest: dict, protocol: str = "") -> None:
    Path(path).write_text(json.dumps({"protocol": protocol, "tools": manifest}, indent=2, sort_keys=True), encoding="utf-8")


def read_lock(path: str | Path) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def diff_manifest(locked: dict[str, str], current: dict[str, str]) -> list[str]:
    out = []
    for name, h in current.items():
        if name not in locked:
            out.append(f"new tool {name!r} (not pinned)")
        elif locked[name] != h:
            out.append(f"tool {name!r} changed: name/description/schema hash differs from the lockfile")
    for name in locked:
        if name not in current:
            out.append(f"pinned tool {name!r} is missing")
    return out


@dataclass
class ToolResult:
    name: str
    data: dict
    ms: float
    injection: InjectionResult = field(default_factory=lambda: InjectionResult(0.0, []))
    args: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return "error" not in self.data


class ToolGateway:
    def __init__(self, world: World, *, transport: str | None = None, lock_file: str | Path | None = None,
                 allow_drift: bool | None = None, auto_pin: bool = True, call_timeout: float = 20.0):
        self.world = world
        self.transport = transport or os.environ.get("GROUNDWORK_MCP_TRANSPORT", "inproc")
        self.lock_file = Path(lock_file or world.lock_file)
        self.allow_drift = bool(int(os.environ.get("GROUNDWORK_ALLOW_MANIFEST_DRIFT", "0"))) if allow_drift is None else allow_drift
        self.auto_pin = auto_pin
        self.call_timeout = call_timeout
        self.protocol: str = ""
        self.manifest: dict[str, str] = {}
        self.tools: list = []
        self.drift: list[str] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stack: AsyncExitStack | None = None
        self._client: Client | None = None
        self._ready = threading.Event()
        self._error: BaseException | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> "ToolGateway":
        if self._thread is not None:
            return self
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="mcp-gateway", daemon=True)
        self._thread.start()
        fut = asyncio.run_coroutine_threadsafe(self._connect(), self._loop)
        try:
            fut.result(timeout=60)
        except BaseException:
            self.close()
            raise
        return self

    def _make_client(self) -> Client:
        if self.transport == "inproc":
            from groundwork.tools.mcp_server import build_server

            return Client(build_server(self.world))
        if self.transport == "stdio":
            env = {**os.environ, "GROUNDWORK_WORLD": str(self.world.root), "GROUNDWORK_SECRET": self.world.secret}
            return Client(StdioServerParameters(command=sys.executable, args=["-m", "groundwork.tools.mcp_server", "--world", str(self.world.root)], env=env))
        if self.transport.startswith("http"):
            return Client(self.transport)
        raise ValueError(f"unknown MCP transport {self.transport!r}")

    async def _connect(self) -> None:
        self._stack = AsyncExitStack()
        client = self._make_client()
        self._client = await self._stack.enter_async_context(client)
        self.protocol = str(self._client.protocol_version)
        listed = await self._client.list_tools()
        self.tools = list(listed.tools)
        self.manifest = manifest_of(self.tools)
        self._verify_manifest()

    def _verify_manifest(self) -> None:
        lock = read_lock(self.lock_file)
        if lock is None:
            if not self.auto_pin:
                raise ManifestMismatch(f"no tool lockfile at {self.lock_file}; run `groundwork mcp-lock`")
            write_lock(self.lock_file, self.manifest, self.protocol)  # trust on first use
            return
        self.drift = diff_manifest(lock["tools"], self.manifest)
        if self.drift and not self.allow_drift:
            raise ManifestMismatch("tool manifest does not match the pinned lockfile: " + "; ".join(self.drift)
                                   + ". Review the change, then run `groundwork mcp-lock` (or set GROUNDWORK_ALLOW_MANIFEST_DRIFT=1).")

    def close(self) -> None:
        if self._loop is None:
            return
        loop = self._loop
        if self._stack is not None:
            try:
                asyncio.run_coroutine_threadsafe(self._stack.aclose(), loop).result(timeout=10)
            except BaseException:  # pragma: no cover - best effort shutdown
                pass
        loop.call_soon_threadsafe(loop.stop)
        if self._thread:
            self._thread.join(timeout=5)
        self._loop = self._thread = self._stack = self._client = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ calls
    async def _call(self, name: str, args: dict) -> dict:
        assert self._client is not None
        res = await self._client.call_tool(name, args)
        sc = getattr(res, "structured_content", None)
        if isinstance(sc, dict):
            return sc.get("result", sc) if set(sc) == {"result"} and isinstance(sc["result"], dict) else sc
        for c in res.content or []:
            if getattr(c, "type", "") == "text":
                try:
                    return json.loads(c.text)
                except ValueError:
                    return {"text": c.text}
        return {}

    def call(self, name: str, args: dict, user_id: str) -> ToolResult:
        if self._loop is None:
            self.start()
        assert self._loop is not None
        handle = issue_handle(self.world.secret, user_id)
        t0 = time.perf_counter()
        fut = asyncio.run_coroutine_threadsafe(self._call(name, {"principal": handle, **args}), self._loop)
        data = fut.result(timeout=self.call_timeout)
        ms = (time.perf_counter() - t0) * 1000.0
        if data.get("code") == "unauthorized":
            raise ToolAuthError(data.get("error", "unauthorized"))
        inj = scan_injection(json.dumps(data, default=str))
        return ToolResult(name, data, ms, inj, dict(args))

    def call_many(self, calls: list[tuple[str, dict]], user_id: str) -> list[ToolResult]:
        """Run independent tool calls concurrently on the gateway loop."""
        if self._loop is None:
            self.start()
        assert self._loop is not None
        handle = issue_handle(self.world.secret, user_id)
        t0 = time.perf_counter()
        futs = [asyncio.run_coroutine_threadsafe(self._call(n, {"principal": handle, **a}), self._loop) for n, a in calls]
        out = []
        for (n, a), f in zip(calls, futs):
            data = f.result(timeout=self.call_timeout)
            if data.get("code") == "unauthorized":
                raise ToolAuthError(data.get("error", "unauthorized"))
            out.append(ToolResult(n, data, (time.perf_counter() - t0) * 1000.0, scan_injection(json.dumps(data, default=str)), dict(a)))
        return out


def pin_tools(world: World, transport: str | None = None) -> dict:
    """Connect, read the live manifest and (re)write the lockfile. Used by `groundwork mcp-lock`."""
    gw = ToolGateway(world, transport=transport, allow_drift=True, auto_pin=True)
    gw.start()
    try:
        write_lock(gw.lock_file, gw.manifest, gw.protocol)
        return {"lockfile": str(gw.lock_file), "tools": gw.manifest, "protocol": gw.protocol}
    finally:
        gw.close()
