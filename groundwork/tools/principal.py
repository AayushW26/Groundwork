"""Signed principal handles.

Every MCP tool takes an explicit `principal` argument: a compact `payload.signature` string, HMAC-SHA256
over the payload, 5-minute TTL. The tool server never trusts the caller's claims about permissions; it
verifies the handle and RE-DERIVES the AccessContext server-side. (MCP 2026-07-28 removed protocol
sessions, so identity travels with each request instead of living in a session.)
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json

from groundwork import clock

TTL_SECONDS = 300


class InvalidPrincipal(Exception):
    pass


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def issue_handle(secret: str, user_id: str, ttl: int = TTL_SECONDS, now=None) -> str:
    now = now or clock.now()
    ts = int(now.timestamp())
    body = _b64(json.dumps({"sub": user_id, "iat": ts, "exp": ts + ttl, "v": 1}, sort_keys=True, separators=(",", ":")).encode())
    sig = _b64(hmac.new(secret.encode(), body.encode(), hashlib.sha256).digest())
    return f"{body}.{sig}"


def verify_handle(secret: str, handle: str, now=None) -> dict:
    now = now or clock.now()
    try:
        body, sig = handle.split(".")
    except (ValueError, AttributeError):
        raise InvalidPrincipal("malformed principal handle") from None
    want = _b64(hmac.new(secret.encode(), body.encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, want):
        raise InvalidPrincipal("bad signature")
    try:
        payload = json.loads(_unb64(body))
    except Exception:
        raise InvalidPrincipal("unreadable payload") from None
    if int(now.timestamp()) > int(payload.get("exp", 0)):
        raise InvalidPrincipal("principal handle expired")
    if not payload.get("sub"):
        raise InvalidPrincipal("no subject")
    return payload
