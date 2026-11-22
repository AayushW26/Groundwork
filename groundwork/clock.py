"""Injectable clock. Everything that says "yesterday" or "expires in 72 h" reads this.

Resolution order: explicit `freeze()` > GROUNDWORK_NOW env (ISO-8601) > real UTC now.
The eval harness freezes the clock at the demo world's build time so results do not
depend on when the suite runs.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

_frozen: datetime | None = None


def parse_iso(s: str) -> datetime:
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def now() -> datetime:
    if _frozen is not None:
        return _frozen
    env = os.environ.get("GROUNDWORK_NOW")
    if env:
        return parse_iso(env)
    return datetime.now(timezone.utc)


def freeze(dt: datetime | str | None) -> None:
    global _frozen
    if isinstance(dt, str):
        dt = parse_iso(dt)
    _frozen = dt


def floor_hour(dt: datetime) -> datetime:
    return dt.replace(minute=0, second=0, microsecond=0)


def ceil_hour(dt: datetime) -> datetime:
    f = floor_hour(dt)
    return f if f == dt else f + timedelta(hours=1)


def day_start(dt: datetime) -> datetime:
    return dt.replace(hour=0, minute=0, second=0, microsecond=0)
