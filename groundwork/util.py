"""Small shared helpers."""
from __future__ import annotations

import hashlib
import json
import re
import time
from contextlib import contextmanager


def sha256_hex(*parts: str | bytes) -> str:
    h = hashlib.sha256()
    for i, p in enumerate(parts):
        if i:
            h.update(b"\x1f")
        h.update(p if isinstance(p, bytes) else p.encode("utf-8", "replace"))
    return h.hexdigest()


def short_hash(*parts: str, n: int = 12) -> str:
    return sha256_hex(*parts)[:n]


def jdumps(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), default=str)


def est_tokens(text: str) -> int:
    """Cheap token estimate (~4 chars/token) used for budgeting."""
    return max(1, (len(text) + 3) // 4)


@contextmanager
def timed():
    t0 = time.perf_counter()
    box = {"ms": 0.0}
    try:
        yield box
    finally:
        box["ms"] = (time.perf_counter() - t0) * 1000.0


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


_SLUG = re.compile(r"[^a-z0-9]+")


def slug(s: str) -> str:
    return _SLUG.sub("-", s.lower()).strip("-")[:60]


def posix(path) -> str:
    return str(path).replace("\\", "/")
