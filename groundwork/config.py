"""Paths, constants and the `World` descriptor (where the repo, telemetry and index live)."""
from __future__ import annotations

import json
import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

TIERS = ["public", "internal", "confidential", "restricted"]
TIER_RANK = {t: i for i, t in enumerate(TIERS)}

SERVICES = ["gateway", "auth", "checkout", "cart", "orders", "inventory", "payments"]

EMBED_DIM = 768
TOKENIZER_VERSION = "tok-3"
RRF_K = 60
BREAK_GLASS_HOURS = 72
CACHE_TTL_LIVE_S = 300

TELEMETRY_TABLES = ("service_latency", "deploys", "incidents", "service_edges")


def project_root() -> Path:
    here = Path(__file__).resolve().parent.parent
    return here


def default_world_dir() -> Path:
    env = os.environ.get("GROUNDWORK_WORLD")
    if env:
        return Path(env).resolve()
    return (Path.cwd() / "demo_world").resolve()


@dataclass
class World:
    """Everything one Groundwork deployment needs, rooted in one directory."""

    root: Path
    repo: Path
    telemetry_db: Path
    users_json: Path
    index_db: Path
    lock_file: Path
    cache_db: Path
    built_at: str = ""
    secret: str = ""
    meta: dict = field(default_factory=dict)

    @staticmethod
    def paths_for(root: Path) -> "World":
        root = Path(root).resolve()
        return World(
            root=root,
            repo=root / "acme-shop",
            telemetry_db=root / "telemetry.db",
            users_json=root / "users.json",
            index_db=root / "groundwork.db",
            lock_file=root / "tools.lock.json",
            cache_db=root / "answer_cache.db",
        )

    @classmethod
    def load(cls, root: str | Path | None = None) -> "World":
        root = Path(root).resolve() if root else default_world_dir()
        w = cls.paths_for(root)
        meta_path = root / "world.json"
        if meta_path.exists():
            w.meta = json.loads(meta_path.read_text(encoding="utf-8"))
            w.built_at = w.meta.get("built_at", "")
            w.secret = w.meta.get("secret", "")
        env_secret = os.environ.get("GROUNDWORK_SECRET")
        if env_secret:
            w.secret = env_secret
        if not w.secret:
            w.secret = "groundwork-dev-secret"
        env_db = os.environ.get("GROUNDWORK_DB")
        if env_db:
            w.index_db = Path(env_db)
        return w

    def save_meta(self, **extra) -> None:
        self.meta.update(extra)
        self.meta.setdefault("secret", secrets.token_hex(16))
        self.secret = self.meta["secret"]
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "world.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")
