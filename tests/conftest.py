"""Shared fixtures: one demo world per test session (built relative to the real "now")."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.build_corpus import build  # noqa: E402
from groundwork import clock  # noqa: E402
from groundwork.agent.engine import GroundworkAgent  # noqa: E402
from groundwork.agent.runtime import build_runtime  # noqa: E402
from groundwork.authz.rebac import PolicyEngine  # noqa: E402
from groundwork.config import World  # noqa: E402
from groundwork.index.embeddings import LocalHashEmbedder  # noqa: E402
from groundwork.index.store import Store  # noqa: E402
from groundwork.ingest.ownership import Manifest  # noqa: E402
from groundwork.ingest.pipeline import ingest  # noqa: E402
from groundwork.tools.gateway import pin_tools  # noqa: E402

FLAGSHIP = "Why did checkout latency spike after yesterday's auth deploy, and which downstream services depend on that token validator?"


@pytest.fixture(scope="session")
def world(tmp_path_factory) -> World:
    out = tmp_path_factory.mktemp("world") / "demo_world"
    build(out, quiet=True)
    w = World.load(out)
    store = Store(w.index_db)
    ingest(w.repo, store, LocalHashEmbedder())
    store.close()
    pin_tools(w)
    return w


@pytest.fixture(scope="session")
def store(world) -> Store:
    return Store(world.index_db)


@pytest.fixture(scope="session")
def manifest(world) -> Manifest:
    return Manifest.load(world.repo)


@pytest.fixture(scope="session")
def policy(world, manifest) -> PolicyEngine:
    return PolicyEngine(world, manifest)


@pytest.fixture(scope="session")
def runtime(world):
    rt = build_runtime(world, llm=None, embedder=LocalHashEmbedder())
    yield rt
    rt.close()


@pytest.fixture(scope="session")
def agent(runtime) -> GroundworkAgent:
    return GroundworkAgent(runtime)


@pytest.fixture(autouse=True)
def _unfreeze_clock():
    clock.freeze(None)
    yield
    clock.freeze(None)
