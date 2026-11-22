"""Shared singletons for one Groundwork deployment."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

from groundwork.authz.rebac import PolicyEngine
from groundwork.cache.answer_cache import AnswerCache, make_cache
from groundwork.config import World
from groundwork.index.embeddings import Embedder, get_embedder
from groundwork.index.store import Store
from groundwork.ingest.ownership import Manifest
from groundwork.retrieval.retriever import Retriever
from groundwork.tools.gateway import ToolGateway


@dataclass
class Runtime:
    world: World
    store: Store
    manifest: Manifest
    policy: PolicyEngine
    gateway: ToolGateway
    retriever: Retriever
    cache: AnswerCache
    embedder: Embedder
    llm: object | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def close(self) -> None:
        try:
            self.gateway.close()
        finally:
            self.store.close()


def build_runtime(world: World | None = None, *, transport: str | None = None, cache: AnswerCache | None = None,
                  embedder: Embedder | None = None, llm="auto", start_gateway: bool = True) -> Runtime:
    world = world or World.load()
    embedder = embedder or get_embedder()
    store = Store(world.index_db)
    manifest = Manifest.load(world.repo)
    policy = PolicyEngine(world, manifest)
    gw = ToolGateway(world, transport=transport)
    if start_gateway:
        gw.start()
    from groundwork.agent.llm import get_llm

    return Runtime(world=world, store=store, manifest=manifest, policy=policy, gateway=gw,
                   retriever=Retriever(store, embedder), cache=cache if cache is not None else make_cache(world),
                   embedder=embedder, llm=get_llm() if llm == "auto" else llm)
