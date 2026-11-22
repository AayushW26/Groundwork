"""Phase 2 (authorization) and Phase 3 (index + retrieval) acceptance checks."""
from __future__ import annotations

import json
from datetime import timedelta

import httpx
import numpy as np
import pytest

from groundwork import clock
from groundwork.authz.rebac import TupleStore
from groundwork.config import TIER_RANK
from groundwork.index.embeddings import LocalHashEmbedder, OpenAIEmbedder, VoyageEmbedder
from groundwork.index.tokenizer import fts_query, query_tokens, split_identifier, stem, tokens
from groundwork.retrieval.entities import EntityIndex
from groundwork.retrieval.rerank import CohereReranker, LocalReranker, VoyageReranker
from groundwork.retrieval.retriever import Retriever

USERS = ["alice", "bob", "carol", "sam", "erin", "dave"]
# (team, tier, service) -> who may read it. Hand-written; NOT derived from the code under test.
MATRIX = {
    ("platform", "public", ""): set(USERS),
    ("auth", "internal", "auth"): {"alice", "bob", "carol", "sam", "erin"},
    ("checkout", "internal", "checkout"): {"alice", "bob", "carol", "sam", "erin"},
    ("payments", "confidential", "payments"): {"bob", "sam"},  # sam via incident break-glass
    ("security", "restricted", "auth"): {"erin"},  # break-glass never reaches `restricted`
    ("sre", "internal", "checkout"): {"alice", "bob", "carol", "sam", "erin"},
}


# ----------------------------------------------------------------------------- phase 2
@pytest.mark.parametrize("resource", list(MATRIX))
def test_acl_matrix(policy, resource):
    team, tier, service = resource
    for u in USERS:
        assert policy.context_for(u).can_read(team, tier, service) == (u in MATRIX[resource]), (u, resource)


def test_break_glass_is_derived_time_boxed_and_capped(policy):
    ctx = policy.context_for("sam")
    g = ctx.grants_view()
    assert {x["service"] for x in g if x["kind"] == "break-glass"} == {"auth", "checkout", "gateway", "orders", "payments"}
    assert all(x["source"] == "INC-2291" for x in g)
    later = policy.context_for("sam", clock.now() + timedelta(days=5))
    assert not later.breakglass and "payments" not in later.visible_services  # the grant disappears 5 days later
    assert policy.context_for("sam", clock.now() + timedelta(hours=30)).breakglass  # still inside the 72 h window (opened yesterday)
    assert not policy.context_for("alice").breakglass  # only the commander is granted


def test_explicit_grant_needs_clearance(policy):
    policy.grant("carol", "payments")
    try:
        ctx = policy.context_for("carol")
        assert not ctx.can_read("payments", "confidential", "payments")  # clearance (internal) still insufficient
        assert ctx.can_read("payments", "internal", "payments")
    finally:
        policy.base._tuples[:] = [t for t in policy.base._tuples if not (t.obj == "service:payments" and t.subject == "user:carol")]


def test_sql_predicate_equals_python_rule_for_every_chunk(store, policy):
    rows = store.conn().execute("select id, team, tier_rank, service from chunks").fetchall()
    assert len(rows) > 50
    for u in USERS + ["sam"]:
        ctx = policy.context_for(u)
        pred, params = ctx.sql_predicate("c")
        sql_ids = {r[0] for r in store.conn().execute(f"select c.id from chunks c where {pred}", params)}
        py_ids = {r["id"] for r in rows if ctx.can_read(r["team"], r["tier_rank"], r["service"])}
        assert sql_ids == py_ids, u
    assert len({policy.context_for(u).fingerprint() for u in USERS}) == 6  # six distinct policies


def test_fingerprint_is_stable_and_policy_scoped(policy):
    assert policy.context_for("alice").fingerprint() == policy.context_for("alice").fingerprint()
    assert policy.context_for("sam").fingerprint() != policy.context_for("sam", clock.now() + timedelta(days=5)).fingerprint()


def test_tuple_store_userset_expansion_and_expiry():
    t = TupleStore()
    now = clock.now()
    t.add("team:a", "member", "user:u1")
    t.add("doc:x", "viewer", "team:a#member")
    t.add("doc:y", "viewer", "user:u1", expires_at=now + timedelta(hours=1))
    assert t.check("doc:x", "viewer", "u1", now) and not t.check("doc:x", "viewer", "u2", now)
    assert t.check("doc:y", "viewer", "u1", now) and not t.check("doc:y", "viewer", "u1", now + timedelta(hours=2))


def test_audit_log_records_decisions(policy):
    ctx = policy.context_for("alice")
    assert ctx.audit_log()[0]["action"] == "context" and ctx.audit_log()[0]["user"] == "alice"


# ----------------------------------------------------------------------------- phase 3: tokenizer & embeddings
def test_tokenizer_keeps_full_identifier_and_splits_subwords():
    t = tokens("TokenValidator.validate charge_endpoint HTTPServer")
    assert "tokenvalidator" in t and "token" in t and "validator" in t
    assert "chargeendpoint" in t and stem("charge") in t and "endpoint" in t
    assert split_identifier("HTTPServer") == ("http", "server")
    assert stem("caches") == stem("cache") == stem("cached") and stem("latencies") == "latency"


def test_synonyms_expand_queries_only():
    assert "slow" in query_tokens("latency", expand=True) and "slow" not in query_tokens("latency")
    assert "slow" not in tokens("latency of the system")  # never applied at index time
    assert fts_query(["a1", "bad token!", "b2"]) == '"a1" OR "b2"'


def test_local_embedder_is_deterministic_normalized_768d():
    e = LocalHashEmbedder()
    a, b = e.embed_documents(["TokenValidator validates tokens", "TokenValidator validates tokens"])
    assert a.shape == (768,) and np.allclose(a, b) and abs(np.linalg.norm(a) - 1) < 1e-5
    close = float(e.embed_query("token validator") @ e.embed_documents(["class TokenValidator"])[0])
    far = float(e.embed_query("token validator") @ e.embed_documents(["shopping cart total price"])[0])
    assert close > far + 0.1  # identifier n-grams bridge `token validator` and `TokenValidator`


def test_managed_embedders_request_shape():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen[str(req.url)] = (json.loads(req.content), req.headers["authorization"])
        n = len(json.loads(req.content)["input"])
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0, 0.0, 0.0, 0.0]} for i in range(n)]})

    c = httpx.Client(transport=httpx.MockTransport(handler))
    v = VoyageEmbedder(api_key="k", client=c, dim=4)
    assert v.embed_documents(["a", "b"]).shape == (2, 4) and v.name.startswith("voyage:voyage-code-4")
    body, auth = seen["https://api.voyageai.com/v1/embeddings"]
    assert body["model"] == "voyage-code-4" and body["input_type"] == "document" and auth == "Bearer k"
    v.embed_query("q")
    assert seen["https://api.voyageai.com/v1/embeddings"][0]["input_type"] == "query"
    o = OpenAIEmbedder(api_key="k", client=c, dim=4)
    o.embed_documents(["a"])
    assert seen["https://api.openai.com/v1/embeddings"][0]["model"] == "text-embedding-3-large"


# ----------------------------------------------------------------------------- phase 3: retrieval
def test_acl_applied_in_every_channel(store, policy):
    r = Retriever(store, LocalHashEmbedder())
    q = "fraud review threshold ruleset postmortem signing key token validator"
    for u in USERS:
        ctx = policy.context_for(u)
        for channels in (("bm25",), ("dense",), ("bm25", "dense", "graph")):
            res = r.search(q, ctx, use_graph=True, channels=channels, rerank=False, k=50)
            assert res.violations == 0
            for c in res.candidates:
                assert ctx.can_read(c.chunk["team"], c.chunk["tier_rank"], c.chunk["service"]), (u, channels, c.id)
    alice = r.search(q, policy.context_for("alice"), use_graph=True, k=50)
    assert not any("payments" in c.chunk["path"] or "security" in c.chunk["path"] for c in alice.candidates)


def test_dense_acl_mask_is_cached_per_policy_and_version(store, policy):
    ctx = policy.context_for("alice")
    m1 = store.acl_mask(ctx)
    assert store.acl_mask(ctx) is m1
    assert store.acl_mask(policy.context_for("bob")) is not m1


def test_entity_linking_split_identifier_bare_name_and_pr(store, policy):
    idx = EntityIndex(store)
    ctx = policy.context_for("sam")
    names = {(e.name, e.via) for e in idx.link("which services depend on the token validator and on PR #482?", ctx)}
    assert ("TokenValidator", "split") in names and any(n == "PR #482" or n.startswith("PR") or n == "pr:482" for n, _ in names) or \
        any(e.node_id == "pr:482" for e in idx.link("PR #482", ctx))
    assert any(e.node_id.endswith("::charge_endpoint") and e.via == "exact" for e in idx.link("who calls charge_endpoint", ctx))
    assert any(e.via == "bare" and e.name == "TokenValidator.validate" for e in idx.link("how does validate work", ctx))
    assert not any(e.node_id.endswith("::charge_endpoint") for e in idx.link("who calls charge_endpoint", policy.context_for("alice")))
    assert not any(e.name == "VALIDATOR" for e in idx.link("token validator", ctx))  # no case-folded false positive


def test_rrf_fusion_constant_and_channel_ranks(store, policy):
    res = Retriever(store, LocalHashEmbedder()).search("TokenValidator.validate", policy.context_for("alice"), use_graph=True, rerank=False)
    top = res.candidates[0]
    assert set(top.channels) == {"bm25", "dense", "graph"}
    assert top.rrf == pytest.approx(sum(1.0 / (60 + r) for r, _ in top.channels.values()))


def test_local_reranker_scores_are_calibrated_0_to_1(store, policy):
    r = Retriever(store, LocalHashEmbedder())
    ctx = policy.context_for("alice")
    good = r.search("What is the checkout p95 SLO?", ctx)
    bad = r.search("How is Kafka configured for the orders service?", ctx)
    assert all(0.0 <= c.rerank <= 1.0 for c in good.candidates)
    assert good.candidates[0].rerank >= 0.52 > bad.candidates[0].rerank


def test_managed_rerankers_share_the_interface(store, policy):
    ctx = policy.context_for("alice")
    res = Retriever(store, LocalHashEmbedder()).search("token validator", ctx, rerank=False)
    cands = res.candidates[:3]

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert body["query"] == "token validator" and len(body["documents"]) == 3
        key = "data" if "voyage" in str(req.url) else "results"
        return httpx.Response(200, json={key: [{"index": 2, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.5}, {"index": 1, "relevance_score": 0.1}]})

    c = httpx.Client(transport=httpx.MockTransport(handler))
    for cls in (VoyageReranker, CohereReranker):
        out = cls(api_key="k", client=c).rerank("token validator", list(cands))
        assert out[0].id == cands[2].id and out[0].rerank == 0.9
    assert isinstance(Retriever(store, LocalHashEmbedder()).reranker, LocalReranker)


def test_pack_respects_budget_and_reserves_doc_slots(store, policy):
    r = Retriever(store, LocalHashEmbedder())
    res = r.search("token validator latency budget cache", policy.context_for("alice"), use_graph=True)
    packed = r.pack(res, budget_tokens=900, doc_slots=2, floor=0.2)
    assert sum(len(c.chunk["text"][:1600]) // 4 + 20 for c in packed) <= 900 + 450  # one oversize allowance
    assert sum(1 for c in packed if c.chunk["is_doc"]) >= 1


def test_retrieval_is_fast_on_the_demo_corpus(store, policy):
    import time
    r = Retriever(store, LocalHashEmbedder())
    ctx = policy.context_for("alice")
    r.search("warm up", ctx)
    t = []
    for q in ("checkout slo", "TokenValidator.validate", "who calls validate", "rollback runbook"):
        t0 = time.perf_counter()
        r.search(q, ctx, use_graph=True)
        t.append((time.perf_counter() - t0) * 1000)
    assert max(t) < 50
    assert TIER_RANK["restricted"] == 3
