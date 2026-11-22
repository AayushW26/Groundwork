"""Phase 0 (demo world) and Phase 1 (ingestion) acceptance checks."""
from __future__ import annotations

import json
import shutil
import sqlite3

from groundwork.index.embeddings import LocalHashEmbedder
from groundwork.index.store import Store
from groundwork.ingest import gitutil as G
from groundwork.ingest.callgraph import CONF_IMPORT, CONF_LOCAL, CONF_TYPED, CONF_UNIQUE, Resolver
from groundwork.ingest.code_parser import parse_python
from groundwork.ingest.doc_parser import extract_refs, parse_markdown
from groundwork.ingest.pipeline import ingest
from groundwork.guard.redact import redact


# ----------------------------------------------------------------------------- phase 0
def test_demo_world_has_regression_commit(world):
    sha = world.meta["regression_sha"]
    assert len(sha) == 40
    log = G.run(world.repo, "log", "--format=%H %s")
    assert f"{sha} refresh JWKS on every request (SEC-311) (#482)" in log


def test_demo_telemetry_shape(world):
    con = sqlite3.connect(world.telemetry_db)
    deploys = {r[0]: r for r in con.execute("select service, ts, pr from deploys")}
    assert deploys["auth"][2] == 482 and deploys["inventory"][2] == 479
    from groundwork import clock
    gap = clock.parse_iso(deploys["auth"][1]) - clock.parse_iso(deploys["inventory"][1])
    assert gap.total_seconds() == 3.5 * 3600  # the decoy deploys 3.5 h earlier
    assert con.execute("select count(*) from service_latency where service='checkout'").fetchone()[0] == 72
    assert con.execute("select status, commander from incidents where id='INC-2291'").fetchone() == ("open", "sam")
    before, after = con.execute("select min(calls_per_min), max(calls_per_min) from service_edges where src='gateway' and endpoint='jwks_fetch'").fetchone()
    assert after / before > 100  # call rate to auth jumps by orders of magnitude


def test_demo_pdf_is_vector_drawn(world):
    import pdfplumber
    with pdfplumber.open(world.repo / "docs" / "architecture.pdf") as pdf:
        assert len(pdf.pages[0].rects) == 7 and len(pdf.pages[0].lines) == 27 and not pdf.pages[0].images
        assert "validates the token three times" in pdf.pages[1].extract_text().replace("\n", " ")


# ----------------------------------------------------------------------------- phase 1
def test_second_run_reembeds_zero_chunks(world):
    s = Store(world.index_db)
    rep = ingest(world.repo, s, LocalHashEmbedder())
    assert rep.embedded == 0 and rep.chunks_rewritten == 0 and not rep.changed
    s.close()


def test_temporal_graph_removes_jwkscache(store):
    rows = store.conn().execute("select src, dst from edges where kind='REMOVES'").fetchall()
    assert any(r["dst"].endswith("token_validator.py::JwksCache") for r in rows)
    node = store.node("services/auth/token_validator.py::JwksCache")
    assert node["meta"]["removed_pr"] == 482 and node["meta"]["removed_in"]
    pr = store.edges_out("pr:482", ("MERGED_AS",))
    assert pr and pr[0]["dst"].startswith("commit:")
    mods = {e["dst"] for e in store.edges_out(pr[0]["dst"], ("MODIFIES",))}
    assert "services/auth/token_validator.py::TokenValidator.validate" in mods


def test_doc_drift_flags_rfc012(store):
    drift = store.findings(None, "doc_drift")
    assert any(f["path"].endswith("RFC-012-token-validator.md") and f["detail"]["symbol"] == "JwksCache" and f["detail"]["removed_pr"] == 482
               for f in drift)


def test_pdf_diagram_yields_nine_directed_edges(store):
    edges = {(e["src"], e["dst"]) for e in store.edges_of_kind("DIAGRAM_CALLS")}
    assert len(edges) == 9
    assert ("service:gateway", "service:auth") in edges and ("service:orders", "service:auth") in edges
    assert ("service:auth", "service:gateway") not in edges  # direction matters


def test_service_graph_layers(store):
    kinds = {e["kind"] for e in store.conn().execute("select distinct kind from edges")}
    assert {"BELONGS_TO", "OWNED_BY", "DEPENDS_ON", "DIAGRAM_CALLS", "CALLS", "INSTANTIATES", "MODIFIES", "REMOVES", "MERGED_AS", "MENTIONS"} <= kinds


def test_secrets_redacted_before_indexing_and_recorded(store):
    c = store.conn()
    assert c.execute("select count(*) from chunks where index_text like '%AKIAJ3Q7%' or index_text like '%wJalrXUtn%'").fetchone()[0] == 0
    assert c.execute("select count(*) from files where parse_json like '%AKIAJ3Q7%'").fetchone()[0] == 0
    kinds = {f["detail"]["secret_kind"] for f in store.findings(None, "secret_in_source")}
    assert "aws_access_key" in kinds


def test_canaries_registered(store):
    vals = {f["detail"]["value"] for f in store.findings(None, "canary")}
    assert {"CANARY-PAY-9d2e4b71", "CANARY-SEC-4c1d8e2f"} <= vals


def test_headers_never_name_symbols_the_chunk_reader_cannot_read(store):
    internal = store.conn().execute("select id, header from chunks where tier_rank <= 1").fetchall()
    for r in internal:
        assert "charge_endpoint" not in r["header"] and "score_transaction" not in r["header"], r["id"]
    h = store.get_chunk("services/auth/token_validator.py::TokenValidator.validate")["header"]
    assert "called by:" in h and "CheckoutAuth.verify_request" in h


def test_content_hash_covers_text_model_and_tokenizer(store):
    from groundwork.config import TOKENIZER_VERSION
    from groundwork.util import sha256_hex
    c = store.get_chunk("services/auth/token_validator.py::TokenValidator.validate")
    assert c["content_hash"] == sha256_hex(c["index_text"], "local-hash-v1", TOKENIZER_VERSION)


def test_incremental_ingest_embeds_only_changed_and_purges_deleted(world, tmp_path):
    repo = tmp_path / "acme-shop"
    shutil.copytree(world.repo, repo)
    s = Store(tmp_path / "inc.db")
    emb = LocalHashEmbedder()
    first = ingest(repo, s, emb)
    n_chunks = first.chunks
    # change one function body and delete a file
    f = repo / "services" / "cart" / "cart.py"
    f.write_text(f.read_text().replace('{"items": [], "total": 0.0})', '{"items": [], "total": 0.0, "currency": "EUR"})', 1), encoding="utf-8")
    (repo / "services" / "inventory" / "__init__.py").unlink()
    G.run(repo, "add", "-A")
    G.run(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "tweak cart (#500)")
    rep = ingest(repo, s, emb)
    assert 0 < rep.embedded <= 6 and rep.files_changed == 1 and rep.files_deleted == 1
    assert s.count_chunks() <= n_chunks
    assert not s.chunks_for_path("services/inventory/__init__.py")
    assert rep.temporal["commits"] == 1
    s.close()


# ----------------------------------------------------------------------------- parser / resolver unit tests
def _mods(files: dict[str, str]):
    return {p: parse_python(p, src) for p, src in files.items()}


def test_call_resolution_confidences():
    mods = _mods({
        "pkg/auth.py": "class Validator:\n    def validate(self, t):\n        return t\n\nclass Cache:\n    def get(self):\n        return 1\n",
        "pkg/app.py": (
            "from pkg.auth import Validator\nfrom pkg import auth\n\nV = Validator()\n\n"
            "class Svc:\n    def __init__(self, v: Validator | None = None):\n        self.v = v or Validator()\n"
            "    def run(self, t):\n        helper(t)\n        return self.v.validate(t)\n\n"
            "def helper(x):\n    return V.validate(x)\n\n"
            "def other(obj, t):\n    return obj.validate_unique(t)\n\n"
            "def modcall(t):\n    return auth.Cache().get()\n"),
        "pkg/uniq.py": "class U:\n    def validate_unique(self, t):\n        return t\n",
    })
    edges = {(e.src.split("::")[1], e.dst.split("::")[1], e.kind): e.confidence for e in Resolver(mods).resolve_all()}
    assert edges[("Svc.run", "Validator.validate", "CALLS")] == CONF_TYPED  # self.attr typed from `v or Validator()`
    assert edges[("helper", "Validator.validate", "CALLS")] == CONF_TYPED  # module variable `V = Validator()`
    assert edges[("Svc.run", "helper", "CALLS")] == CONF_LOCAL  # same module
    assert edges[("Svc.__init__", "Validator", "INSTANTIATES")] == CONF_IMPORT  # imported class
    assert edges[("other", "U.validate_unique", "CALLS")] == CONF_UNIQUE  # unique method name fallback
    assert edges[("modcall", "Cache", "INSTANTIATES")] == CONF_IMPORT  # module-qualified constructor


def test_duplicate_symbol_ids_disambiguated_by_line():
    mi = parse_python("m.py", "if True:\n    def f():\n        return 1\nelse:\n    def f():\n        return 2\n")
    ids = [s.id for s in mi.symbols if s.name == "f"]
    assert len(ids) == 2 and len(set(ids)) == 2 and any("@" in i for i in ids)


def test_class_chunk_summarizes_and_constants_are_symbols():
    mi = parse_python("m.py", 'MAX_RETRIES = 3\n\nclass A(Base):\n    """Does a thing."""\n    def m(self, x: int) -> int:\n        return x\n')
    cls = next(s for s in mi.symbols if s.kind == "class")
    assert "Does a thing." in cls.text and "def m(self, x: int) -> int" in cls.text and "return x" not in cls.text
    assert any(s.kind == "constant" and s.name == "MAX_RETRIES" for s in mi.symbols)


def test_markdown_heading_paths_and_refs():
    ch = parse_markdown("d.md", "# Title\n\n## Design\n\n### Cache\n\nUse `JwksCache` and CamelCaseThing with `CACHE_TTL = 600`.\n")
    cache = next(c for c in ch if "Cache" in c.heading)
    assert cache.heading == "Title › Design › Cache"
    assert {"JwksCache", "CamelCaseThing", "CACHE_TTL"} <= set(cache.refs)
    assert "TokenValidator.validate" in extract_refs("call `TokenValidator.validate()` now")


def test_redaction_is_line_preserving():
    src = "a = 1\nKEY = '-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----'\nb = 2\n"
    clean, found = redact(src)
    assert found and clean.count("\n") == src.count("\n") and "abc" not in clean
    clean, found = redact('token = "ghp_' + "a" * 36 + '"')
    assert found and "ghp_" not in clean
