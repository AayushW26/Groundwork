"""Phase 1 ingestion pipeline: incremental, idempotent, hash-addressed.

    files (keyed by git blob hash) -> parse -> resolve call graph -> chunk with graph-contextual headers
    -> content_hash = sha256(index_text | embed_model | tokenizer_version) -> embed ONLY changed hashes
    -> purge deleted files / stale chunks -> temporal graph -> service graph -> findings -> df stats

Secrets are redacted BEFORE parsing, so neither the index nor the stored parse trees ever hold them.
Headers only mention callers/callees that anyone allowed to read the chunk could also read.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from groundwork.config import TIER_RANK, TOKENIZER_VERSION
from groundwork.guard.redact import find_canaries, redact
from groundwork.index.embeddings import Embedder, get_embedder
from groundwork.index.store import Store
from groundwork.index.tokenizer import tokens
from groundwork.ingest import gitutil as G
from groundwork.ingest import temporal
from groundwork.ingest.callgraph import Resolver
from groundwork.ingest.code_parser import ModuleInfo, Symbol, generic_chunks, parse_python
from groundwork.ingest.doc_parser import DocChunk, parse_markdown, parse_pdf
from groundwork.ingest.ownership import Manifest, Ownership
from groundwork.util import sha256_hex

CODE_EXT = {".py"}
GENERIC_CODE_EXT = {".js", ".ts", ".tsx", ".jsx", ".go", ".java", ".rs", ".rb", ".c", ".cc", ".cpp", ".h", ".hpp", ".cs", ".kt"}
DOC_EXT = {".md", ".markdown", ".rst", ".txt"}
PDF_EXT = {".pdf"}
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".tox", "dist", "build", ".mypy_cache",
             ".pytest_cache", ".ruff_cache", ".idea", ".vscode", "site-packages_backup"}
MAX_FILE_BYTES = 1_500_000
MAX_INDEX_CHARS = 6000
EMBED_BATCH = 256


@dataclass
class IngestReport:
    files: int = 0
    files_changed: int = 0
    files_deleted: int = 0
    chunks: int = 0
    chunks_rewritten: int = 0
    chunks_deleted: int = 0
    embedded: int = 0
    nodes: int = 0
    edges: int = 0
    findings: int = 0
    temporal: dict = field(default_factory=dict)
    seconds: float = 0.0
    embed_model: str = ""
    version: int = 0
    changed: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


def _ext(path: str) -> str:
    return os.path.splitext(path)[1].lower()


def _file_kind(path: str) -> str | None:
    e = _ext(path)
    if e in CODE_EXT:
        return "code"
    if e in GENERIC_CODE_EXT:
        return "generic"
    if e in DOC_EXT:
        return "doc"
    if e in PDF_EXT:
        return "pdf"
    return None


def _enumerate_dir(root: Path, include: list[str] | None) -> dict[str, tuple[str, Path]]:
    out: dict[str, tuple[str, Path]] = {}
    bases = [root / i for i in include] if include else [root]
    for base in bases:
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info")]
            for fn in filenames:
                full = Path(dirpath) / fn
                rel = full.relative_to(root).as_posix()
                if _file_kind(rel) is None:
                    continue
                try:
                    if full.stat().st_size > MAX_FILE_BYTES:
                        continue
                    out[rel] = (G.blob_sha_of_bytes(full.read_bytes()), full)
                except OSError:
                    continue
    return out


def _visible_in_header(node: dict | None, own: Ownership) -> bool:
    """A name may appear in a chunk's header only if everyone who can read the chunk can read the name."""
    if node is None:
        return False
    nr = node.get("tier_rank", 0)
    if nr <= min(own.tier_rank, TIER_RANK["internal"]):
        return True
    return node.get("team") == own.team and node.get("service") == own.service and nr <= own.tier_rank


def _norm_label(label: str, services: list[str]) -> str | None:
    low = label.lower().strip()
    if low in services:
        return low
    toks = [t for t in "".join(c if c.isalnum() else " " for c in low).split() if t]
    for t in toks:
        if t in services:
            return t
    return None


def ingest(repo: str | Path, store: Store, embedder: Embedder | None = None, *, manifest: Manifest | None = None,
           last_n_commits: int = 30, include: list[str] | None = None, repo_name: str | None = None,
           header_llm: Callable[[dict], str] | None = None, progress: Callable[[str], None] | None = None) -> IngestReport:
    t0 = time.perf_counter()
    repo = Path(repo).resolve()
    embedder = embedder or get_embedder()
    manifest = manifest or Manifest.load(repo)
    repo_name = repo_name or repo.name
    git_mode = G.is_repo(repo)
    say = progress or (lambda _m: None)
    rep = IngestReport(embed_model=embedder.name)

    # ---- 1. enumerate files and their blob hashes
    if git_mode:
        head = {p: b for p, b in G.head_blobs(repo).items() if _file_kind(p) and (not include or any(p.startswith(i) for i in include))}
        local: dict[str, Path] = {}
    else:
        listing = _enumerate_dir(repo, include)
        head = {p: b for p, (b, _) in listing.items()}
        local = {p: f for p, (_, f) in listing.items()}
    stored = store.file_blobs()
    changed = [p for p, b in head.items() if stored.get(p) != b]
    deleted = [p for p in stored if p not in head]
    rep.files, rep.files_changed, rep.files_deleted = len(head), len(changed), len(deleted)
    prior_embed = store.kv_get("embed_model")
    prior_tok = store.kv_get("tokenizer_version")
    say(f"{len(head)} files, {len(changed)} changed, {len(deleted)} deleted")

    # ---- 2. read + redact + parse changed files
    contents = G.read_blobs(repo, [head[p] for p in changed]) if git_mode else {}
    for path in changed:
        raw = contents.get(head[path]) if git_mode else local[path].read_bytes()
        if raw is None:
            continue
        kind = _file_kind(path)
        own = manifest.resolve(path)
        secrets: list[dict] = []
        if kind == "pdf":
            res = parse_pdf(path, raw)
            parse = {"kind": "pdf", "doc_chunks": [asdict(c) for c in res.chunks], "pdf_nodes": res.nodes,
                     "pdf_edges": [asdict(e) for e in res.edges]}
        else:
            text, found = redact(raw.decode("utf-8", "replace"))
            secrets = [asdict(f) for f in found]
            if kind == "code":
                try:
                    mi = parse_python(path, text)
                    parse = {"kind": "code", "module": mi.to_json()}
                except Exception:  # pragma: no cover - tree-sitter is error tolerant
                    mi = ModuleInfo(path=path, module_name=path)
                    mi.symbols = generic_chunks(path, text)
                    parse = {"kind": "code", "module": mi.to_json()}
            elif kind == "generic":
                mi = ModuleInfo(path=path, module_name=path)
                mi.symbols = generic_chunks(path, text)
                parse = {"kind": "code", "module": mi.to_json()}
            else:
                parse = {"kind": "doc", "doc_chunks": [asdict(c) for c in parse_markdown(path, text)]}
        parse["secrets"] = secrets
        store.put_file(path, head[path], kind or "", own.service, own.team, own.tier, own.tier_rank, json.dumps(parse))
    for path in deleted:
        store.delete_file(path)

    # ---- 3. rebuild the in-memory picture from stored parses (cheap, keeps headers consistent)
    modules: dict[str, ModuleInfo] = {}
    docs: dict[str, list[DocChunk]] = {}
    pdf_edges: dict[str, list[dict]] = {}
    secrets_by_path: dict[str, list[dict]] = {}
    for row in store.all_files():
        parse = json.loads(row["parse_json"])
        secrets_by_path[row["path"]] = parse.get("secrets", [])
        if parse["kind"] == "code":
            modules[row["path"]] = ModuleInfo.from_json(parse["module"])
        else:
            docs[row["path"]] = [DocChunk(**d) for d in parse["doc_chunks"]]
            if parse["kind"] == "pdf":
                pdf_edges[row["path"]] = parse["pdf_edges"]

    resolver = Resolver({p: m for p, m in modules.items() if p.endswith(".py")})
    edges = resolver.resolve_all()
    sym_by_id = {s.id: s for m in modules.values() for s in m.symbols}

    # ---- 4. nodes + code edges
    nodes: list[dict] = []
    node_by_id: dict[str, dict] = {}
    for path, mi in modules.items():
        own = manifest.resolve(path)
        for s in mi.symbols:
            n = {"id": s.id, "kind": s.kind, "name": s.name, "qualname": s.qualname, "path": path, "service": own.service,
                 "team": own.team, "tier": own.tier, "tier_rank": own.tier_rank,
                 "meta": {"start_line": s.start_line, "end_line": s.end_line, "signature": s.signature}}
            nodes.append(n)
            node_by_id[s.id] = n
    out_adj: dict[str, list[tuple[str, str]]] = {}
    in_adj: dict[str, list[tuple[str, str]]] = {}
    gedges: list[dict] = []
    for e in edges:
        gedges.append({"src": e.src, "dst": e.dst, "kind": e.kind, "confidence": e.confidence, "line": e.line})
        out_adj.setdefault(e.src, []).append((e.dst, e.kind))
        in_adj.setdefault(e.dst, []).append((e.src, e.kind))

    # service graph
    service_names = list(manifest.services)
    for name, s in manifest.services.items():
        sn = {"id": f"service:{name}", "kind": "service", "name": name, "service": name, "team": s["team"], "tier": s["tier"],
              "tier_rank": TIER_RANK[s["tier"]], "meta": {"library": s.get("kind") == "library", "paths": s.get("paths", [])}}
        nodes.append(sn)
        node_by_id[sn["id"]] = sn
    for team in {s["team"] for s in manifest.services.values()}:
        nodes.append({"id": f"team:{team}", "kind": "team", "name": team, "tier": "public", "tier_rank": 0})
    for name, s in manifest.services.items():
        gedges.append({"src": f"service:{name}", "dst": f"team:{s['team']}", "kind": "OWNED_BY", "confidence": 1.0})
    for path, mi in modules.items():
        svc = manifest.resolve(path).service
        if svc:
            for s in mi.symbols:
                gedges.append({"src": s.id, "dst": f"service:{svc}", "kind": "BELONGS_TO", "confidence": 1.0})
    deps: dict[tuple[str, str], dict] = {}
    for e in edges:
        a, b = sym_by_id.get(e.src), sym_by_id.get(e.dst)
        if not a or not b:
            continue
        sa, sb = manifest.resolve(a.path).service, manifest.resolve(b.path).service
        if sa and sb and sa != sb and e.kind == "CALLS":
            d = deps.setdefault((sa, sb), {"calls": 0, "via": []})
            d["calls"] += 1
            if len(d["via"]) < 3:
                d["via"].append(f"{a.qualname}->{b.qualname}")
    for (sa, sb), d in deps.items():
        gedges.append({"src": f"service:{sa}", "dst": f"service:{sb}", "kind": "DEPENDS_ON", "confidence": 1.0, "meta": d})
    for path, pe in pdf_edges.items():
        own = manifest.resolve(path)
        for e in pe:
            a, b = _norm_label(e["src"], service_names), _norm_label(e["dst"], service_names)
            if a and b and e.get("directed", True):
                gedges.append({"src": f"service:{a}", "dst": f"service:{b}", "kind": "DIAGRAM_CALLS", "confidence": 1.0,
                               "meta": {"source": path}})

    # ---- 5. chunk rows with graph-contextual headers
    rows: dict[str, dict] = {}
    now_findings: list[dict] = []

    def add_row(r: dict) -> None:
        rows[r["id"]] = r

    def names_for(ids: list[tuple[str, str]], own: Ownership, limit: int = 8) -> list[str]:
        out: list[str] = []
        for nid, _k in ids:
            s = sym_by_id.get(nid)
            if s is None or s.kind == "module":
                nm = None
                if s is not None and s.kind == "module":
                    nm = s.path.rsplit("/", 1)[-1]
                if nm is None:
                    continue
            else:
                nm = s.qualname
            if _visible_in_header(node_by_id.get(nid), own) and nm not in out:
                out.append(nm)
            if len(out) >= limit:
                break
        return out

    for path, mi in modules.items():
        own = manifest.resolve(path)
        tag = f"[{repo_name} · {own.service or '-'} · team:{own.team} · {own.tier}] {path}"
        mod_line = (mi.module_doc.splitlines() or [""])[0][:160] if mi.module_doc else ""
        for s in mi.symbols:
            lines = [tag]
            if mod_line and s.kind != "module":
                lines.append(f"module: {mod_line}")
            if s.parent:
                lines.append(f"class: {s.parent}")
            if s.signature:
                lines.append(s.signature)
            calls = names_for(sorted(out_adj.get(s.id, []), key=lambda x: x[0]), own)
            called_by = names_for(sorted(in_adj.get(s.id, []), key=lambda x: x[0]), own)
            if s.kind == "class":  # constructor callers too
                init = resolver.methods.get(s.id, {}).get("__init__")
                if init is not None:
                    called_by = list(dict.fromkeys(called_by + names_for(sorted(in_adj.get(init.id, []), key=lambda x: x[0]), own)))[:8]
            if calls:
                lines.append("calls: " + ", ".join(calls))
            if called_by:
                lines.append("called by: " + ", ".join(called_by))
            if header_llm is not None and s.kind in ("class", "function", "method"):
                try:
                    extra = header_llm({"path": path, "symbol": s.qualname, "text": s.text[:2000]})
                    if extra:
                        lines.append("summary: " + extra.strip().splitlines()[0][:240])
                except Exception:  # pragma: no cover - optional enrichment must never break ingestion
                    pass
            header = "\n".join(lines)
            body = s.text if len(s.text) <= MAX_INDEX_CHARS else s.text[:MAX_INDEX_CHARS] + "\n# … truncated"
            index_text = header + "\n" + body
            sym_tokens = " ".join([s.name, s.qualname, path.rsplit("/", 1)[-1].rsplit(".", 1)[0]])
            add_row({"id": s.id, "path": path, "kind": s.kind, "symbol": s.name if s.kind != "module" else path.rsplit("/", 1)[-1],
                     "qualname": s.qualname, "service": own.service, "team": own.team, "tier": own.tier, "tier_rank": own.tier_rank,
                     "start_line": s.start_line, "end_line": s.end_line, "text": body, "index_text": index_text, "header": header,
                     "content_hash": "", "refs": [], "file_blob": head.get(path, ""), "is_doc": 0,
                     "meta": {"signature": s.signature, "docstring": s.docstring[:400], "parent": s.parent,
                              "calls": calls, "called_by": called_by, "decorators": s.decorators},
                     "_sym_text": sym_tokens})
    for path, dcs in docs.items():
        own = manifest.resolve(path)
        for d in dcs:
            header = f"[{repo_name} · {own.service or '-'} · team:{own.team} · {own.tier}] {path}" + (f" › {d.heading}" if d.heading else "")
            index_text = header + "\n" + d.text
            add_row({"id": d.id, "path": path, "kind": d.kind, "symbol": d.heading or path.rsplit("/", 1)[-1], "qualname": d.heading,
                     "service": own.service, "team": own.team, "tier": own.tier, "tier_rank": own.tier_rank,
                     "start_line": d.start_line, "end_line": d.end_line, "text": d.text, "index_text": index_text, "header": header,
                     "content_hash": "", "refs": d.refs, "file_blob": head.get(path, ""), "is_doc": 1, "meta": {"heading": d.heading},
                     "_sym_text": f"{d.heading} {path.rsplit('/', 1)[-1].rsplit('.', 1)[0]}"})
    for r in rows.values():
        r["content_hash"] = sha256_hex(r["index_text"], embedder.name, TOKENIZER_VERSION)

    # ---- 6. diff against what is stored
    con = store.conn()
    existing = {r["id"]: r for r in con.execute(
        "SELECT id, content_hash, start_line, end_line, file_blob, tier_rank, team, service, kind FROM chunks")}
    stale = prior_embed != embedder.name or prior_tok != TOKENIZER_VERSION
    to_write: list[dict] = []
    for cid, r in rows.items():
        e = existing.get(cid)
        if (e is None or e["content_hash"] != r["content_hash"] or e["start_line"] != r["start_line"] or e["end_line"] != r["end_line"]
                or e["file_blob"] != r["file_blob"] or e["tier_rank"] != r["tier_rank"] or e["team"] != r["team"]
                or e["service"] != r["service"] or e["kind"] != r["kind"]):
            to_write.append(r)
    gone = [cid for cid in existing if cid not in rows]
    for r in to_write:
        r["fts_symbol"] = " ".join(tokens(r.pop("_sym_text")))
        r["fts_body"] = " ".join(tokens(r["index_text"]))
    for r in rows.values():
        r.pop("_sym_text", None)
    if gone:
        store.delete_chunks(gone)
    if to_write:
        store.upsert_chunks(to_write)
    rep.chunks, rep.chunks_rewritten, rep.chunks_deleted = len(rows), len(to_write), len(gone)

    # ---- 7. embed only hashes that have no vector yet
    missing = store.missing_vectors([r["content_hash"] for r in rows.values()])
    if missing:
        text_of = {r["content_hash"]: r["index_text"] for r in rows.values()}
        for i in range(0, len(missing), EMBED_BATCH):
            part = missing[i:i + EMBED_BATCH]
            store.put_vectors(part, embedder.embed_documents([text_of[h] for h in part]))
            say(f"embedded {min(i + EMBED_BATCH, len(missing))}/{len(missing)}")
    rep.embedded = len(missing)
    if stale or gone or to_write or missing:
        store.purge_orphan_vectors()
    store.kv_set("embed_model", embedder.name)
    store.kv_set("embed_dim", str(embedder.dim))
    store.kv_set("tokenizer_version", TOKENIZER_VERSION)

    # ---- 8. graph layers + temporal + docs->symbols
    live_ids = {n["id"] for n in nodes if n["kind"] in ("module", "class", "method", "function", "constant")}
    before_graph = (store.kv_get("graph_sig") or "")
    graph_sig = sha256_hex(
        json.dumps(sorted((e["src"], e["dst"], e["kind"], round(e.get("confidence", 1), 2)) for e in gedges)),
        json.dumps(sorted((n["id"], n.get("team", ""), n.get("tier_rank", 0), n.get("service", "")) for n in nodes)))
    graph_changed = graph_sig != before_graph
    if graph_changed:
        store.replace_graph("code", nodes, gedges)
        store.kv_set("graph_sig", graph_sig)
    commit_stats = {}
    if git_mode:
        commit_stats = temporal.process_commits(repo, store, manifest, live_ids, last_n_commits)
        if commit_stats.get("commits"):
            graph_changed = True
    rep.temporal = commit_stats
    doc_rows = [r for r in rows.values() if r["is_doc"]]
    mention_nodes = [{"id": r["id"], "kind": "doc", "name": r["symbol"], "path": r["path"], "service": r["service"], "team": r["team"],
                      "tier": r["tier"], "tier_rank": r["tier_rank"]} for r in doc_rows]
    mention_edges, drift = _mentions_and_drift(store, repo if git_mode else None, doc_rows)
    store.replace_graph("docs", mention_nodes, mention_edges)

    # ---- 9. findings
    findings: list[dict] = list(drift)
    for path, secs in secrets_by_path.items():
        own = manifest.resolve(path)
        for sd in secs:
            findings.append({"kind": "secret_in_source", "severity": "high", "path": path, "service": own.service, "team": own.team,
                             "tier_rank": own.tier_rank, "detail": {"secret_kind": sd["kind"], "line": sd["line"], "preview": sd["preview"]}})
    for r in rows.values():
        for c in set(find_canaries(r["text"])):
            findings.append({"kind": "canary", "severity": "info", "path": r["path"], "chunk_id": r["id"], "service": r["service"],
                             "team": r["team"], "tier_rank": r["tier_rank"], "detail": {"value": c}})
    store.replace_findings(findings)

    # ---- 10. document frequencies (kv) + version bump
    anything = bool(changed or deleted or to_write or gone or missing or graph_changed or stale)
    if anything or not store.get_df()[0]:
        df = {r["term"]: r["doc"] for r in con.execute("SELECT term, doc FROM chunks_vocab")}
        store.set_df(df, len(rows))
    store.commit()
    if anything:
        rep.version = store.bump_version()
    else:
        rep.version = store.version()
    rep.changed = anything
    st = store.stats()
    rep.nodes, rep.edges, rep.findings = st["nodes"], st["edges"], st["findings"]
    rep.seconds = round(time.perf_counter() - t0, 3)
    return rep


def _mentions_and_drift(store: Store, repo: Path | None, doc_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Link doc chunks to the symbols they name; flag references to symbols that were removed after the doc was last touched."""
    con = store.conn()
    by_qual: dict[str, list[dict]] = {}
    by_name: dict[str, list[dict]] = {}
    for r in con.execute("SELECT id, kind, name, qualname, path, service, team, tier_rank, meta FROM nodes "
                         "WHERE kind IN ('class','function','method','constant')"):
        d = dict(r)
        d["meta"] = json.loads(d["meta"]) if d["meta"] else {}
        by_qual.setdefault(d["qualname"], []).append(d)
        by_name.setdefault(d["name"], []).append(d)
    edges, drift = [], []
    last_ts_cache: dict[str, int | None] = {}
    for r in doc_rows:
        seen: set[str] = set()
        for ref in r["refs"]:
            cands = by_qual.get(ref) or ([] if "." in ref else by_name.get(ref, []))
            if "." in ref and not cands:
                cands = by_qual.get(ref.split(".")[-2] + "." + ref.split(".")[-1], [])
            live = [c for c in cands if not c["meta"].get("removed_in")]
            removed = [c for c in cands if c["meta"].get("removed_in")]
            if len(cands) > 4:
                continue
            for c in (live or removed):
                if c["id"] in seen:
                    continue
                seen.add(c["id"])
                edges.append({"src": r["id"], "dst": c["id"], "kind": "MENTIONS", "confidence": 1.0})
            if not live and removed and repo is not None:
                c = removed[0]
                if r["path"] not in last_ts_cache:
                    last_ts_cache[r["path"]] = G.last_commit_ts(repo, r["path"])
                doc_ts = last_ts_cache[r["path"]]
                rm_ts = c["meta"].get("removed_ts")
                if doc_ts is not None and rm_ts is not None and doc_ts < rm_ts:
                    drift.append({"kind": "doc_drift", "severity": "medium", "path": r["path"], "chunk_id": r["id"],
                                  "service": r["service"], "team": r["team"], "tier_rank": r["tier_rank"],
                                  "detail": {"doc": r["path"], "heading": r["symbol"], "symbol": c["qualname"], "symbol_kind": c["kind"],
                                             "symbol_path": c["path"], "removed_in": c["meta"].get("removed_in"),
                                             "removed_pr": c["meta"].get("removed_pr"), "removed_subject": c["meta"].get("subject", ""),
                                             "doc_last_commit_ts": doc_ts, "removed_ts": rm_ts}})
    return edges, drift
