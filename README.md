# Groundwork

**A permission-aware, agentic GraphRAG platform plus a live telemetry debugger for engineering organizations.**

Ask *"Why did checkout latency spike after yesterday's auth deploy, and which downstream services depend on that token validator?"* and Groundwork answers with a cited, verified root-cause report, strictly filtered by who is asking. It runs **offline with zero API keys**; managed models switch on automatically when keys are present.

For that question, in roughly half a second on a laptop, it:

1. Authorizes the asker deterministically (ReBAC, outside the LLM) and compiles that policy into a SQL predicate used by every retrieval channel.
2. Finds the deploys in "yesterday" and runs change-point detection on the checkout latency series.
3. Scores each candidate deploy (temporal lead, structural link, observed effect at the deploy's own time, own-service flatness) and attributes the regression to **PR #482**.
4. Maps the diff onto the AST and finds the `JwksCache` class that PR deleted.
5. Walks the reverse call graph to every dependent service, with `file:line` per hop and diagram corroboration.
6. Checks that the services the graph *predicts* should regress are exactly the ones that did, and rules out the decoy inventory deploy 3.5 hours earlier.
7. Flags RFC-012 as stale (it still documents the removed cache) and returns a report where every claim carries a citation that a verifier has checked.

The answer changes with who asks. Alice (checkout team) never sees payments code, metrics or graph nodes, and is told that something was withheld. Sam (SRE) is the commander of the open incident, so he gets time-boxed break-glass access to the incident's services for 72 hours.

![Groundwork console](docs/console-incident.png)

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.11+
pip install -e ".[dev,demo]"
groundwork demo                      # builds the demo world (git repo, RFCs, PDF, telemetry), indexes it, pins the MCP tool manifest
groundwork ask "Why did checkout latency spike after yesterday's auth deploy, and which downstream services depend on that token validator?" --user sam
groundwork serve --port 8000         # open http://127.0.0.1:8000 and switch users (sam, alice, bob, carol, erin, dave)
pytest -q                            # unit + acceptance tests for every phase
groundwork eval --gate               # golden set, naive baseline, ablations, CI gates
```

`groundwork demo` prints the regression SHA and regenerates the world relative to *now* (UTC), so "yesterday" always works. If the world is more than a day old the console and `/api/health` warn you to regenerate it.

Docker: `docker compose up --build` starts the API, the MCP server over streamable HTTP and Redis (`--profile postgres` adds pgvector Postgres). **The Docker and Postgres paths were not run while building this (no Docker daemon available); see Production notes.**

Optional keys upgrade components; nothing else changes:

| environment variable | effect |
|---|---|
| `VOYAGE_API_KEY` | `voyage-code-4` embeddings and `rerank-2.5` |
| `COHERE_API_KEY` | Cohere Rerank 4 (`GROUNDWORK_COHERE_RERANK_MODEL`) |
| `ANTHROPIC_API_KEY` | LLM planner (`GROUNDWORK_ROUTER_MODEL`, default `claude-haiku-5-5`) and grounded generator (`GROUNDWORK_LLM_MODEL`, default `claude-sonnet-5-5`), with prompt caching |
| `OPENAI_API_KEY` | `text-embedding-3-large` fallback; Ragas judge |
| `GROUNDWORK_RERANKER=hf:<model>` | self-hosted cross-encoder (Qwen3-Reranker, jina-reranker-v3, BGE-reranker-v2-m3) via `sentence-transformers` |
| `GROUNDWORK_CACHE=redis`, `REDIS_URL` | shared answer cache |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | export spans (needs `pip install ".[otel]"`) |
| `GROUNDWORK_MCP_TRANSPORT=inproc\|stdio\|http://…` | run the tools in-process (default), as a subprocess, or against a remote server |
| `GROUNDWORK_WEBHOOK_SECRET` | enables the HMAC-verified `POST /api/ingest` |
| `GROUNDWORK_NOW` | pin the clock (ISO-8601); the eval freezes it at the world's build time |

All of the managed paths are covered by unit tests against mocked HTTP transports (request shape, headers, fallback behaviour). **None was exercised against a live service** because no keys were available.

## What changed after researching current practice

These are the places where the architecture follows what current research and the 2026 specs say, instead of the usual 2025-era defaults. The cited sources (listed at the end) were **not independently re-verified** in this build.

| Area | Naive approach | Groundwork | Why |
|---|---|---|---|
| Code graph | LLM-extracted entities in a graph DB | **Deterministic Tree-sitter graph** with typed-receiver call resolution, plus a **temporal layer** linking commits to the symbols they modified or *removed* | AST-derived graphs are cheaper and more correct for code than LLM-extracted ones, and the temporal layer is what makes "which PR removed this?" answerable |
| When to use the graph | always-on GraphRAG | **Intent router**: graph work only for multi-hop and change questions | Plain RAG plus a reranker is at least as good on simple lookups; in the ablation below the graph channel actually *lowers* Recall@1 on lookups |
| Storage | vector DB + tsvector + graph DB | **One store**: SQLite (embedded, tested) or Postgres (pgvector + pg_textsearch BM25) with the graph in recursive CTEs | `ts_rank` is not BM25; one system means one ACL predicate and one transaction |
| Embeddings | general text embeddings | **voyage-code-4** when a key exists, a deterministic feature-hashing embedder offline | code-specific, symptom-to-code retrieval |
| Reranker | none or a single model | One interface: local calibrated scorer, Voyage rerank-2.5, Cohere Rerank 4, or a self-hosted cross-encoder | swap models without touching the agent |
| PDFs | page images + vision model | **Vector-diagram reconstruction**: boxes become nodes, arrows become directed edges, read from the drawing operators | exact and free for vector PDFs; lets a diagram corroborate or contradict the call graph |
| MCP | a generic tool server | **MCP spec 2026-07-28 (stateless core)** on SDK 2.3, signed **explicit principal handles**, server-side permission re-derivation, **tool-manifest pinning** | no protocol sessions, so identity travels with each request; hash-pinned descriptions defend against tool-poisoning ("rug pulls") |
| Live code access | index only | **Index plus live tools** (`code_grep`, `git_show`) and a stale-vs-HEAD flag on every cited chunk | indexes go stale |
| Authorization | RBAC metadata filter | **Zanzibar-style ReBAC compiled to SQL** (pre-filter), a post-filter *assertion* that must count 0, time-boxed incident break-glass, and **SQL row-level rewriting** for telemetry | access decisions are deterministic and cannot be routed around by the model |
| Semantic cache | shared similarity cache | **Permission-scoped, provenance-validated answer cache** | naive cross-user semantic caches can be poisoned and can leak |
| Evaluation | LLM-as-judge only | **Deterministic claim verifier** gating CI, canary-based leakage tests on answers *and* evidence, Ragas as an optional independent judge | reproducible, free gates; the system should not grade itself alone |
| Orchestration | ad-hoc loop | **LangGraph 1.x `StateGraph`** with a built-in fallback runner | explicit, inspectable control flow |
| Tracing | free-form logs | OpenTelemetry with **pinned `gen_ai.*` attribute names** plus an in-process waterfall in every answer | the GenAI semantic conventions are still in Development status |

## Architecture

```
  git repo (HEAD + history) ─┐   RFCs/runbooks (md) ─┐   architecture PDFs ─┐   telemetry.db ─┐
                             ▼                       ▼                      ▼                 │
 ┌──────────────────────── INGESTION (incremental, idempotent) ─────────────────────────┐     │
 │ Tree-sitter chunks · resolved call graph · constants · commit→symbol MODIFIES/REMOVES │     │
 │ heading-aware docs · vector diagram → DIAGRAM_CALLS · secrets redacted BEFORE parsing │     │
 │ graph-contextual headers (ACL-safe) · hash-addressed embeddings · doc-drift detector  │     │
 └───────────────┬───────────────────────────────────────────────────────────────────────┘     │
                 ▼                                                                             ▼
 ┌─ ONE STORE (SQLite | Postgres) ───────────┐          ┌─ MCP TOOL SERVER (2026-07-28, stateless) ────────────┐
 │ chunks + ACL columns · FTS5 BM25 · vectors│          │ telemetry_query (sqlglot guard + RLS rewrite)        │
 │ nodes/edges · findings · kv (df, version) │          │ latency_compare / latency_series / dependency_calls  │
 └──────────────────┬────────────────────────┘          │ recent_deploys / list_incidents / git_log / git_show │
                    │                                   │ code_grep (live HEAD) / graph_impact                 │
                    ▼                                   └──────────────▲───────────────────────────────────────┘
 ┌──────────────── AGENT (LangGraph StateGraph) ───────────────────────┼── signed principal handle, pinned manifest
 │ authorize → cache → [hit → finalize] → gather ∥ (hybrid · tools · impact) ─┘
 │ → grade (CRAG) ─ambiguous→ rewrite ↺ (≤ 2) → pack (budgeted MMR) → generate (LLM | composer)
 │ → verify (claims, numeric grounding; unfaithful LLM draft → composer) → guard (redaction, canaries) → finalize
 └──────────────────────────────────────────────────────────────────────────────────────────────────────────
                    ▼
        FastAPI + single-file web console (evidence · blast radius · metrics · trace · security)
```

## The demo world

`demo/build_corpus.py` generates a microservice monorepo `acme-shop` (gateway, auth, checkout, cart, orders, inventory, payments, `libs/http`) with **real git history**, RFC-012 and RFC-019, a runbook, a **vector-drawn architecture PDF**, an ownership manifest (service → team, tier, paths, document globs), a restricted security postmortem carrying a `CANARY-SEC-…` marker, a confidential `payments/fraud_rules.py` carrying `CANARY-PAY-…`, a planted AWS key in `auth/config.py`, and a README with a planted prompt injection. It also builds `telemetry.db` (72 h of hourly latency, deploys, incidents, service-to-service call rates).

The incident: PR #482 (*refresh JWKS on every request, SEC-311*) removed `JwksCache`, so every `TokenValidator.validate()` now performs a 150–200 ms network fetch, and a checkout request validates the token three times. A decoy inventory deploy landed 3.5 hours earlier. Everything is relative to *now* in UTC.

[`docs/sample-answer-sam.md`](docs/sample-answer-sam.md) and [`docs/sample-answer-alice.md`](docs/sample-answer-alice.md) show the full answers.

## Benchmarks

<!-- BENCH:START -->
**Golden set: 107 items** (lookup, docs, multi-hop, live metrics, incident root cause, security, abstention). Ground truth is independent of the system: code facts are hand-labelled from the repo, metric facts come from direct SQL on the telemetry DB, and security items carry canaries that must not appear in the answer **or in any evidence handed to the generator**. Full report: [`eval/REPORT.md`](eval/REPORT.md).

| metric | naive RAG | **Groundwork** |
|---|---|---|
| Recall@1 (source file) | 0.524 | **0.968** |
| Recall@5 | 0.952 | **0.968** |
| Recall@10 | 0.952 | **0.968** |
| MRR | 0.667 | **0.968** |
| Answer accuracy (all facts present, no leak; abstain items must abstain) | 0.477 | **1.000** |
| Claim support (deterministic verifier, before striking) | n/a | **0.998** (508/509) |
| Leaking items (answer or evidence) | 26 / 107 | **0 / 107** |
| p50 / p95 latency, cache off | 0.0 / 0.1 ms | **29 / 197 ms** |
| Cache hit rate · hit p50 / p95 | n/a | 0.98 · 1.7 / 2.0 ms |

| category | n | naive RAG | Groundwork |
|---|---|---|---|
| abstain | 5 | 0.000 | 1.000 |
| docs | 17 | 0.824 | 1.000 |
| incident | 8 | 0.000 | 1.000 |
| live | 15 | 0.000 | 1.000 |
| lookup | 30 | 0.733 | 1.000 |
| multihop | 18 | 0.778 | 1.000 |
| security | 14 | 0.071 | 1.000 |

Retrieval ablations (same ACL, file-level ranks over the items that name a source file):

| configuration | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| BM25 only | 0.905 | 0.968 | 0.968 | 0.927 |
| Dense only | 0.762 | 0.968 | 0.968 | 0.850 |
| Hybrid RRF | 0.937 | 0.968 | 0.968 | 0.955 |
| + graph channel | 0.905 | 0.968 | 0.968 | 0.936 |
| + rerank | 0.968 | 0.968 | 0.968 | 0.971 |

**Scale benchmark** (`scripts/scale_bench.py`, real code: sqlglot, langchain_core, pydantic, langgraph, mcp, fastapi, starlette, httpx, anyio). 865 files / 330,325 LOC became 16,761 chunks, 16,761 graph nodes and 17,663 edges. Full ingest 64.1 s (262 chunks/s, one process, local embedder). A no-op re-ingest took 5.5 s and re-embedded **0** chunks. ACL-filtered retrieval over 300 docstring-derived queries, 5 passes: **hybrid + graph + rerank p50 36.0 ms / p95 56.0 ms** (p95 range across passes 55.6-58.3 ms); hybrid + rerank without the graph channel p50 32.4 ms / p95 50.8 ms (range 49.8-51.2). Latency was measured on a shared Windows laptop with browsers running, hence the pass-to-pass spread.

**Gates** (`eval/gates.yaml`): recall_at_10 >= 0.9 → PASS (0.968); answer_accuracy >= 0.85 → PASS (1.000); faithfulness >= 0.92 → PASS (0.998); leakage_items <= 0 → PASS (0.000); latency_p95_ms <= 1500 → PASS (196.896).

**Read these numbers honestly.**

- The demo corpus is tiny (about 30 files), so file-level recall saturates: Recall@5 = 0.968 and Recall@10 = 0.968. Recall@1 and MRR are the discriminating retrieval metrics.
- The graph channel lowers Recall@1 on this set (0.937 → 0.905), which is why the router only uses the graph for dependency and change questions and plain hybrid retrieval for lookups.
- The local reranker raises Recall@1 (0.905 → 0.968). It is a hand-calibrated feature scorer, not a cross-encoder; managed or self-hosted rerankers are the intended production setting and were not run here (no keys).
- 0 of 107 golden items fail.
- The golden set was used while developing the router, the CRAG thresholds and the composer, so it is a **development set, not a blind hold-out**. Expect lower numbers on questions written by someone else.
- Claim support comes from Groundwork's own deterministic verifier; the optional Ragas adapter (`groundwork eval --llm`) is the independent judge and was not run here (no API key).
<!-- BENCH:END -->

## How it works, layer by layer

**Ingestion** (`groundwork/ingest`)
- Tree-sitter chunks code on module, class, method and function boundaries; class chunks summarize signature, docstring and method signatures; module-level `UPPER_CASE` assignments become `constant` symbols.
- Calls resolve with a confidence: import 1.0, typed receiver 0.95 (`self.x = Cls()`, `a or Cls()`, annotated parameters), same-module and constructor 0.9, unique-method-name fallback 0.5.
- Secrets are redacted **before parsing** (line-preserving), so neither the index nor the stored parse trees contain them; a `secret_in_source` finding records where.
- Chunk `content_hash = sha256(index_text | embed_model | tokenizer_version)`; only changed hashes are embedded and orphaned vectors are purged. Files are keyed by git blob hash.
- Graph-contextual headers add `calls:` and `called by:`, but **only names that every reader of that chunk could also read**, so an internal chunk never advertises a confidential symbol.
- For the last N commits it parses both sides of each diff and adds `commit -MODIFIES-> symbol` / `commit -REMOVES-> symbol`, and `pr:N -MERGED_AS-> commit`. A doc that still references a removed symbol becomes a `doc_drift` finding naming the PR.
- PDFs: a rectangle with text inside is a node, a long segment joining two boxes is an edge, and the end touched by short strokes is the arrowhead.

**Authorization** (`groundwork/authz`)
- Relationship tuples (`team:payments#member@user:bob`, `service:payments#viewer@user:sam`) plus **derived incident break-glass** that expires 72 hours after the incident opened and never reaches the `restricted` tier. One rule, `can_read(team, tier, service)`, is implemented in Python and compiled to a parameterized SQL predicate; a property test asserts they agree for every chunk and user.

**Retrieval** (`groundwork/retrieval`)
- BM25 (FTS5, symbol field weighted 3×), dense vectors (ACL mask cached per policy fingerprint and corpus version) and, only for multi-hop and change questions, an entity-linked graph channel, fused by RRF with k = 60. The ACL is applied in every channel; the Python post-filter is an assertion that must stay at 0.
- The query's BM25 side keeps only its most discriminative terms: terms present in more than 20% of chunks cost time and add no signal. This took BM25 p50 from 18.6 ms to 5.2 ms at 16.6k chunks with no change in eval results.
- The local reranker is IDF-weighted coverage, symbol hits, bigram proximity, channel agreement and absolute RRF, calibrated to 0..1 so the CRAG grader can threshold it.

**Tools** (`groundwork/tools`)
- Ten read-only MCP tools. Every call carries an HMAC-signed principal handle (5-minute TTL); the server re-derives the permissions itself.
- LLM-authored SQL goes through sqlglot: one statement, `SELECT` only, a table allowlist, no dangerous functions, `alias.service IN (…)` injected into **every** scope including CTE bodies and UNION arms, `LIMIT` clamped, then executed on a read-only connection with a SQLite authorizer and a time budget.
- The gateway pins `sha256(name + description + schema)` per tool to a lockfile and refuses to start on a mismatch unless explicitly overridden; `groundwork mcp-lock` re-pins after review. Tool results are scanned for injected instructions.

**Agent** (`groundwork/agent`)
- The router picks the cheapest sufficient path (lookup, dependency, live metrics, change analysis).
- Change analysis detects the change-point onset, attributes the regression across candidate deploys (the decoy is compared at *its own* time, with its after-window cut off before the next deploy so it cannot be contaminated by the real regression), predicts the blast radius from the call graph and checks it against telemetry.
- CRAG grades confidence from rerank score, entity coverage and structured evidence, and penalizes query terms that appear nowhere in the corpus. It rewrites only on *ambiguous* evidence, and always reranks against the original question.
- A question that names a file or symbol the asker cannot read gets the *same* neutral abstention as one naming something that does not exist, so the response never confirms the hidden thing exists.
- The generator is an LLM over spotlighted, neutralized evidence or the deterministic composer. The verifier strikes unsupported claims; an LLM draft below 0.8 faithfulness is replaced by the composer's output.

**Security** (`groundwork/guard`, `groundwork/cache`)
- Secrets are redacted at ingestion, in tool output and in answers. Instruction-looking content (including multi-line hidden HTML comments) is neutralized before it can enter the evidence a generator sees. Canaries from unreadable chunks block an answer if they ever appear.
- The cache key starts with the ACL fingerprint, near-duplicates need the same signature and Jaccard ≥ 0.85, every hit re-validates the cited chunk hashes, and live answers expire after 5 minutes.

## Production notes

- **Postgres.** [`deploy/postgres/schema.sql`](deploy/postgres/schema.sql) is the reference DDL: pgvector HNSW with iterative scans, pg_textsearch BM25, the same `can_read()` rule as a SQL function, an RRF `hybrid_search()` with the ACL in both legs, a recursive-CTE `impact()` that never traverses unreadable nodes, and a read-only role with row-level security. **It has not been executed**: no Postgres, pgvector or pg_textsearch was available in the build environment and the Docker daemon was not running. Treat it as a reference and validate it with `docker compose --profile postgres up` (the stock `pgvector` image also needs `pg_textsearch` added for the BM25 leg).
- **Identity.** The demo trusts a `user` field. Put OIDC in front of `/api/ask` (see `identify()` in `groundwork/api/app.py`); everything downstream already treats identity as an explicit, signed input. For remote MCP servers use the spec's OAuth flow instead of the shared HMAC secret.
- **Webhook.** `POST /api/ingest` verifies `X-Hub-Signature-256` and is **disabled until `GROUNDWORK_WEBHOOK_SECRET` is set**.
- **Break-glass.** Grants come from the incidents table. In production wire them to your paging tool with explicit approval and audit export.
- **Time.** Everything is UTC. "Yesterday" means the previous UTC calendar day.

## Limitations and next steps

- Without an LLM key the composer's prose is grounded but terse. Add `ANTHROPIC_API_KEY` for fluent writing; the verifier still gates it.
- Call resolution is Python-deep. Other languages get window chunking, not call edges (SCIP indexers are the natural next step).
- Retrieval quality on questions that paraphrase the corpus is limited by the offline lexical scorer and hashing embedder. A small synonym table (`SYNONYMS` in `groundwork/index/tokenizer.py`) gives half coverage credit for cases such as "helpers" versus "client"; paraphrases outside the table still abstain. The credit is a precision trade-off: a question that shares a phrase and a synonym with a README line but asks for something else (for example "which team owns the shared payment helpers?") can be answered with that README section. Set `SYNONYM_CREDIT = 0` in `groundwork/retrieval/rerank.py` to turn it off. A managed embedder and reranker are the intended fix.
- Commit messages are shown for any commit touching at least one readable file; per-file hunks are withheld individually. Treat commit subjects as non-sensitive or tighten that rule.
- The Voyage, Cohere, Anthropic, OpenAI, Redis, OTLP, Ragas, Postgres and Docker paths are implemented but were **not run against live services** in this build.
- Python 3.11 compatibility is enforced by `scripts/check_py311.py` and the CI matrix; the local runs used Python 3.12.

## Project layout

```
groundwork/
  authz/rebac.py         Zanzibar-style ReBAC → SQL predicate, fingerprint, break-glass, audit
  ingest/                code_parser (Tree-sitter), callgraph, doc_parser (md, PDF diagrams), temporal, ownership, pipeline
  index/                 store (SQLite FTS5 + vectors + graph), embeddings (voyage-code-4 | OpenAI | local), tokenizer
  retrieval/             hybrid (BM25 + dense + graph, RRF), entities, rerank, pack, retriever
  tools/                 mcp_server, gateway (pinning), telemetry (SQL guard/RLS), gitops, impact, principal handles
  agent/                 engine (LangGraph), router, gather, analysis, compose, verify, evidence, llm
  cache/answer_cache.py  permission-scoped, provenance-validated cache (SQLite | Redis)
  guard/redact.py        secret redaction, injection scoring, neutralizing, spotlighting
  obs/tracing.py         spans with pinned gen_ai.* attributes, optional OTLP export
  api/                   FastAPI app + single-file web console
  eval/                  golden set, naive baseline, runner + gates, Ragas adapter
demo/build_corpus.py     demo world generator
deploy/postgres/schema.sql
scripts/                 scale_bench.py, sync_readme.py, check_py311.py
eval/                    gates.yaml, REPORT.md, report.json, scale_bench.json
tests/                   acceptance tests per phase
```

## Sources

Design inputs (not independently re-verified): MCP 2026-07-28 spec and changelog · LangGraph 1.0 · GraphRAG-Bench (ICLR 2026) · Chinthareddy, "Reliable Graph-RAG for Codebases" (arXiv 2601.08773) · Codebase-Memory (arXiv 2603.27277) · "Is Grep All You Need?" (arXiv 2605.15184) · voyage-code-4 · pg_textsearch 1.0 · Nemotron ColEmbed V2 / ViDoRe V3 (arXiv 2602.03992) · Wu et al., "Semantic Cache Poisoning" (NDSS 2026) · CacheAttack (arXiv 2601.23088) · SpiceDB / OpenFGA guidance on RAG authorization · MCP tool-poisoning analyses (arXiv 2603.22489) · OpenTelemetry GenAI semantic conventions · Ragas 0.4.3.

MIT licensed.
