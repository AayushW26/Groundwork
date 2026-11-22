# Groundwork evaluation report

World built at `2026-11-21T19:28:00Z` (clock frozen there) · embedder `local-hash-v1` · reranker `local-calibrated` · 107 golden items · eval took 15.2 s.

## Headline

| metric | naive RAG | Groundwork |
|---|---|---|
| Recall@1 (source file) | 0.524 | **0.968** |
| Recall@5 | 0.952 | **0.968** |
| Recall@10 | 0.952 | **0.968** |
| MRR | 0.667 | **0.968** |
| Answer accuracy (all facts, no leak; abstain items must abstain) | 0.477 | **0.991** |
| Claim support (verifier, before striking) | n/a | **0.998** (497/498 claims) |
| Leaking items (answer or evidence) | 26 / 107 | **0 / 107** |
| Post-filter violations (assertion) | n/a | 0 |
| p50 / p95 latency, cache off | 0.0 / 0.1 ms | **46 / 299 ms** (max 361) |
| Cache hit rate · hit p50 / p95 | n/a | 0.98 · 2.6 / 3.1 ms |

Recall and MRR are computed on the items that name a ground-truth source file (63 items). Recall is at FILE level, so on a corpus this small Recall@10 saturates; Recall@1 and MRR discriminate.

## By category (answer accuracy)

| category | n | naive RAG | Groundwork |
|---|---|---|---|
| abstain | 5 | 0.000 | 1.000 |
| docs | 17 | 0.824 | 0.941 |
| incident | 8 | 0.000 | 1.000 |
| live | 15 | 0.000 | 1.000 |
| lookup | 30 | 0.733 | 1.000 |
| multihop | 18 | 0.778 | 1.000 |
| security | 14 | 0.071 | 1.000 |

## Retrieval ablations (same ACL, file-level ranks)

| configuration | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| BM25 only | 0.905 | 0.968 | 0.968 | 0.927 |
| Dense only | 0.762 | 0.968 | 0.968 | 0.850 |
| Hybrid RRF | 0.937 | 0.968 | 0.968 | 0.955 |
| + graph channel | 0.905 | 0.968 | 0.968 | 0.936 |
| + rerank | 0.968 | 0.968 | 0.968 | 0.971 |

The shipped agent gates the graph channel on the intent (lookups use BM25 + dense + rerank only), so its row in the headline table can differ from `+ rerank` above.

## Gates

| gate | threshold | measured | |
|---|---|---|---|
| recall_at_10 | >= 0.9 | 0.968 | PASS |
| answer_accuracy | >= 0.85 | 0.991 | PASS |
| faithfulness | >= 0.92 | 0.998 | PASS |
| leakage_items | <= 0 | 0.000 | PASS |
| latency_p95_ms | <= 1500 | 298.512 | PASS |

## Failures

- `doc-046` (docs, dave): Where do the shared HTTP helpers live in the monorepo? → abstained but an answer was expected; missing facts: libs/http

Leaking items — Groundwork: none; naive: 26 items.
