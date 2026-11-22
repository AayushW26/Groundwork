"""Optional Ragas adapter: an independent LLM judge for faithfulness / answer relevancy.

Groundwork's own verifier is deterministic and gates CI, but a system should not grade itself alone. When `ragas`
is installed AND a judge key exists (OPENAI_API_KEY or ANTHROPIC_API_KEY), `groundwork eval --llm` also scores the
answers with Ragas >= 0.4.3. With no key this is a no-op (the offline eval never needs it).
This adapter has not been exercised in the build environment (no key); treat it as a thin integration to validate.
"""
from __future__ import annotations

import os


def maybe_run(items, results: dict) -> dict | None:
    if not (os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")):
        print("ragas: no judge key present; skipping")
        return None
    try:
        from ragas import EvaluationDataset, evaluate
        from ragas.metrics import Faithfulness, ResponseRelevancy
    except ImportError:
        print("ragas: not installed (pip install 'groundwork[ragas]'); skipping")
        return None
    rows = []
    for it in items:
        r = results[it.id]
        if r.get("abstained") or not r.get("evidence_full"):
            continue
        rows.append({"user_input": it.question, "response": r["answer"], "retrieved_contexts": r["evidence_full"][:12]})
    if not rows:
        return None
    ds = EvaluationDataset.from_list(rows)
    scores = evaluate(ds, metrics=[Faithfulness(), ResponseRelevancy()])
    return {"n": len(rows), "scores": {k: float(v) for k, v in scores._repr_dict.items()} if hasattr(scores, "_repr_dict") else str(scores)}
