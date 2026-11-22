"""The naive RAG baseline the eval compares against.

800-character windows over EVERY file (no ACL, no redaction), dense top-5 with the same local embedder,
no graph, no tools, no rerank, no verifier. The answer is simply the retrieved windows concatenated, which is
what a naive pipeline hands to its generator. It exists to show what each Groundwork layer buys.
"""
from __future__ import annotations

import io

import numpy as np

from groundwork.index.embeddings import Embedder
from groundwork.ingest import gitutil as G

WINDOW = 800


class NaiveRag:
    def __init__(self, repo, embedder: Embedder, window: int = WINDOW, k: int = 5):
        self.embedder, self.k = embedder, k
        self.windows: list[tuple[str, str]] = []  # (path, text)
        blobs = G.head_blobs(repo)
        contents = G.read_blobs(repo, list(blobs.values()))
        for path, sha in blobs.items():
            raw = contents.get(sha)
            if raw is None:
                continue
            if path.endswith(".pdf"):
                import pdfplumber

                with pdfplumber.open(io.BytesIO(raw)) as pdf:
                    text = "\n".join((p.extract_text() or "") for p in pdf.pages)
            elif path.endswith((".py", ".md", ".yaml", ".txt")):
                text = raw.decode("utf-8", "replace")
            else:
                continue
            for i in range(0, len(text), window):
                seg = text[i:i + window]
                if seg.strip():
                    self.windows.append((path, seg))
        self.matrix = embedder.embed_documents([f"{p}\n{t}" for p, t in self.windows])

    def search(self, question: str, k: int | None = None) -> list[tuple[str, str, float]]:
        q = self.embedder.embed_query(question)
        scores = self.matrix @ q
        idx = np.argsort(-scores)[: k or self.k]
        return [(self.windows[i][0], self.windows[i][1], float(scores[i])) for i in idx]

    def answer(self, question: str) -> dict:
        hits = self.search(question)
        text = "\n\n".join(t for _p, t, _s in hits)
        files = list(dict.fromkeys(p for p, _t, _s in hits))
        return {"answer": text, "abstained": False, "retrieved_files": files, "evidence_full": [t for _p, t, _s in hits], "graph": None}
