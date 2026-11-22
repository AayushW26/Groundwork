"""Embedding providers behind one interface.

* `LocalHashEmbedder`  signed feature hashing, 768 dims, deterministic, zero dependencies (default)
* `VoyageEmbedder`     voyage-code-4 (code-specific, symptom -> code), when VOYAGE_API_KEY is set
* `OpenAIEmbedder`     text-embedding-3-large, when OPENAI_API_KEY is set

`name` goes into every chunk's content hash, so switching provider re-embeds exactly once.
"""
from __future__ import annotations

import math
import os
import re
import zlib
from functools import lru_cache

import numpy as np

from groundwork.config import EMBED_DIM
from groundwork.index.tokenizer import QUERY_STOP, STOPWORDS, SYNONYMS, identifier_tokens, stem

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?")


@lru_cache(maxsize=1 << 18)
def _slot(feature: str, dim: int) -> tuple[int, float]:
    h = zlib.crc32(feature.encode("utf-8"))
    return h % dim, 1.0 if (h >> 17) & 1 else -1.0


class Embedder:
    name = "base"
    dim = EMBED_DIM

    def embed_documents(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class LocalHashEmbedder(Embedder):
    """Signed feature hashing over identifier-aware word tokens plus character 4-grams.

    Word features capture lexical overlap (with camelCase/snake_case sub-words and light stemming);
    4-grams of identifiers make `TokenValidator` close to `token validator` and to typos.
    """

    name = "local-hash-v1"

    def __init__(self, dim: int = EMBED_DIM, ngram_weight: float = 0.35):
        self.dim = dim
        self.ngram_weight = ngram_weight

    def features(self, text: str, query: bool = False) -> dict[str, float]:
        stop = QUERY_STOP if query else STOPWORDS
        feats: dict[str, float] = {}
        for m in _TOKEN_RE.finditer(text):
            t = m.group(0)
            if t[0].isdigit():
                if len(t) <= 8:
                    feats["w:" + t] = feats.get("w:" + t, 0.0) + 1.0
                continue
            if len(t) > 64 or (t.lower() in stop and "_" not in t):
                continue
            toks = identifier_tokens(t)
            for tok in toks:
                feats["w:" + tok] = feats.get("w:" + tok, 0.0) + 1.0
            if toks:
                full = toks[0] if len(toks) > 1 else t.lower().replace("_", "")
                if len(full) >= 5:
                    grams = {full[i:i + 4] for i in range(0, min(len(full) - 3, 40))}
                    for g in grams:
                        feats["g:" + g] = feats.get("g:" + g, 0.0) + self.ngram_weight
        return feats

    def _vec(self, text: str, query: bool = False) -> np.ndarray:
        feats = self.features(text, query)
        if not feats:
            return np.zeros(self.dim, dtype=np.float32)
        idx = np.empty(len(feats), dtype=np.int64)
        val = np.empty(len(feats), dtype=np.float64)
        for i, (f, w) in enumerate(feats.items()):
            slot, sign = _slot(f, self.dim)
            idx[i] = slot
            val[i] = sign * (1.0 + math.log(w) if w >= 1.0 else w)
        v = np.bincount(idx, weights=val, minlength=self.dim).astype(np.float32)
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        # Expand with synonyms so symptom-style queries land near the named concept.
        extra = []
        for m in _TOKEN_RE.finditer(text):
            low = m.group(0).lower()
            for s in SYNONYMS.get(low, ())[:2]:
                extra.append(s)
        return self._vec(text + " " + " ".join(extra), query=True)


class _HttpEmbedder(Embedder):
    url = ""
    key_env = ""
    batch = 64

    def __init__(self, api_key: str | None = None, client=None):
        import httpx

        self.api_key = api_key or os.environ.get(self.key_env, "")
        self.client = client or httpx.Client(timeout=60.0)

    def _post(self, payload: dict) -> list[list[float]]:  # pragma: no cover - overridden
        raise NotImplementedError

    def _embed(self, texts: list[str], kind: str) -> np.ndarray:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            out.extend(self._post(self._payload(texts[i:i + self.batch], kind)))
        a = np.asarray(out, dtype=np.float32)
        n = np.linalg.norm(a, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return a / n

    def _payload(self, texts: list[str], kind: str) -> dict:  # pragma: no cover
        raise NotImplementedError

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "document")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], "query")[0]


class VoyageEmbedder(_HttpEmbedder):
    """voyage-code-4: code-specific, trained on issue-fixing PRs; shares the Voyage 4 embedding space."""

    url = "https://api.voyageai.com/v1/embeddings"
    key_env = "VOYAGE_API_KEY"
    batch = 96

    def __init__(self, model: str | None = None, dim: int = 1024, api_key: str | None = None, client=None):
        super().__init__(api_key, client)
        self.model = model or os.environ.get("GROUNDWORK_VOYAGE_MODEL", "voyage-code-4")
        self.dim = dim
        self.name = f"voyage:{self.model}:{dim}"

    def _payload(self, texts, kind):
        return {"input": texts, "model": self.model, "input_type": kind, "output_dimension": self.dim}

    def _post(self, payload):
        r = self.client.post(self.url, json=payload, headers={"Authorization": f"Bearer {self.api_key}"})
        r.raise_for_status()
        return [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]


class OpenAIEmbedder(_HttpEmbedder):
    url = "https://api.openai.com/v1/embeddings"
    key_env = "OPENAI_API_KEY"
    batch = 128

    def __init__(self, model: str = "text-embedding-3-large", dim: int = 1024, api_key: str | None = None, client=None):
        super().__init__(api_key, client)
        self.model = model
        self.dim = dim
        self.name = f"openai:{model}:{dim}"

    def _payload(self, texts, kind):
        return {"input": texts, "model": self.model, "dimensions": self.dim}

    def _post(self, payload):
        r = self.client.post(self.url, json=payload, headers={"Authorization": f"Bearer {self.api_key}"})
        r.raise_for_status()
        return [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]


def get_embedder(kind: str | None = None) -> Embedder:
    """Managed provider when a key is present, otherwise the local deterministic embedder."""
    kind = (kind or os.environ.get("GROUNDWORK_EMBEDDER") or "auto").lower()
    if kind == "local":
        return LocalHashEmbedder()
    if kind in ("voyage", "auto") and os.environ.get("VOYAGE_API_KEY"):
        return VoyageEmbedder()
    if kind in ("openai", "auto") and os.environ.get("OPENAI_API_KEY"):
        return OpenAIEmbedder()
    return LocalHashEmbedder()
