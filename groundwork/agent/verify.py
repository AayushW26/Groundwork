"""Claim-level verifier (deterministic, offline).

A CLAIM is any cited line/sentence, or any line containing numbers. For each claim:
  1. citation validity   every cited id exists
  2. numeric grounding   every number appears in the cited evidence (ISO timestamps normalized, SHAs ignored)
  3. lexical support     >= 0.34 of the claim's content tokens appear in the cited evidence
"Recommended actions" and "Access note" are exempt (they are advice and a permissions notice, not facts).
Unsupported claims are STRUCK from the answer. faithfulness = supported / total claims (before striking).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from groundwork.index.tokenizer import STOPWORDS, tokens

LEXICAL_MIN = 0.34
EXEMPT = ("recommended actions", "access note")

CITE_RE = re.compile(r"\[(E\d+(?:\s*,\s*E\d+)*)\]")
EMPTY_LINE = re.compile(r"^\s*(?:[-*•]|\d+[.)])?\s*(?:\[E\d+(?:\s*,\s*E\d+)*\]\s*)*$")
ISO_RE = re.compile(r"(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2})(?::\d{2}(?:\.\d+)?)?)?\s*(?:Z|UTC)?")
SHA_RE = re.compile(r"\b[0-9a-f]{7,40}\b")
NUM_RE = re.compile(r"(?<![\w.\-/])[+\-−]?\d[\d,]*(?:\.\d+)?")
SENT_SPLIT = re.compile(r"(?<=[.!?])(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\b\d\.)\s+(?=[A-Z`(*]|\[(?!E\d))|(?<=\])\s+(?=[A-Z`(*])")


@dataclass
class Claim:
    text: str
    cites: list
    supported: bool = True
    reasons: list = field(default_factory=list)
    section: str = ""
    support: float = 1.0

    def as_dict(self) -> dict:
        return {"claim": self.text, "cites": self.cites, "supported": self.supported, "reasons": self.reasons, "support": round(self.support, 2)}


@dataclass
class VerifyResult:
    text: str
    claims: list
    faithfulness: float
    struck: list

    @property
    def n_claims(self) -> int:
        return len(self.claims)


def normalize(text: str) -> tuple[str, set[str]]:
    """Return (text with ISO timestamps removed, set of canonical ISO tokens)."""
    isos: set[str] = set()

    def sub(m):
        d, t = m.group(1), m.group(2)
        isos.add(f"{d}T{t}" if t else d)
        if t:
            isos.add(d)
        return " "

    return ISO_RE.sub(sub, text), isos


def numbers_of(text: str) -> tuple[list[float], set[str]]:
    t, isos = normalize(text)
    t = SHA_RE.sub(" ", t)
    t = re.sub(r"(?<=\d)-(?=\d)", " ", t)  # ranges like 21-28 become two numbers
    t = re.sub(r"\bRFC-?\d+|\bINC-?\d+|\bSEC-?\d+|\bCANARY-[A-Z0-9-]+", " ", t)
    out = []
    for m in NUM_RE.finditer(t):
        s = m.group(0).replace(",", "").replace("−", "-").lstrip("+-")
        try:
            out.append(float(s))
        except ValueError:
            continue
    return out, isos


def _decimals(s: float) -> int:
    txt = f"{s:.6f}".rstrip("0")
    return len(txt.split(".")[1]) if "." in txt else 0


def _grounded(n: float, evidence_nums: set[float]) -> bool:
    for e in evidence_nums:
        tol = 0.5 * 10 ** (-_decimals(n)) + 1e-9
        if abs(n - e) <= tol:
            return True
    return False


def _clean(claim: str) -> str:
    c = CITE_RE.sub(" ", claim)
    c = re.sub(r"[|`*_>#]", " ", c)
    return re.sub(r"\s+", " ", c).strip()


def split_claims(answer: str) -> list[tuple[int, str, str]]:
    """[(line_index, claim_text, section)] for everything that could be a claim."""
    out = []
    section = ""
    in_table_header = False
    for i, line in enumerate(answer.splitlines()):
        s = line.strip()
        if not s:
            in_table_header = False
            continue
        if s.startswith("#"):
            section = s.lstrip("#").strip().lower()
            continue
        if re.match(r"^\|?\s*:?-{2,}", s):  # table separator
            continue
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            prev = answer.splitlines()[i + 1].strip() if i + 1 < len(answer.splitlines()) else ""
            if re.match(r"^\|?\s*:?-{2,}", prev):  # header row
                continue
            out.append((i, " | ".join(cells), section))
            continue
        body = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", s)
        groups = {m.group(1).replace(" ", "") for m in CITE_RE.finditer(body)}
        if len(groups) <= 1:
            out.append((i, body, section))  # a cited line is one claim (spec); the citation covers the whole line
            continue
        for seg in SENT_SPLIT.split(body):  # several citation groups: each sentence stands on its own evidence
            seg = seg.strip()
            if seg:
                out.append((i, seg, section))
    return out


def verify(answer: str, evidence: dict) -> VerifyResult:
    """evidence: {id: Evidence-like with .text/.title/.source}"""
    ev_tokens: dict[str, set[str]] = {}
    ev_nums: dict[str, tuple[set[float], set[str]]] = {}

    def prep(eid: str) -> None:
        if eid in ev_tokens or eid not in evidence:
            return
        e = evidence[eid]
        blob = f"{e.title}\n{e.source}\n{e.text}"
        ev_tokens[eid] = set(tokens(blob))
        nums, isos = numbers_of(blob)
        ev_nums[eid] = (set(nums), isos)

    claims: list[Claim] = []
    for _i, text, section in split_claims(answer):
        if any(section.startswith(x) for x in EXEMPT):
            continue
        cites = sorted({c.strip() for m in CITE_RE.finditer(text) for c in m.group(1).split(",")})
        nums, isos = numbers_of(_clean(text))
        if not cites and not nums and not isos:
            continue  # connective prose, not a claim
        cl = Claim(text, cites, section=section)
        for c in cites:
            prep(c)
        valid = [c for c in cites if c in evidence]
        if not cites:
            cl.supported, cl.support = False, 0.0
            cl.reasons.append("numeric claim without a citation")
        elif len(valid) != len(cites):
            cl.supported = False
            cl.reasons.append("cites unknown evidence id: " + ", ".join(sorted(set(cites) - set(valid))))
        else:
            union_nums: set[float] = set().union(*[ev_nums[c][0] for c in valid])
            union_iso: set[str] = set().union(*[ev_nums[c][1] for c in valid])
            union_tok: set[str] = set().union(*[ev_tokens[c] for c in valid])
            bad = [n for n in nums if not _grounded(n, union_nums)]
            if bad:
                cl.supported = False
                cl.reasons.append("numbers not in cited evidence: " + ", ".join(f"{b:g}" for b in bad))
            bad_iso = [x for x in isos if x not in union_iso and not any(u.startswith(x) for u in union_iso)]
            if bad_iso:
                cl.supported = False
                cl.reasons.append("timestamps not in cited evidence: " + ", ".join(bad_iso))
            toks = {t for t in tokens(_clean(text)) if t not in STOPWORDS and not t.replace(".", "").isdigit()}
            if toks:
                cl.support = len(toks & union_tok) / len(toks)
                if cl.support < LEXICAL_MIN:
                    cl.supported = False
                    cl.reasons.append(f"lexical support {cl.support:.2f} < {LEXICAL_MIN}")
        claims.append(cl)

    struck = [c for c in claims if not c.supported]
    total = len(claims)
    faith = (total - len(struck)) / total if total else 1.0
    text = answer
    if struck:
        kill = {c.text for c in struck}
        kept = []
        lines = answer.splitlines()
        for i, line in enumerate(lines):
            s = line.strip()
            if s.startswith("|") and any(k in " | ".join(c.strip() for c in s.strip("|").split("|")) for k in kill):
                continue
            new = line
            for k in kill:
                if k in new:
                    new = new.replace(k, "").rstrip()
            if line.strip() and EMPTY_LINE.match(new):
                continue  # nothing but a list marker and/or dangling citation is left
            kept.append(new)
        text = "\n".join(kept)
    return VerifyResult(text, claims, round(faith, 4), struck)
