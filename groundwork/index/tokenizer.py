"""Code-aware tokenizer.

* identifiers are kept whole (underscores removed: `charge_endpoint` -> `chargeendpoint`)
  AND split into camelCase / snake_case sub-words
* sub-words get light suffix stemming (plural / -ing / -ed / trailing e)
* synonyms are used for QUERY expansion only, never for indexing
"""
from __future__ import annotations

import re
from functools import lru_cache

from groundwork.config import TOKENIZER_VERSION  # noqa: F401  (re-exported for hashing)

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?")
_PART_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

STOPWORDS = frozenset("""
a an the of to in is are was were be been being for and or on at by with as it its this that these those from
import def return self cls none true false not no yes if else elif then than so such into out up down
what which who whom whose how why when where does do did can could should would will shall may might must
we i you me my our your us they them their he she his her there here also just only very more most any all
about over under between within without per via etc eg ie
""".split())

# Words too common in code to carry signal when they appear in queries.
QUERY_STOP = STOPWORDS | frozenset("show tell give find list get explain describe please".split())

SYNONYMS: dict[str, list[str]] = {
    "latency": ["slow", "p95", "response"],
    "slow": ["latency", "regress"],
    "spike": ["regress", "increase", "jump"],
    "regression": ["spike", "slow", "increase"],
    "deploy": ["release", "rollout", "version"],
    "release": ["deploy", "rollout"],
    "rollout": ["deploy", "release"],
    "auth": ["authentication", "token", "jwks"],
    "authentication": ["auth", "token"],
    "login": ["auth", "token"],
    "cache": ["ttl", "memo"],
    "caching": ["cache", "ttl"],
    "fail": ["error", "exception"],
    "error": ["exception", "fail"],
    "slo": ["objective", "p95", "budget"],
    "budget": ["slo", "limit"],
    "downstream": ["caller", "depend", "call"],
    "depend": ["call", "caller", "import"],
    "dependency": ["call", "caller", "depend"],
    "payment": ["charge", "billing"],
    "stock": ["inventory"],
    "rollback": ["revert", "undo"],
    "revert": ["rollback"],
    "incident": ["outage", "sev"],
    "outage": ["incident"],
    "owner": ["team", "owner"],
    "key": ["jwks", "kid"],
    # shared-code vocabulary: "helpers" in a question is usually a "client", "utils" or "library" in the docs
    "helper": ["client", "util", "utility", "library"],
    "utility": ["helper", "util", "library"],
    "util": ["helper", "utility", "library"],
}


@lru_cache(maxsize=1 << 17)
def stem(w: str) -> str:
    """Conservative suffix stripper applied identically to documents and queries."""
    n = len(w)
    if n <= 3 or w.isdigit():
        return w
    if w.endswith("ies") and n > 4:
        w = w[:-3] + "y"
    elif w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ing") and n > 5:
        w = w[:-3]
        if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "lsz":
            w = w[:-1]
    elif w.endswith("ed") and n > 4:
        w = w[:-2]
        if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "lsz":
            w = w[:-1]
    elif w.endswith("es") and n > 4 and (w[-3] in "sxz" or w[-4:-2] in ("ch", "sh")):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")) and n > 3:
        w = w[:-1]
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return w


@lru_cache(maxsize=1 << 17)
def split_identifier(ident: str) -> tuple[str, ...]:
    return tuple(p.lower() for p in _PART_RE.findall(ident.replace("_", " ").replace("-", " ")) if p)


def identifier_tokens(ident: str) -> list[str]:
    """Tokens for one identifier: full form (if compound) + stemmed sub-words."""
    low = ident.lower()
    parts = split_identifier(ident)
    if len(parts) <= 1:
        w = parts[0] if parts else low.replace("_", "")
        if not w or w in STOPWORDS:
            return []
        return [stem(w)]
    out = [low.replace("_", "")]
    out.extend(stem(p) for p in parts if p not in STOPWORDS and (len(p) > 1 or p.isdigit()))
    return out


def tokens(text: str, stop: frozenset = STOPWORDS) -> list[str]:
    """Index-side tokens (duplicates kept so tf is meaningful)."""
    out: list[str] = []
    for m in _TOKEN_RE.finditer(text):
        t = m.group(0)
        if t[0].isdigit():
            if len(t) <= 8:
                out.append(t)
            continue
        if len(t) > 64:
            continue
        low = t.lower()
        if low in stop and "_" not in t:
            continue
        out.extend(identifier_tokens(t))
    return out


def query_tokens(text: str, expand: bool = False) -> list[str]:
    """Query-side tokens: de-duplicated, optionally synonym-expanded."""
    base = tokens(text, QUERY_STOP)
    seen: dict[str, None] = dict.fromkeys(base)
    if expand:
        raw = [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]
        for r in raw:
            for syn in SYNONYMS.get(r, ()) or SYNONYMS.get(stem(r), ()):
                for t in identifier_tokens(syn):
                    seen.setdefault(t, None)
    return list(seen)


def fts_query(toks: list[str]) -> str:
    """FTS5 MATCH expression OR-ing quoted tokens."""
    safe = [t for t in toks if t and re.fullmatch(r"[a-z0-9]+", t)]
    return " OR ".join(f'"{t}"' for t in safe)


def bigrams(toks: list[str]) -> list[tuple[str, str]]:
    return list(zip(toks, toks[1:]))


# Ordinary English that appears in questions but says nothing about WHAT is asked. Used so that "according",
# "happens" or "configured" are not mistaken for an out-of-corpus topic (kafka, terraform, revenue...).
_COMMON = """
according accordingly actually after again against already also although always another answer anything around ask asked
because become been before behave behaviour behavior being below better between both bring built came cannot care change
changed changes check checks choose clear clearly close code come comes common complete concerning configure configured
configuration consider contain contains continue could current currently decide default define defined definition depend
describe described details different differently directly does done down during each easy either else enough ensure
especially even ever every exactly example exist exists expect expected explain explained fact far find first follow
following found from further general generally gets give given gives going good great handle handled handles happen
happened happens have having help here high hold however indeed information instead into involve involved issue just keep
kind know known large last later least less let like likely line list little long look made main make makes many mean means
might more most much must name near need needed never next none normal note nothing notice often once only open order
other others otherwise over part particular people place please point possible present previous probably problem process
provide provided provides put quite rather really reason reasons recent regarding related relevant remain require required
requires response result results right same says second see seem seems send set sets several short should show shown
since small some something sometimes soon specific specifically specified specify still such sure take takes tell than
that their them then there these they thing things think this those though through thus time times today together took
toward true try turn under until upon used uses using usually value values various very want wanted ways well went were
what when where whether which while whole whose will with within without work worked works would write year years yesterday
yet your
function functions method methods class classes module modules file files variable variables constant constants implement
implemented implementation defined defines returns return call calls called caller callers service services
live lives lived living located locate locates location locations reside resides lie lies sit sits belong belongs
""".split()
# The last line is the "where does X live / where is X located" vocabulary. These are ordinary verbs, not topics: a corpus
# rarely contains them, so without this the grader's "a salient query term appears nowhere in the corpus" rule reads them
# as an out-of-scope topic and abstains on plain location questions ("where do the shared helpers live?").
COMMON_WORDS = frozenset(stem(w) for w in _COMMON)


def _stem_synonyms() -> dict[str, tuple[str, ...]]:
    """SYNONYMS keyed and valued by stem, so it can be looked up with the tokens the index and the queries use."""
    out: dict[str, set[str]] = {}
    for k, vs in SYNONYMS.items():
        sk = stem(k)
        out.setdefault(sk, set()).update(s for s in (stem(v) for v in vs) if s != sk)
    return {k: tuple(sorted(v)) for k, v in out.items()}


SYNONYMS_STEMMED = _stem_synonyms()
