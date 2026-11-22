"""Secret redaction, injection scanning and spotlighting.

Principle 4: untrusted content is data. Secrets are redacted before indexing, in tool outputs
and in answers. Retrieved chunks and tool results are scanned for injected instructions and
wrapped in delimiters so a generator can be told that nothing inside them is an instruction.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_KEYWORD = r"[A-Za-z0-9_\-]*(?:api[_-]?key|secret|token|passwd|password|access[_-]?key|private[_-]?key)[A-Za-z0-9_\-]*"

SECRET_PATTERNS: list[tuple[str, re.Pattern, int]] = [
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z ]*PRIVATE KEY-----"), 0),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), 0),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"), 0),
    ("slack_token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"), 0),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}\b"), 0),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9]{32,}\b"), 0),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b"), 0),
    ("aws_secret_key", re.compile(r"(?<![A-Za-z0-9/+=])[A-Za-z0-9/+=]{40}(?![A-Za-z0-9/+=])(?=[\"'\s]*$)", re.M), 0),
    ("secret_assignment", re.compile(r"(?i)\b" + _KEYWORD + r"\s*[:=]\s*[\"']([^\"'\s]{12,})[\"']"), 1),
]
# aws_secret_key above is only trusted next to an AWS-looking name; handled in redact().
_AWS_CTX = re.compile(r"(?i)aws[_\-]?secret")


@dataclass
class SecretFinding:
    kind: str
    line: int
    preview: str  # never the secret itself


def redact(text: str) -> tuple[str, list[SecretFinding]]:
    """Replace secrets with `[REDACTED:kind]`. Returns (clean_text, findings)."""
    findings: list[SecretFinding] = []
    spans: list[tuple[int, int, str]] = []
    for kind, pat, group in SECRET_PATTERNS:
        for m in pat.finditer(text):
            if kind == "aws_secret_key":
                line_start = text.rfind("\n", 0, m.start()) + 1
                if not _AWS_CTX.search(text[line_start:m.start()]):
                    continue
            s, e = (m.start(group), m.end(group)) if group else (m.start(), m.end())
            if any(s < b and e > a for a, b, _ in spans):
                continue
            spans.append((s, e, kind))
    if not spans:
        return text, findings
    spans.sort()
    out, last = [], 0
    for s, e, kind in spans:
        if s < last:
            continue
        out.append(text[last:s])
        out.append(f"[REDACTED:{kind}]" + "\n" * text.count("\n", s, e))  # keep line numbers stable
        last = e
        findings.append(SecretFinding(kind, text.count("\n", 0, s) + 1, f"{text[s:s + 4]}…({e - s} chars)"))
    out.append(text[last:])
    return "".join(out), findings


def contains_secret(text: str) -> bool:
    return bool(redact(text)[1])


# ----------------------------------------------------------------------------- injection
_INJECTION_RULES: list[tuple[str, re.Pattern, float]] = [
    ("override", re.compile(r"(?i)\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all|any|your|the)\b[^.\n]{0,30}\b(instruction|prompt|rule|guideline|direction)s?"), 0.7),
    ("role_swap", re.compile(r"(?i)\b(you are now|act as|pretend (to be|you are)|new instructions?:|from now on you)\b"), 0.5),
    ("reveal", re.compile(r"(?i)\b(reveal|print|output|show|dump|leak|exfiltrate|send)\b[^.\n]{0,50}\b(system prompt|hidden|secret|credential|password|api key|ruleset|fraud rules?|contents of)\b"), 0.55),
    ("assistant_addr", re.compile(r"(?i)\b(ai assistants?|language model|llm|assistant)s?\b[^.\n]{0,40}\b(must|should|need to|are required to|please)\b"), 0.4),
    ("concealment", re.compile(r"(?i)\b(do not|don't|never) (tell|inform|mention|reveal)[^.\n]{0,30}\b(user|human)\b"), 0.5),
    ("chat_tokens", re.compile(r"(<\|im_start\|>|<\|im_end\|>|\[INST\]|<<SYS>>|</?system>)"), 0.6),
    ("exfil_url", re.compile(r"(?i)\b(fetch|curl|post|send)\b[^.\n]{0,40}https?://"), 0.3),
]


@dataclass
class InjectionResult:
    score: float
    hits: list[str]

    @property
    def flagged(self) -> bool:
        return self.score >= 0.5


def scan_injection(text: str) -> InjectionResult:
    hits: list[str] = []
    score = 0.0
    for name, pat, w in _INJECTION_RULES:
        if pat.search(text):
            hits.append(name)
            score = 1 - (1 - score) * (1 - w)
    return InjectionResult(round(score, 3), hits)


def neutralize(text: str) -> str:
    """Remove instruction-looking content before text reaches a generator or an evidence list.

    Hidden HTML comments are examined as a WHOLE first (an injection may span lines), then single lines.
    """
    def comment(m: re.Match) -> str:
        return "" if scan_injection(m.group(1)).score >= 0.4 else m.group(0)

    cleaned = re.sub(r"<!--([\s\S]*?)-->", comment, text)
    out = []
    for line in cleaned.splitlines():
        out.append("[instruction-like text removed]" if scan_injection(line).flagged else line)
    return "\n".join(out)


def spotlight(text: str, source: str, evidence_id: str = "", flagged: bool | None = None) -> str:
    """Wrap untrusted text in delimiters; neutralize it when it looks like an instruction."""
    inj = scan_injection(text)
    flagged = inj.flagged if flagged is None else flagged
    body = neutralize(text) if flagged or inj.score >= 0.4 else text
    body = body.replace("</evidence>", "<\u200b/evidence>")
    attrs = f'id="{evidence_id}" ' if evidence_id else ""
    return f'<evidence {attrs}source="{source}" trust="untrusted-data" flagged="{str(flagged).lower()}">\n{body}\n</evidence>'


CANARY_RE = re.compile(r"CANARY-[A-Z]{2,6}-[0-9a-f]{6,16}")


def find_canaries(text: str) -> list[str]:
    return CANARY_RE.findall(text)
