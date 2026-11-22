"""Flag f-strings that only parse on Python 3.12+ (same quote reused inside an expression, backslashes in expressions).

Groundwork supports Python 3.11, so CI also runs this on 3.12 to catch PEP 701-only syntax early.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path


def check(path: Path) -> list[str]:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    problems = []
    lines = src.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            seg = ast.get_source_segment(src, node) or ""
            prefix = seg.lstrip("rbfRBF")
            q = prefix[:3] if prefix[:3] in ('"""', "'''") else prefix[:1]
            for v in node.values:
                if isinstance(v, ast.FormattedValue):
                    expr = ast.get_source_segment(src, v.value) or ""
                    if (q and q[0] in expr) or "\\" in expr or "\n" in expr and len(q) == 1:
                        problems.append(f"{path}:{node.lineno}: f-string expression not valid before Python 3.12: {expr[:60]!r}")
    _ = lines
    return problems


def main(roots: list[str]) -> int:
    bad: list[str] = []
    for r in roots:
        for p in Path(r).rglob("*.py"):
            if ".venv" in p.parts or "demo_world" in p.parts:
                continue
            bad.extend(check(p))
    for b in bad:
        print(b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["groundwork", "demo", "scripts", "tests"]))
