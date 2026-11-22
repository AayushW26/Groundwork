"""Docs: Markdown split by heading path; PDFs as page text plus diagram reconstruction.

Diagram reconstruction reads the PDF's drawing operators, not pixels:
  * a rectangle with text inside is a NODE
  * a long line segment whose two ends touch two different boxes is an EDGE
  * the end touched by short segments (the strokes of an arrowhead) is the HEAD -> direction
"""
from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass, field

from groundwork.util import slug


@dataclass
class DocChunk:
    id: str
    kind: str  # doc | pdf_page | pdf_diagram
    heading: str
    text: str
    start_line: int = 0
    end_line: int = 0
    refs: list = field(default_factory=list)


_FENCE = re.compile(r"```[\s\S]*?```")
_BACKTICK = re.compile(r"`([^`\n]+)`")
_CAMEL = re.compile(r"\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+\b")
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")


def extract_refs(text: str) -> list[str]:
    """Backticked identifiers and CamelCase words that may name code symbols."""
    refs: dict[str, None] = {}
    no_fence = _FENCE.sub(" ", text)
    for m in _BACKTICK.finditer(no_fence):
        raw = m.group(1).strip()
        had_call = bool(re.search(r"\(.*?\)\s*$", raw))
        body = re.sub(r"\(.*?\)\s*$", "", raw).split("=")[0].strip()  # `f()` / `NAME = 600`
        if _IDENT.match(body) and (had_call or "." in body or "_" in body or any(c.isupper() for c in body)):
            refs[body] = None
    for m in _CAMEL.finditer(no_fence):
        refs.setdefault(m.group(0), None)
    for block in _FENCE.findall(text):
        for m in _CAMEL.finditer(block):
            refs.setdefault(m.group(0), None)
    return list(refs)


def parse_markdown(path: str, text: str, max_chars: int = 1400) -> list[DocChunk]:
    lines = text.splitlines()
    stack: list[tuple[int, str]] = []
    sections: list[tuple[str, int, list[str], str]] = []  # (heading path, start line, body lines, id slug)
    cur_lines: list[str] = []
    cur_start = 1
    cur_path = ""
    cur_slug = ""
    in_fence = False

    def flush(end_line: int) -> None:
        body = "\n".join(cur_lines).strip()
        if body:
            sections.append((cur_path, cur_start, list(cur_lines), cur_slug))

    for i, ln in enumerate(lines, start=1):
        if ln.strip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", ln)
        if m:
            flush(i - 1)
            level = len(m.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, m.group(2)))
            cur_path = " › ".join(h for _, h in stack)
            cur_slug = slug(" ".join(h for _, h in (stack[1:] if len(stack) > 1 else stack)))
            cur_lines = []
            cur_start = i
        else:
            cur_lines.append(ln)
    flush(len(lines))

    chunks: list[DocChunk] = []
    seen_ids: dict[str, int] = {}
    for heading, start, body_lines, hslug in sections:
        body = "\n".join(body_lines).strip("\n")
        pieces = _split_paragraphs(body, max_chars)
        for k, piece in enumerate(pieces):
            base = f"{path}#{hslug or 'intro'}"
            cid = base if k == 0 else f"{base}~{k + 1}"
            n = seen_ids.get(cid, 0)
            seen_ids[cid] = n + 1
            if n:
                cid = f"{cid}.{n}"
            full = (heading + "\n" if heading else "") + piece
            chunks.append(DocChunk(cid, "doc", heading, full, start, start + len(body_lines), extract_refs(full)))
    return chunks


def _split_paragraphs(body: str, max_chars: int) -> list[str]:
    if len(body) <= max_chars:
        return [body]
    paras = re.split(r"\n\s*\n", body)
    out: list[str] = []
    cur = ""
    for p in paras:
        if cur and len(cur) + len(p) + 2 > max_chars:
            out.append(cur)
            cur = p
        else:
            cur = (cur + "\n\n" + p) if cur else p
    if cur:
        out.append(cur)
    return out


# ----------------------------------------------------------------------------- PDF
@dataclass
class DiagramNode:
    label: str
    bbox: tuple  # x0, top, x1, bottom


@dataclass
class DiagramEdge:
    src: str
    dst: str
    directed: bool = True


def _dist_to_rect(px: float, py: float, r: tuple) -> float:
    x0, t, x1, b = r
    dx = max(x0 - px, 0, px - x1)
    dy = max(t - py, 0, py - b)
    return math.hypot(dx, dy)


def reconstruct_diagram(page, long_min: float = 40.0, short_max: float = 20.0, tol: float = 4.0):
    words = page.extract_words()
    nodes: list[DiagramNode] = []
    for r in page.rects:
        w, h = r["x1"] - r["x0"], r["bottom"] - r["top"]
        if not (30 <= w <= 400 and 15 <= h <= 200):
            continue
        inside = [wd for wd in words if r["x0"] <= (wd["x0"] + wd["x1"]) / 2 <= r["x1"] and r["top"] <= (wd["top"] + wd["bottom"]) / 2 <= r["bottom"]]
        if not inside:
            continue
        inside.sort(key=lambda wd: (round(wd["top"]), wd["x0"]))
        nodes.append(DiagramNode(" ".join(wd["text"] for wd in inside), (r["x0"], r["top"], r["x1"], r["bottom"])))
    segs = []
    for ln in list(page.lines):
        pts = ln.get("pts") or [(ln["x0"], ln["top"]), (ln["x1"], ln["bottom"])]
        if len(pts) >= 2:
            segs.append((tuple(pts[0]), tuple(pts[-1])))
    long_segs = [s for s in segs if math.dist(*s) >= long_min]
    short_segs = [s for s in segs if math.dist(*s) <= short_max]

    def attach(pt):
        best, bd = None, tol
        for n in nodes:
            d = _dist_to_rect(pt[0], pt[1], n.bbox)
            if d <= bd:
                best, bd = n, d
        return best

    def head_strokes(pt) -> int:
        c = 0
        for a, b in short_segs:
            if math.dist(a, pt) <= 3.5 or math.dist(b, pt) <= 3.5:
                c += 1
        return c

    edges: list[DiagramEdge] = []
    for a, b in long_segs:
        na, nb = attach(a), attach(b)
        if na is None or nb is None or na is nb:
            continue
        ha, hb = head_strokes(a) >= 2, head_strokes(b) >= 2
        if hb and not ha:
            edges.append(DiagramEdge(na.label, nb.label))
        elif ha and not hb:
            edges.append(DiagramEdge(nb.label, na.label))
        elif ha and hb:
            edges.append(DiagramEdge(na.label, nb.label))
            edges.append(DiagramEdge(nb.label, na.label))
        else:
            edges.append(DiagramEdge(na.label, nb.label, directed=False))
    return nodes, edges


@dataclass
class PdfResult:
    chunks: list
    nodes: list
    edges: list


def parse_pdf(path: str, data: bytes) -> PdfResult:
    import pdfplumber

    chunks: list[DocChunk] = []
    all_nodes: list[str] = []
    all_edges: list[DiagramEdge] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for pno, page in enumerate(pdf.pages, start=1):
            text = (page.extract_text() or "").strip()
            nodes, edges = reconstruct_diagram(page)
            if text:
                chunks.append(DocChunk(f"{path}#page-{pno}", "pdf_page", f"page {pno}", f"page {pno}\n{text}",
                                       refs=extract_refs(text)))
            if nodes and edges:
                lines = [f"Architecture diagram (page {pno}).", "Services: " + ", ".join(n.label for n in nodes) + "."]
                for e in edges:
                    lines.append(f"{e.src} calls {e.dst}" if e.directed else f"{e.src} connects to {e.dst}")
                chunks.append(DocChunk(f"{path}#diagram-{pno}", "pdf_diagram", f"diagram page {pno}", "\n".join(lines)))
                all_nodes.extend(n.label for n in nodes)
                all_edges.extend(edges)
    return PdfResult(chunks, all_nodes, all_edges)
