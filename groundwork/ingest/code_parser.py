"""Tree-sitter code parser (Python-deep).

`parse_python(path, source)` returns a `ModuleInfo`:
  * symbols  module / class / method / function / constant (chunk boundaries)
  * imports, module-variable types (`x = Cls()`), `self.attr` types (from `Cls()`, `a or Cls()`,
    annotated parameters), parameter/local types, and raw calls

Resolution of calls into graph edges lives in `callgraph.py`. Other languages get AST-free
window chunking (`generic_chunks`) until a SCIP indexer is plugged in.
"""
from __future__ import annotations

import re
import threading
from dataclasses import asdict, dataclass, field

_local = threading.local()


def _parser():
    p = getattr(_local, "parser", None)
    if p is None:
        from tree_sitter_language_pack import get_parser

        p = get_parser("python")
        _local.parser = p
    return p


UPPER_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")


@dataclass
class Symbol:
    id: str
    kind: str  # module | class | method | function | constant
    name: str
    qualname: str
    path: str
    start_line: int
    end_line: int
    signature: str = ""
    docstring: str = ""
    parent: str = ""  # enclosing class qualname
    text: str = ""
    decorators: list = field(default_factory=list)
    methods: list = field(default_factory=list)  # class: method signatures


@dataclass
class RawCall:
    scope: str  # symbol id of the enclosing function/method/module
    chain: list  # ["self", "validator", "validate"] ; first item may end with "()"
    line: int


@dataclass
class ModuleInfo:
    path: str
    module_name: str
    symbols: list = field(default_factory=list)
    imports: dict = field(default_factory=dict)  # local -> {"module": str, "name": str|None}
    module_vars: dict = field(default_factory=dict)  # var -> type name
    class_attr_types: dict = field(default_factory=dict)  # class qualname -> {attr: type}
    local_types: dict = field(default_factory=dict)  # symbol id -> {var: type}
    param_types: dict = field(default_factory=dict)  # symbol id -> {param: type}
    bases: dict = field(default_factory=dict)  # class qualname -> [base names]
    calls: list = field(default_factory=list)
    module_doc: str = ""
    lines: int = 0

    def to_json(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_json(cls, d: dict) -> "ModuleInfo":
        mi = cls(path=d["path"], module_name=d["module_name"])
        mi.symbols = [Symbol(**s) for s in d["symbols"]]
        mi.imports = d["imports"]
        mi.module_vars = d["module_vars"]
        mi.class_attr_types = d["class_attr_types"]
        mi.local_types = d["local_types"]
        mi.param_types = d["param_types"]
        mi.bases = d["bases"]
        mi.calls = [RawCall(**c) for c in d["calls"]]
        mi.module_doc = d.get("module_doc", "")
        mi.lines = d.get("lines", 0)
        return mi


def module_name_for(path: str) -> str:
    p = path[:-3] if path.endswith(".py") else path
    parts = p.split("/")
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


# ----------------------------------------------------------------------------- node helpers
def _t(node, src: bytes) -> str:
    return src[node.start_byte:node.end_byte].decode("utf-8", "replace")


def _unwrap(node):
    """Some grammar versions wrap simple statements in `expression_statement`, some do not."""
    if node.type == "expression_statement" and node.named_child_count == 1:
        return node.named_children[0]
    return node


def _same(a, b) -> bool:
    return a is not None and b is not None and a.start_byte == b.start_byte and a.end_byte == b.end_byte


def _docstring(body, src: bytes) -> str:
    if body is None or body.named_child_count == 0:
        return ""
    s = _unwrap(body.named_children[0])
    if s.type not in ("string", "concatenated_string"):
        return ""
    raw = _t(s, src).strip()
    m = re.match(r'^[rRbBuUfF]*("""|\'\'\'|"|\')([\s\S]*)\1$', raw)
    text = m.group(2) if m else raw
    return "\n".join(ln.strip() for ln in text.strip().splitlines()).strip()


def _attr_chain(node, src: bytes) -> list[str] | None:
    """`a.b.c` -> ["a","b","c"]; `Cls().m` -> ["Cls()","m"]; None when not a simple chain."""
    if node.type == "identifier":
        return [_t(node, src)]
    if node.type == "attribute":
        obj = node.child_by_field_name("object")
        attr = node.child_by_field_name("attribute")
        if obj is None or attr is None:
            return None
        base = _attr_chain(obj, src)
        if base is None:
            return None
        return base + [_t(attr, src)]
    if node.type == "call":
        fn = node.child_by_field_name("function")
        inner = _attr_chain(fn, src) if fn is not None else None
        if inner and len(inner) >= 1:
            return [".".join(inner) + "()"]
        return None
    return None


def _type_names(node, src: bytes) -> list[str]:
    """Class-like names mentioned by an annotation: `A | None`, `Optional[A]`, `"A"`, `mod.A`."""
    if node is None:
        return []
    t = node.type
    if t == "type":
        return [n for c in node.named_children for n in _type_names(c, src)]
    if t == "identifier":
        name = _t(node, src)
        return [] if name == "None" else [name]
    if t == "attribute":
        ch = _attr_chain(node, src)
        return [".".join(ch)] if ch else []
    if t in ("binary_operator", "union_type"):
        return [n for c in node.named_children for n in _type_names(c, src)]
    if t == "string":
        inner = _t(node, src).strip("\"' ")
        return [inner] if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", inner) else []
    if t == "subscript":
        value = node.child_by_field_name("value")
        base = _t(value, src) if value is not None else ""
        subs = [c for c in node.named_children if c is not value]
        if base.split(".")[-1] in ("Optional", "Union", "Annotated", "Final", "ClassVar"):
            return [n for c in subs for n in _type_names(c, src)]
        return []
    if t == "generic_type":
        return []
    return []


def _call_type(node, src: bytes) -> str | None:
    """The class a value expression constructs: `Cls(...)`, `a or Cls(...)`, `x if c else Cls()`."""
    if node is None:
        return None
    if node.type == "call":
        fn = node.child_by_field_name("function")
        ch = _attr_chain(fn, src) if fn is not None else None
        if ch:
            last = ch[-1]
            if last[:1].isupper():
                return ".".join(ch)
        return None
    if node.type in ("boolean_operator", "conditional_expression", "parenthesized_expression", "await"):
        for c in node.named_children:
            r = _call_type(c, src)
            if r:
                return r
    return None


def _params(fn_node, src: bytes) -> dict[str, str]:
    out: dict[str, str] = {}
    params = fn_node.child_by_field_name("parameters")
    if params is None:
        return out
    for p in params.named_children:
        if p.type in ("typed_parameter", "typed_default_parameter"):
            name = None
            for c in p.named_children:
                if c.type == "identifier":
                    name = _t(c, src)
                    break
                if c.type in ("list_splat_pattern", "dictionary_splat_pattern"):
                    break
            ty = p.child_by_field_name("type")
            names = _type_names(ty, src)
            if name and names:
                out[name] = names[0]
    return out


class _Walker:
    def __init__(self, path: str, src: bytes):
        self.path = path
        self.src = src
        self.lines = src.decode("utf-8", "replace").splitlines()
        self.mi = ModuleInfo(path=path, module_name=module_name_for(path), lines=len(self.lines))
        self.used_ids: set[str] = set()

    def sym_id(self, qual: str, line: int) -> str:
        sid = f"{self.path}::{qual}"
        if sid in self.used_ids:
            sid = f"{sid}@{line}"
        self.used_ids.add(sid)
        return sid

    def text_of_lines(self, start: int, end: int) -> str:
        return "\n".join(self.lines[start - 1:end])

    # ---- imports
    def handle_import(self, node) -> None:
        src = self.src
        if node.type == "import_statement":
            for c in node.named_children:
                if c.type == "dotted_name":
                    name = _t(c, src)
                    self.mi.imports[name.split(".")[0]] = {"module": name.split(".")[0], "name": None, "full": name}
                elif c.type == "aliased_import":
                    nm = c.child_by_field_name("name")
                    al = c.child_by_field_name("alias")
                    if nm is not None and al is not None:
                        self.mi.imports[_t(al, src)] = {"module": _t(nm, src), "name": None}
        elif node.type == "import_from_statement":
            mod_node = node.child_by_field_name("module_name")
            mod = _t(mod_node, src) if mod_node is not None else ""
            if mod.startswith("."):
                mod = self._abs_relative(mod)
            for c in node.named_children:
                if _same(c, mod_node):
                    continue
                if c.type == "dotted_name":
                    n = _t(c, src)
                    self.mi.imports[n] = {"module": mod, "name": n}
                elif c.type == "aliased_import":
                    nm = c.child_by_field_name("name")
                    al = c.child_by_field_name("alias")
                    if nm is not None:
                        self.mi.imports[_t(al, src) if al is not None else _t(nm, src)] = {"module": mod, "name": _t(nm, src)}

    def _abs_relative(self, mod: str) -> str:
        dots = len(mod) - len(mod.lstrip("."))
        rest = mod.lstrip(".")
        pkg = self.mi.module_name.split(".")
        if not self.path.endswith("__init__.py"):
            pkg = pkg[:-1]
        if dots > 1:
            pkg = pkg[: len(pkg) - (dots - 1)] if len(pkg) >= dots - 1 else []
        return ".".join([p for p in pkg + ([rest] if rest else []) if p])

    # ---- calls
    def collect_calls(self, node, scope: str, local_types: dict, param_types: dict) -> None:
        stack = [node]
        src = self.src
        while stack:
            n = stack.pop()
            if n.type == "call":
                fn = n.child_by_field_name("function")
                ch = _attr_chain(fn, src) if fn is not None else None
                if ch:
                    self.mi.calls.append(RawCall(scope, ch, n.start_point[0] + 1))
            elif n.type == "assignment":
                left = n.child_by_field_name("left")
                right = n.child_by_field_name("right")
                ann = n.child_by_field_name("type")
                if left is not None and left.type == "identifier":
                    name = _t(left, src)
                    ty = None
                    if ann is not None:
                        names = _type_names(ann, src)
                        ty = names[0] if names else None
                    if ty is None and right is not None:
                        ty = _call_type(right, src)
                    if ty:
                        local_types[name] = ty
            for c in n.children:
                stack.append(c)

    # ---- self.attr types
    def collect_attr_types(self, fn_node, cls_qual: str, param_types: dict) -> None:
        src = self.src
        table = self.mi.class_attr_types.setdefault(cls_qual, {})
        stack = [fn_node]
        while stack:
            n = stack.pop()
            if n.type == "assignment":
                left = n.child_by_field_name("left")
                right = n.child_by_field_name("right")
                ann = n.child_by_field_name("type")
                ch = _attr_chain(left, src) if left is not None and left.type == "attribute" else None
                if ch and len(ch) == 2 and ch[0] == "self":
                    attr = ch[1]
                    ty = None
                    if ann is not None:
                        names = _type_names(ann, src)
                        ty = names[0] if names else None
                    if ty is None and right is not None:
                        ty = _call_type(right, src)
                        if ty is None:
                            ids = self._operand_identifiers(right)
                            for name in ids:
                                if name in param_types:
                                    ty = param_types[name]
                                    break
                    if ty and attr not in table:
                        table[attr] = ty
            for c in n.children:
                stack.append(c)

    def _operand_identifiers(self, node) -> list[str]:
        if node is None:
            return []
        if node.type == "identifier":
            return [_t(node, self.src)]
        if node.type in ("boolean_operator", "conditional_expression", "parenthesized_expression"):
            return [i for c in node.named_children for i in self._operand_identifiers(c)]
        return []

    # ---- definitions
    def handle_function(self, node, parent_cls: str, decorators: list, outer_node=None) -> None:
        src = self.src
        name = _t(node.child_by_field_name("name"), src)
        qual = f"{parent_cls}.{name}" if parent_cls else name
        span_node = outer_node or node
        start = span_node.start_point[0] + 1
        end = node.end_point[0] + 1
        body = node.child_by_field_name("body")
        sig_end = body.start_byte if body is not None else node.end_byte
        sig = re.sub(r"\s+", " ", src[node.start_byte:sig_end].decode("utf-8", "replace")).strip().rstrip(":").strip()
        kind = "method" if parent_cls else "function"
        sid = self.sym_id(qual, start)
        text = self.text_of_lines(start, end)
        sym = Symbol(sid, kind, name, qual, self.path, start, end, sig, _docstring(body, src), parent_cls, text, decorators)
        self.mi.symbols.append(sym)
        ptypes = _params(node, src)
        ltypes: dict = {}
        self.mi.param_types[sid] = ptypes
        self.mi.local_types[sid] = ltypes
        if body is not None:
            self.collect_calls(body, sid, ltypes, ptypes)
        if parent_cls:
            self.collect_attr_types(node, parent_cls, ptypes)

    def handle_class(self, node, outer_node=None, decorators=None) -> None:
        src = self.src
        name = _t(node.child_by_field_name("name"), src)
        span_node = outer_node or node
        start = span_node.start_point[0] + 1
        end = node.end_point[0] + 1
        body = node.child_by_field_name("body")
        sup = node.child_by_field_name("superclasses")
        bases = []
        if sup is not None:
            for c in sup.named_children:
                ch = _attr_chain(c, src)
                if ch:
                    bases.append(".".join(ch))
        self.mi.bases[name] = bases
        sig_end = body.start_byte if body is not None else node.end_byte
        sig = re.sub(r"\s+", " ", src[node.start_byte:sig_end].decode("utf-8", "replace")).strip().rstrip(":").strip()
        sid = self.sym_id(name, start)
        csym = Symbol(sid, "class", name, name, self.path, start, end, sig, _docstring(body, src), "", "", decorators or [])
        self.mi.symbols.append(csym)
        self.mi.class_attr_types.setdefault(name, {})
        if body is not None:
            for c in body.named_children:
                inner, deco = c, []
                outer = None
                if c.type == "decorated_definition":
                    inner = c.child_by_field_name("definition")
                    deco = [_t(d, src).strip() for d in c.named_children if d.type == "decorator"]
                    outer = c
                if inner is not None and inner.type in ("function_definition",):
                    self.handle_function(inner, name, deco, outer)
                    csym.methods.append(self.mi.symbols[-1].signature)
                elif _unwrap(c).type == "assignment":
                    a = _unwrap(c)
                    left = a.child_by_field_name("left")
                    ann = a.child_by_field_name("type")
                    if left is not None and left.type == "identifier" and ann is not None:
                        names = _type_names(ann, src)
                        if names:
                            self.mi.class_attr_types[name].setdefault(_t(left, src), names[0])
        # class chunk text = signature + docstring + method signatures
        parts = [csym.signature + ":"]
        if csym.docstring:
            parts.append(f'    """{csym.docstring}"""')
        for m in csym.methods:
            parts.append(f"    {m}: ...")
        csym.text = "\n".join(parts)

    def handle_assignment(self, node, stmt) -> None:
        src = self.src
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        ann = node.child_by_field_name("type")
        if left is None or left.type != "identifier":
            return
        name = _t(left, src)
        ty = None
        if ann is not None:
            names = _type_names(ann, src)
            ty = names[0] if names else None
        if ty is None and right is not None:
            ty = _call_type(right, src)
        if ty:
            self.mi.module_vars[name] = ty
        start = stmt.start_point[0] + 1
        end = stmt.end_point[0] + 1
        if UPPER_RE.match(name) and name != "__all__":
            # preceding comment lines belong to the constant
            s2 = start
            while s2 > 1 and self.lines[s2 - 2].lstrip().startswith("#"):
                s2 -= 1
            text = self.text_of_lines(s2, end)
            if len(text) > 600:
                text = text[:600] + " …"
            sid = self.sym_id(name, start)
            self.mi.symbols.append(Symbol(sid, "constant", name, name, self.path, start, end, self.lines[start - 1].strip()[:200], "", "", text))
        # module-level calls inside the value (e.g. `X = Cls()`) belong to the module scope
        if right is not None:
            self.collect_calls(right, f"{self.path}::<module>", {}, {})

    def run(self) -> ModuleInfo:
        src = self.src
        tree = _parser().parse(src)
        root = tree.root_node
        mod_id = f"{self.path}::<module>"
        self.used_ids.add(mod_id)
        body_children = root.named_children
        mi = self.mi
        mi.module_doc = _docstring(root, src)
        top_level_lines: list[str] = []
        for c in body_children:
            u = _unwrap(c)
            t = u.type
            if t in ("import_statement", "import_from_statement"):
                self.handle_import(u)
                top_level_lines.append(_t(u, src).strip())
            elif t == "function_definition":
                self.handle_function(u, "", [])
            elif t == "class_definition":
                self.handle_class(u)
            elif t == "decorated_definition":
                inner = u.child_by_field_name("definition")
                deco = [_t(d, src).strip() for d in u.named_children if d.type == "decorator"]
                if inner is not None and inner.type == "function_definition":
                    self.handle_function(inner, "", deco, u)
                elif inner is not None and inner.type == "class_definition":
                    self.handle_class(inner, u, deco)
            elif t == "assignment":
                self.handle_assignment(u, c)
            elif t in ("if_statement", "try_statement", "with_statement", "for_statement"):
                self.collect_calls(u, mod_id, {}, {})
                self._nested_defs(u)
            elif t not in ("string", "comment", "concatenated_string", "pass_statement"):
                self.collect_calls(u, mod_id, {}, {})
        names = [s.qualname for s in mi.symbols if s.kind in ("class", "function", "constant")]
        mtext = []
        if mi.module_doc:
            mtext.append(f'"""{mi.module_doc}"""')
        mtext.extend(top_level_lines[:30])
        if names:
            mtext.append("# defines: " + ", ".join(names[:40]))
        mi.symbols.insert(0, Symbol(mod_id, "module", self.path.rsplit("/", 1)[-1], "<module>", self.path, 1,
                                    max(len(self.lines), 1), "", mi.module_doc, "", "\n".join(mtext)))
        return mi

    _CONTAINERS = frozenset({"block", "else_clause", "elif_clause", "except_clause", "except_group_clause", "finally_clause",
                             "if_statement", "try_statement", "with_statement", "for_statement", "while_statement", "match_statement",
                             "case_clause"})

    def _nested_defs(self, node) -> None:
        """Definitions guarded by if/else/try/with at module level are still real symbols."""
        for c in node.named_children:
            if c.type == "function_definition":
                self.handle_function(c, "", [])
            elif c.type == "class_definition":
                self.handle_class(c)
            elif c.type == "decorated_definition":
                inner = c.child_by_field_name("definition")
                deco = [_t(d, self.src).strip() for d in c.named_children if d.type == "decorator"]
                if inner is not None and inner.type == "function_definition":
                    self.handle_function(inner, "", deco, c)
                elif inner is not None and inner.type == "class_definition":
                    self.handle_class(inner, c, deco)
            elif c.type in self._CONTAINERS:
                self._nested_defs(c)


def parse_python(path: str, source: str | bytes) -> ModuleInfo:
    src = source.encode("utf-8") if isinstance(source, str) else source
    return _Walker(path, src).run()


def symbols_in_source(path: str, source: str | bytes) -> list[Symbol]:
    """Cheap helper used by the temporal diff mapper (symbols only)."""
    return parse_python(path, source).symbols


# ----------------------------------------------------------------------------- other languages
def generic_chunks(path: str, text: str, window: int = 60, overlap: int = 8) -> list[Symbol]:
    """Line-window chunking for languages without a call-graph extractor yet."""
    lines = text.splitlines()
    out: list[Symbol] = []
    i = 0
    n = 0
    while i < len(lines):
        j = min(i + window, len(lines))
        seg = "\n".join(lines[i:j])
        if seg.strip():
            out.append(Symbol(f"{path}::part{n}", "function", f"part{n}", f"part{n}", path, i + 1, j, "", "", "", seg))
            n += 1
        if j >= len(lines):
            break
        i = j - overlap
    return out
