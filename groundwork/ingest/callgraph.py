"""Call resolution with confidence.

    import (1.0) > typed receiver (0.95) > same-module / constructor (0.9) > unique method name (0.5)

Edges are `CALLS` (function/method -> function/method) and `INSTANTIATES` (-> class). Constructing a
class also emits a `CALLS` edge to its `__init__` so that a changed constructor reaches its callers.
Edges are de-duplicated on (src, dst, kind), keeping the best confidence and first call line.
"""
from __future__ import annotations

from dataclasses import dataclass

from groundwork.ingest.code_parser import ModuleInfo, Symbol

CONF_IMPORT = 1.0
CONF_TYPED = 0.95
CONF_LOCAL = 0.9
CONF_UNIQUE = 0.5

# Method names too generic to resolve by uniqueness.
GENERIC_NAMES = frozenset("""
get set add put pop push items keys values update append extend insert remove clear copy read write close
open run call send join split strip format load dump dumps loads next iter len map filter sort sorted
start stop wait reset check apply build parse render create delete find main setup init exit enter
""".split())


@dataclass
class Edge:
    src: str
    dst: str
    kind: str
    confidence: float
    line: int


class Resolver:
    def __init__(self, modules: dict[str, ModuleInfo]):
        self.modules = modules
        self.by_dotted: dict[str, str] = {}
        self._suffix: dict[str, list[str]] = {}
        for path, mi in modules.items():
            self.by_dotted[mi.module_name] = path
            parts = mi.module_name.split(".")
            for i in range(1, len(parts)):
                self._suffix.setdefault(".".join(parts[i:]), []).append(path)
        self.symbols: dict[str, Symbol] = {}
        self.top: dict[str, dict[str, Symbol]] = {}  # path -> name -> top-level symbol
        self.methods: dict[str, dict[str, Symbol]] = {}  # class id -> method name -> symbol
        self.class_by_qual: dict[tuple[str, str], Symbol] = {}
        self.method_index: dict[str, list[Symbol]] = {}
        for path, mi in modules.items():
            top = self.top.setdefault(path, {})
            for s in mi.symbols:
                self.symbols[s.id] = s
                if s.kind in ("class", "function", "constant"):
                    top.setdefault(s.name, s)
                if s.kind == "class":
                    self.class_by_qual[(path, s.qualname)] = s
        for path, mi in modules.items():
            for s in mi.symbols:
                if s.kind == "method":
                    cls = self.class_by_qual.get((path, s.parent))
                    if cls:
                        self.methods.setdefault(cls.id, {}).setdefault(s.name, s)
                    self.method_index.setdefault(s.name, []).append(s)

    # ------------------------------------------------------------------ modules / names
    def resolve_module(self, dotted: str) -> str | None:
        if dotted in self.by_dotted:
            return self.by_dotted[dotted]
        cands = self._suffix.get(dotted)
        if cands and len(cands) == 1:
            return cands[0]
        return None

    def lookup_name(self, path: str, name: str, depth: int = 0) -> Symbol | None:
        """A top-level symbol visible as `name` in module `path` (follows one re-export chain)."""
        t = self.top.get(path, {}).get(name)
        if t is not None:
            return t
        if depth >= 3:
            return None
        mi = self.modules.get(path)
        if mi is None:
            return None
        imp = mi.imports.get(name)
        if imp and imp.get("name"):
            tp = self.resolve_module(imp["module"])
            if tp:
                return self.lookup_name(tp, imp["name"], depth + 1)
        return None

    def resolve_symbol_ref(self, path: str, dotted: str) -> tuple[Symbol | None, float]:
        """Resolve a possibly dotted reference used in `path` to a symbol + the resolution confidence."""
        mi = self.modules[path]
        parts = dotted.split(".")
        head = parts[0]
        if len(parts) == 1:
            s = self.top.get(path, {}).get(head)
            if s is not None:
                return s, CONF_LOCAL
            imp = mi.imports.get(head)
            if imp and imp.get("name"):
                tp = self.resolve_module(imp["module"])
                if tp:
                    return self.lookup_name(tp, imp["name"]), CONF_IMPORT
            return None, 0.0
        imp = mi.imports.get(head)
        if imp is not None:
            # `import a.b as ab` / `import a` then a.b.f
            if imp.get("name") is None:
                full = imp.get("full") or imp["module"]
                mod_parts = (full.split(".") if imp.get("full") else imp["module"].split("."))
                rest = parts[1:]
                if imp.get("full") is None:
                    mod_dotted = imp["module"]
                else:
                    mod_dotted = parts[0]
                while rest:
                    cand = ".".join([mod_dotted] + rest[:-1]) if len(rest) > 1 else mod_dotted
                    tp = self.resolve_module(cand)
                    if tp:
                        return self.lookup_name(tp, rest[-1]), CONF_IMPORT
                    if len(rest) == 1:
                        break
                    mod_dotted = mod_dotted + "." + rest[0]
                    rest = rest[1:]
                _ = mod_parts
            else:  # `from pkg import mod` then mod.f
                sub = imp["module"] + "." + imp["name"]
                tp = self.resolve_module(sub)
                if tp and len(parts) == 2:
                    return self.lookup_name(tp, parts[1]), CONF_IMPORT
        return None, 0.0

    # ------------------------------------------------------------------ types
    def resolve_type(self, path: str, type_name: str) -> Symbol | None:
        s, _ = self.resolve_symbol_ref(path, type_name)
        if s is not None and s.kind == "class":
            return s
        return None

    def bases_of(self, cls: Symbol, seen: set | None = None) -> list[Symbol]:
        seen = seen or set()
        out = []
        mi = self.modules[cls.path]
        for b in mi.bases.get(cls.qualname, []):
            bs = self.resolve_type(cls.path, b)
            if bs is not None and bs.id not in seen:
                seen.add(bs.id)
                out.append(bs)
                out.extend(self.bases_of(bs, seen))
        return out

    def find_method(self, cls: Symbol, name: str) -> Symbol | None:
        m = self.methods.get(cls.id, {}).get(name)
        if m is not None:
            return m
        for b in self.bases_of(cls):
            m = self.methods.get(b.id, {}).get(name)
            if m is not None:
                return m
        return None

    def attr_type(self, cls: Symbol, attr: str) -> Symbol | None:
        for c in [cls] + self.bases_of(cls):
            tn = self.modules[c.path].class_attr_types.get(c.qualname, {}).get(attr)
            if tn:
                t = self.resolve_type(c.path, tn)
                if t is not None:
                    return t
        return None

    def module_var_type(self, path: str, var: str) -> Symbol | None:
        mi = self.modules[path]
        tn = mi.module_vars.get(var)
        if tn:
            return self.resolve_type(path, tn)
        imp = mi.imports.get(var)  # `from m import VAR`
        if imp and imp.get("name"):
            tp = self.resolve_module(imp["module"])
            if tp and tp in self.modules:
                tn2 = self.modules[tp].module_vars.get(imp["name"])
                if tn2:
                    return self.resolve_type(tp, tn2)
        return None

    # ------------------------------------------------------------------ edges
    def resolve_all(self) -> list[Edge]:
        best: dict[tuple[str, str, str], Edge] = {}

        def add(src: str, dst: str, kind: str, conf: float, line: int) -> None:
            if src == dst:
                return
            k = (src, dst, kind)
            cur = best.get(k)
            if cur is None or conf > cur.confidence:
                best[k] = Edge(src, dst, kind, conf, cur.line if cur else line)

        for path, mi in self.modules.items():
            for call in mi.calls:
                self._resolve_call(path, mi, call, add)
        return list(best.values())

    def _class_scope(self, mi: ModuleInfo, scope_id: str) -> Symbol | None:
        s = self.symbols.get(scope_id)
        if s is not None and s.kind == "method":
            return self.class_by_qual.get((s.path, s.parent))
        return None

    def _construct(self, cls: Symbol, src: str, conf: float, line: int, add) -> None:
        add(src, cls.id, "INSTANTIATES", conf, line)
        init = self.find_method(cls, "__init__")
        if init is not None:
            add(src, init.id, "CALLS", conf, line)

    def _call_symbol(self, sym: Symbol, src: str, conf: float, line: int, add) -> None:
        if sym.kind == "class":
            self._construct(sym, src, conf, line, add)
        elif sym.kind in ("function", "method"):
            add(src, sym.id, "CALLS", conf, line)

    def _resolve_call(self, path: str, mi: ModuleInfo, call, add) -> None:
        chain = call.chain
        scope = call.scope
        line = call.line
        if len(chain) == 1:
            name = chain[0]
            if name.endswith("()"):
                return
            local = self.top.get(path, {}).get(name)
            if local is not None and local.kind in ("class", "function"):
                self._call_symbol(local, scope, CONF_LOCAL, line, add)
                return
            imp = mi.imports.get(name)
            if imp and imp.get("name"):
                tp = self.resolve_module(imp["module"])
                if tp:
                    sym = self.lookup_name(tp, imp["name"])
                    if sym is not None:
                        self._call_symbol(sym, scope, CONF_IMPORT, line, add)
            return
        method = chain[-1]
        recv = chain[:-1]
        cls_scope = self._class_scope(mi, scope)
        target_cls: Symbol | None = None
        conf = CONF_TYPED
        head = recv[0]
        if head.endswith("()"):  # Cls().m()
            target_cls = self.resolve_type(path, head[:-2])
        elif head in ("self", "cls") and cls_scope is not None:
            target_cls = cls_scope
            for attr in recv[1:]:
                target_cls = self.attr_type(target_cls, attr) if target_cls else None
        else:
            ltypes = mi.local_types.get(scope, {})
            ptypes = mi.param_types.get(scope, {})
            tn = ltypes.get(head) or ptypes.get(head)
            if tn:
                target_cls = self.resolve_type(path, tn)
            elif head in mi.module_vars or (head in mi.imports and mi.imports[head].get("name")):
                target_cls = self.module_var_type(path, head)
            if target_cls is not None:
                for attr in recv[1:]:
                    target_cls = self.attr_type(target_cls, attr) if target_cls else None
            if target_cls is None:
                # module-qualified function / class: `mod.func()` or `pkg.mod.Cls()`
                sym, c = self.resolve_symbol_ref(path, ".".join(chain))
                if sym is not None:
                    self._call_symbol(sym, scope, c or CONF_IMPORT, line, add)
                    return
                # static call on a class: `Cls.method()`
                cls_sym = self.top.get(path, {}).get(head)
                if cls_sym is None and head in mi.imports and mi.imports[head].get("name"):
                    tp = self.resolve_module(mi.imports[head]["module"])
                    cls_sym = self.lookup_name(tp, mi.imports[head]["name"]) if tp else None
                    conf = CONF_TYPED
                elif cls_sym is not None:
                    conf = CONF_LOCAL
                if cls_sym is not None and cls_sym.kind == "class" and len(recv) == 1:
                    target_cls = cls_sym
        if target_cls is not None:
            m = self.find_method(target_cls, method)
            if m is not None:
                add(scope, m.id, "CALLS", conf, line)
                return
            # a known class without that method: do not guess
            return
        # unique method name fallback
        if method in GENERIC_NAMES or len(method) < 4 or method.startswith("__"):
            return
        cands = self.method_index.get(method, [])
        if len(cands) == 1:
            add(scope, cands[0].id, "CALLS", CONF_UNIQUE, line)
