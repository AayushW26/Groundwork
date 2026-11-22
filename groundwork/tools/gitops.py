"""git_log / git_show / code_grep: live access to the repository, filtered by the caller's permissions."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from groundwork import clock
from groundwork.guard.redact import redact
from groundwork.ingest import gitutil as G

PR_REF = re.compile(r"^(?:PR\s*#?|pr:|#)\s*(\d+)$", re.I)
HEX_REF = re.compile(r"^[0-9a-f]{6,40}$", re.I)


class GitOps:
    def __init__(self, repo, store, manifest, ctx):
        self.repo, self.store, self.manifest, self.ctx = Path(repo), store, manifest, ctx

    def _readable(self, path: str) -> bool:
        o = self.manifest.resolve(path)
        return self.ctx.can_read(o.team, o.tier, o.service)

    def _commit_files(self, c: G.Commit) -> tuple[list[tuple[str, str]], int]:
        files = G.changed_files(self.repo, c.sha, c.parents[0] if c.parents else None)
        ok = [(s, p) for s, p in files if self._readable(p)]
        return ok, len(files) - len(ok)

    # ------------------------------------------------------------------ git_log
    def git_log(self, n: int = 20, path: str | None = None, since_iso: str | None = None) -> dict:
        n = max(1, min(int(n), 100))
        if path and not self._readable(path):
            return {"commits": [], "withheld": True}
        since_ts = int(clock.parse_iso(since_iso).timestamp()) if since_iso else None
        out, withheld = [], 0
        for c in G.log(self.repo, n * 3 if not path else n, path, since_ts):
            ok, hidden = self._commit_files(c)
            if not ok and hidden:
                withheld += 1
                continue
            out.append({"sha": c.sha, "short": c.sha[:7], "ts": clock.iso(__import__("datetime").datetime.fromtimestamp(c.ts, __import__("datetime").timezone.utc)),
                        "author": c.author, "subject": redact(c.subject)[0], "pr": c.pr,
                        "files": [p for _, p in ok][:30], "withheld_files": hidden})
            if len(out) >= n:
                break
        return {"commits": out, "count": len(out), "withheld": withheld > 0, "withheld_commits": withheld}

    # ------------------------------------------------------------------ git_show
    def resolve(self, ref: str) -> G.Commit | None:
        ref = ref.strip()
        m = PR_REF.match(ref)
        if m:
            return G.find_pr_commit(self.repo, int(m.group(1)))
        if HEX_REF.match(ref) or ref in ("HEAD",) or ref.startswith("HEAD~"):
            return G.find_commit(self.repo, ref)
        return None

    def git_show(self, ref: str, max_diff_chars: int = 3500) -> dict:
        c = self.resolve(ref)
        if c is None:
            return {"found": False, "ref": ref}
        parent = c.parents[0] if c.parents else None
        files = G.changed_files(self.repo, c.sha, parent)
        readable = [(s, p) for s, p in files if self._readable(p)]
        hidden = len(files) - len(readable)
        if files and not readable:
            return {"found": True, "withheld": True, "withheld_files": hidden, "ref": ref}
        out_files = []
        for status, path in readable:
            rec = {"path": path, "status": status, "ranges": [], "diff": ""}
            if parent and status == "M":
                rec["ranges"] = [{"old_start": a, "old_len": b, "new_start": c_, "new_len": d} for a, b, c_, d in G.diff_ranges(self.repo, parent, c.sha, path)]
            if parent:
                diff = str(G.run(self.repo, "diff", "-U2", "--no-color", "--no-renames", parent, c.sha, "--", path, check=False))
                body = diff.split("\n@@", 1)
                diff = ("@@" + body[1]) if len(body) > 1 else diff
                rec["diff"] = redact(diff)[0][:max_diff_chars]
            out_files.append(rec)
        symbols = {"modified": [], "removed": []}
        cid = f"commit:{c.sha}"
        for kind, key in (("MODIFIES", "modified"), ("REMOVES", "removed")):
            for e in self.store.edges_out(cid, (kind,)):
                n = self.store.node(e["dst"])
                if n and self.ctx.can_read(n["team"], int(n["tier_rank"]), n["service"]):
                    symbols[key].append({"id": n["id"], "qualname": n["qualname"] or n["name"], "kind": n["kind"], "path": n["path"],
                                         "service": n["service"], "start_line": n["meta"].get("start_line"), "end_line": n["meta"].get("end_line")})
        import datetime as _dt

        return {"found": True, "withheld": hidden > 0, "withheld_files": hidden, "ref": ref,
                "commit": {"sha": c.sha, "short": c.sha[:7], "ts": clock.iso(_dt.datetime.fromtimestamp(c.ts, _dt.timezone.utc)),
                           "author": c.author, "subject": redact(c.subject)[0], "body": redact(c.body)[0][:1200], "pr": c.pr},
                "files": out_files, "symbols": symbols}

    # ------------------------------------------------------------------ code_grep
    def code_grep(self, pattern: str, path_glob: str | None = None, max_results: int = 40, fixed: bool = False) -> dict:
        if not pattern or len(pattern) > 200 or pattern.startswith("-"):
            return {"matches": [], "error": "invalid pattern"}
        args = ["grep", "-n", "-I", "--no-color", "-i", "-F" if fixed else "-E", "-e", pattern, "HEAD", "--"]
        if path_glob:
            if path_glob.startswith("-") or len(path_glob) > 120:
                return {"matches": [], "error": "invalid path filter"}
            args.append(path_glob)
        try:
            r = subprocess.run(["git", *args], cwd=str(self.repo), capture_output=True, timeout=10)
        except subprocess.TimeoutExpired:
            return {"matches": [], "error": "grep timed out"}
        matches, hidden = [], 0
        for line in r.stdout.decode("utf-8", "replace").splitlines():
            m = re.match(r"^HEAD:(.+?):(\d+):(.*)$", line)
            if not m:
                continue
            path, ln, text = m.group(1), int(m.group(2)), m.group(3)
            if not self._readable(path):
                hidden += 1
                continue
            if len(matches) < max(1, min(int(max_results), 100)):
                matches.append({"path": path, "line": ln, "text": redact(text)[0][:240]})
        return {"matches": matches, "count": len(matches), "withheld": hidden > 0}
