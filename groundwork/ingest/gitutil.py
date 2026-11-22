"""Thin, dependency-free git helpers (subprocess). Paths are always POSIX, repo-relative."""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

_ENV = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0"}
_BASE = ["git", "-c", "core.quotepath=off", "-c", "core.autocrlf=false"]


class GitError(RuntimeError):
    pass


def run(repo, *args: str, check: bool = True, text: bool = True) -> str | bytes:
    r = subprocess.run([*_BASE, *args], cwd=str(repo), env=_ENV, capture_output=True)
    if check and r.returncode != 0:
        raise GitError(r.stderr.decode("utf-8", "replace").strip() or f"git {' '.join(args)} failed")
    return r.stdout.decode("utf-8", "replace") if text else r.stdout


def is_repo(repo) -> bool:
    return (Path(repo) / ".git").exists()


def head_sha(repo) -> str:
    return str(run(repo, "rev-parse", "HEAD")).strip()


def head_blobs(repo) -> dict[str, str]:
    """path -> blob sha for every file at HEAD."""
    out = str(run(repo, "ls-tree", "-r", "-z", "HEAD"))
    res = {}
    for ent in out.split("\0"):
        if not ent:
            continue
        meta, _, path = ent.partition("\t")
        parts = meta.split()
        if len(parts) >= 3 and parts[1] == "blob":
            res[path] = parts[2]
    return res


def read_blobs(repo, shas: list[str]) -> dict[str, bytes]:
    """Batch-read blob contents with one `git cat-file --batch` process."""
    if not shas:
        return {}
    p = subprocess.Popen([*_BASE, "cat-file", "--batch"], cwd=str(repo), env=_ENV, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out: dict[str, bytes] = {}
    uniq = list(dict.fromkeys(shas))
    assert p.stdin is not None and p.stdout is not None
    import threading

    def feed():
        try:
            for s in uniq:
                p.stdin.write((s + "\n").encode())
            p.stdin.close()
        except Exception:  # pragma: no cover
            pass

    t = threading.Thread(target=feed, daemon=True)
    t.start()
    for s in uniq:
        header = p.stdout.readline().decode().split()
        if len(header) < 3:
            continue
        size = int(header[2])
        data = p.stdout.read(size)
        p.stdout.read(1)
        out[s] = data
    t.join()
    p.wait()
    return out


def blob_sha_of_bytes(data: bytes) -> str:
    """Git-compatible blob hash for content that is not (yet) in a repo."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def show_file(repo, ref: str, path: str) -> bytes | None:
    r = subprocess.run([*_BASE, "show", f"{ref}:{path}"], cwd=str(repo), env=_ENV, capture_output=True)
    return r.stdout if r.returncode == 0 else None


@dataclass
class Commit:
    sha: str
    ts: int
    author: str
    subject: str
    body: str
    parents: list

    @property
    def pr(self) -> int | None:
        return pr_number(self.subject + "\n" + self.body)


_PR_RES = [re.compile(r"\(#(\d+)\)"), re.compile(r"Merge pull request #(\d+)"), re.compile(r"\bPR\s*#(\d+)", re.I)]


def pr_number(msg: str) -> int | None:
    for rx in _PR_RES:
        m = rx.search(msg)
        if m:
            return int(m.group(1))
    return None


def log(repo, n: int = 30, path: str | None = None, since_ts: int | None = None) -> list[Commit]:
    fmt = "%H%x1f%ct%x1f%an%x1f%P%x1f%s%x1f%b%x1e"
    args = ["log", f"-n{n}", f"--format={fmt}"]
    if since_ts:
        args.append(f"--since={since_ts}")
    if path:
        args += ["--", path]
    out = str(run(repo, *args))
    commits = []
    for rec in out.split("\x1e"):
        rec = rec.strip("\n")
        if not rec.strip():
            continue
        f = rec.split("\x1f")
        if len(f) < 6:
            continue
        commits.append(Commit(f[0].strip(), int(f[1]), f[2], f[4], f[5].strip(), f[3].split()))
    return commits


def find_commit(repo, ref: str) -> Commit | None:
    try:
        sha = str(run(repo, "rev-parse", "--verify", ref + "^{commit}")).strip()
    except GitError:
        return None
    out = str(run(repo, "log", "-n1", "--format=%H%x1f%ct%x1f%an%x1f%P%x1f%s%x1f%b%x1e", sha))
    f = out.strip("\x1e\n").split("\x1f")
    return Commit(f[0].strip(), int(f[1]), f[2], f[4], f[5].strip() if len(f) > 5 else "", f[3].split())


def find_pr_commit(repo, pr: int, n: int = 500) -> Commit | None:
    for c in log(repo, n):
        if c.pr == pr:
            return c
    return None


def changed_files(repo, sha: str, parent: str | None) -> list[tuple[str, str]]:
    """[(status, path)] for a commit. Root commits list everything as added."""
    if parent:
        out = str(run(repo, "diff", "--name-status", "--no-renames", "-z", parent, sha))
        parts = out.split("\0")
        res = []
        for i in range(0, len(parts) - 1, 2):
            res.append((parts[i], parts[i + 1]))
        return res
    out = str(run(repo, "ls-tree", "-r", "--name-only", "-z", sha))
    return [("A", p) for p in out.split("\0") if p]


_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.M)


def diff_ranges(repo, parent: str, sha: str, path: str) -> list[tuple[int, int, int, int]]:
    """Zero-context hunks: (old_start, old_len, new_start, new_len)."""
    out = str(run(repo, "diff", "-U0", "--no-color", "--no-renames", parent, sha, "--", path, check=False))
    res = []
    for m in _HUNK.finditer(out):
        os_, ol, ns, nl = m.group(1), m.group(2), m.group(3), m.group(4)
        res.append((int(os_), int(ol) if ol is not None else 1, int(ns), int(nl) if nl is not None else 1))
    return res


def last_commit_ts(repo, path: str) -> int | None:
    out = str(run(repo, "log", "-1", "--format=%ct", "--", path, check=False)).strip()
    return int(out) if out else None
