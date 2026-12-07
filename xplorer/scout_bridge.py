"""Wayfinder scout (voyage-scout-1) as an optional retrieval backend.

Scout is a local CLI that runs an agentic search loop (a fine-tuned search model,
grep, reads) plus a hybrid index cascade (semantic + BM25, merge, rerank) and
returns ranked `path:start-end` ranges. code-xplorer calls the CLI, never the
gateway directly, and turns ranges into the hit format its chat agent and context
engineer already use.

Rules this module enforces:
* Off unless SCOUT_KEY, SCOUT_GATEWAY_URL and a scout binary are configured.
* The key is passed only through the child's environment and is scrubbed from
  every message that leaves this module. The child gets a minimal environment, not
  code-xplorer's (which may hold other API keys).
* Public repositories only by default (SCOUT_REPO_POLICY=public): chunk text passes
  through the gateway on its way to embedding.
* A cold model can take minutes; `call_with_heartbeat` lets streaming callers
  report progress while they wait, and partial results (budget exhausted) are used.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

_PASSTHROUGH_ENV = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "SHELL",
                    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "HTTPS_PROXY", "HTTP_PROXY",
                    "NO_PROXY", "https_proxy", "http_proxy", "no_proxy")
MAX_HIT_LINES = 220


class ScoutError(Exception):
    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.retryable = code, message, retryable


# ------------------------------------------------------------------ config
@dataclass(frozen=True)
class ScoutConfig:
    key: str = field(repr=False, default="")
    bin: str = ""
    gateway_url: str = ""
    repo_policy: str = "public"          # public | any
    timeout_s: int = 420
    sync_timeout_s: int = 1800
    max_results: int = 12
    report_fusion: str = "rrf"
    report_rerank: str = "band"
    checkout_cache: str = ""
    disabled_reason: Optional[str] = None

    @property
    def enabled(self) -> bool:
        return self.disabled_reason is None


def _int(env: Mapping[str, str], name: str, default: int) -> int:
    try:
        return int(env.get(name) or default)
    except ValueError:
        return default


def load_scout_config(env: Optional[Mapping[str, str]] = None) -> ScoutConfig:
    env = os.environ if env is None else env
    switch = (env.get("XPLORER_SCOUT") or "auto").strip().lower()
    key = (env.get("SCOUT_KEY") or "").strip()
    gateway = (env.get("SCOUT_GATEWAY_URL") or "").strip().rstrip("/")
    vs = (env.get("VS") or "").strip()
    bin_ = (env.get("SCOUT_BIN") or "").strip()
    if not bin_ and vs:
        bin_ = str(Path(vs).expanduser() / ".venv" / "bin" / "scout")
    bin_ = bin_ or shutil.which("scout") or ""
    if bin_:
        bin_ = str(Path(bin_).expanduser())
    policy = (env.get("SCOUT_REPO_POLICY") or "public").strip().lower()
    reason = None
    if switch in ("0", "off", "false", "no"):
        reason = "Disabled by XPLORER_SCOUT=off."
    elif not key:
        reason = "SCOUT_KEY is not set."
    elif not gateway:
        reason = "SCOUT_GATEWAY_URL is not set."
    elif not bin_ or not os.access(bin_, os.X_OK):
        reason = "No scout binary: set VS (the scout folder of your clone) or SCOUT_BIN."
    elif policy not in ("public", "any"):
        reason = "SCOUT_REPO_POLICY must be 'public' or 'any'."
    return ScoutConfig(
        key=key, bin=bin_, gateway_url=gateway, repo_policy=policy,
        timeout_s=_int(env, "SCOUT_TIMEOUT", 420), sync_timeout_s=_int(env, "SCOUT_SYNC_TIMEOUT", 1800),
        max_results=max(1, min(40, _int(env, "SCOUT_MAX_RESULTS", 12))),
        report_fusion=(env.get("SCOUT_REPORT_FUSION") or "rrf").strip(),
        report_rerank=(env.get("SCOUT_REPORT_RERANK") or "band").strip(),
        checkout_cache=str(Path(env.get("XPLORER_SCOUT_CHECKOUTS")
                                or "~/.cache/code-xplorer/scout-checkouts").expanduser()),
        disabled_reason=reason,
    )


# ---------------------------------------------------------------- results
@dataclass
class ScoutHit:
    path: str
    start: int
    end: int
    why: str = ""
    source: str = ""
    verified: bool = True
    score: Optional[float] = None
    stale: bool = False


@dataclass
class ExploreResult:
    hits: List[ScoutHit]
    summary: str = ""
    gaps: List[str] = field(default_factory=list)
    budget_exhausted: bool = False
    index_state: str = ""
    wall_ms: int = 0
    turns: int = 0
    cost_usd: Optional[float] = None

    def to_json(self) -> dict:
        return {"hits": [h.__dict__ for h in self.hits], "summary": self.summary, "gaps": self.gaps,
                "budgetExhausted": self.budget_exhausted, "indexState": self.index_state,
                "wallMs": self.wall_ms, "turns": self.turns, "costUsd": self.cost_usd}


def _safe_rel(path: Any) -> Optional[str]:
    if not isinstance(path, str) or not path.strip():
        return None
    p = path.strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    if not p or p.startswith("/") or re.match(r"^[A-Za-z]:", p) or ".." in p.split("/"):
        return None
    return p


def parse_explore(doc: Mapping[str, Any]) -> ExploreResult:
    """Normalize scout's ExploreResult JSON (schema 1.x). Unknown fields are ignored,
    unsafe paths dropped, duplicate ranges merged."""
    hits: List[ScoutHit] = []
    seen = set()
    for r in doc.get("results") or []:
        if not isinstance(r, Mapping):
            continue
        path = _safe_rel(r.get("path"))
        try:
            start = max(1, int(r.get("start_line") or 1))
            end = max(start, int(r.get("end_line") or start))
        except (TypeError, ValueError):
            continue
        if not path or (path, start, end) in seen:
            continue
        seen.add((path, start, end))
        hits.append(ScoutHit(path, start, end, why=str(r.get("why") or "")[:300],
                             source=str(r.get("source") or ""), verified=r.get("verified") is not False,
                             score=r.get("score") if isinstance(r.get("score"), (int, float)) else None,
                             stale=bool(r.get("stale"))))
    usage = doc.get("usage") or {}
    return ExploreResult(
        hits=hits, summary=str(doc.get("summary") or ""), gaps=[str(g) for g in doc.get("gaps") or []][:10],
        budget_exhausted=bool(doc.get("budget_exhausted")),
        index_state=str((doc.get("index") or {}).get("state") or ""),
        wall_ms=int(usage.get("wall_ms") or 0), turns=int(usage.get("turns") or 0),
        cost_usd=usage.get("cost_usd") if isinstance(usage.get("cost_usd"), (int, float)) else None)


def build_brief(question: str, rewritten: str = "", sub_queries: Optional[List[str]] = None) -> str:
    """Long briefs find the right files more often than terse queries, so the brief
    carries the question, the standalone rewrite and the angles to cover."""
    parts = [question.strip()]
    if rewritten and rewritten.strip() and rewritten.strip() != question.strip():
        parts.append(f"In other words: {rewritten.strip()}")
    extra = [q.strip() for q in (sub_queries or []) if q and q.strip() and q.strip() not in parts]
    if extra:
        parts.append("Cover these angles: " + "; ".join(extra[:4]))
    parts.append("Find the code that implements this or would have to change for it, including "
                 "callers, configuration and tests.")
    return "\n".join(parts)


def range_text(content: str, start: int, end: int, max_lines: int = MAX_HIT_LINES) -> Tuple[str, int]:
    lines = content.splitlines()
    end = min(end, len(lines), start + max_lines - 1)
    return "\n".join(lines[start - 1:end]), end


def hits_to_chat(hits: List[ScoutHit], files: Mapping[str, Mapping[str, Any]]) -> List[dict]:
    """Scout ranges -> ChatAgent hit dicts (only for files the session has scanned)."""
    out = []
    for rank, h in enumerate(hits):
        f = files.get(h.path)
        if not f or h.start > len(f["content"].splitlines()):
            continue
        code, end = range_text(f["content"], h.start, h.end)
        why = h.why + ("" if h.verified else " (unverified)")
        out.append({"file_path": h.path, "item_name": f"L{h.start}-{end}", "code": code,
                    "score": h.score, "scout_rank": rank + 1,
                    "llm_analysis": {"summary": why.strip(), "description": why.strip()}})
    return out


# ------------------------------------------------------------------ policy
_GITHUB_RE = re.compile(r"github\.com[:/]+([\w.\-]+)/([\w.\-]+?)(?:\.git)?/?$", re.I)
_public_cache: Dict[str, Tuple[bool, str]] = {}
_public_lock = threading.Lock()


def github_slug(url: str) -> Optional[str]:
    m = _GITHUB_RE.search((url or "").strip())
    return f"{m.group(1)}/{m.group(2)}" if m else None


def is_public_github(slug: str, opener: Callable = urllib.request.urlopen) -> Tuple[bool, str]:
    """Anonymous GitHub API lookup: only public repositories are visible without a token."""
    with _public_lock:
        if slug in _public_cache:
            return _public_cache[slug]
    req = urllib.request.Request(f"https://api.github.com/repos/{slug}",
                                 headers={"Accept": "application/vnd.github+json",
                                          "User-Agent": "code-xplorer"})
    try:
        with opener(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        verdict = (data.get("private") is False and data.get("visibility", "public") == "public",
                   f"github.com/{slug} is public" if data.get("private") is False
                   else f"github.com/{slug} is not public")
    except urllib.error.HTTPError as exc:
        verdict = (False, f"github.com/{slug} is private or missing (HTTP {exc.code})"
                   if exc.code == 404 else f"Could not verify github.com/{slug} (HTTP {exc.code}).")
        if exc.code != 404:
            return verdict  # transient (rate limit): don't cache
    except Exception as exc:  # offline, DNS, ...
        return False, f"Could not verify github.com/{slug} is public ({type(exc).__name__})."
    with _public_lock:
        _public_cache[slug] = verdict
    return verdict


def git_checkout(path: str) -> Optional[Tuple[str, str]]:
    """(checkout root, prefix of `path` inside it) or None when `path` is not in a git work tree."""
    try:
        res = subprocess.run(["git", "-C", path, "rev-parse", "--show-toplevel", "--show-prefix"],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = res.stdout.splitlines() if res.returncode == 0 else []
    if not lines or not lines[0].strip():
        return None
    prefix = lines[1].strip().strip("/") if len(lines) > 1 else ""
    return os.path.realpath(lines[0].strip()), prefix


def git_origin(root: str) -> Optional[str]:
    try:
        res = subprocess.run(["git", "-C", root, "remote", "get-url", "origin"], capture_output=True,
                             text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return res.stdout.strip() if res.returncode == 0 and res.stdout.strip() else None


def check_policy(cfg: ScoutConfig, root: Optional[str], git_url: Optional[str] = None,
                 opener: Callable = urllib.request.urlopen) -> Tuple[bool, str]:
    """May this checkout be indexed by scout? (allowed, reason)"""
    if not cfg.enabled:
        return False, cfg.disabled_reason or "Scout is not configured."
    if not root or not os.path.exists(os.path.join(root, ".git")):
        return False, "Scout needs a git checkout (this scan has none)."
    if cfg.repo_policy == "any":
        return True, "SCOUT_REPO_POLICY=any"
    url = git_url or git_origin(root)
    slug = github_slug(url or "")
    if not slug:
        return False, ("Only public GitHub repositories may be indexed (no GitHub origin remote). "
                       "Set SCOUT_REPO_POLICY=any to override.")
    return is_public_github(slug, opener)


# ------------------------------------------------------------------ client
def _scrub(text: str, secret: str) -> str:
    return text.replace(secret, "<redacted>") if secret else text


class ScoutClient:
    def __init__(self, cfg: ScoutConfig, runner: Callable[..., Any] = subprocess.run):
        self.cfg = cfg
        self._runner = runner

    def env(self) -> Dict[str, str]:
        env = {k: os.environ[k] for k in _PASSTHROUGH_ENV if k in os.environ}
        env.update({
            "SCOUT_KEY": self.cfg.key,
            "SCOUT_GATEWAY_URL": self.cfg.gateway_url,
            "SCOUT_KEYSTORE": "file",
            "SCOUT_REPORT_FUSION": self.cfg.report_fusion,
            "SCOUT_REPORT_RERANK": self.cfg.report_rerank,
        })
        return env

    def run(self, args: List[str], root: str, timeout: Optional[int] = None) -> dict:
        if not self.cfg.enabled:
            raise ScoutError("UNAVAILABLE", self.cfg.disabled_reason or "Scout is not configured.")
        try:
            proc = self._runner([self.cfg.bin, *args], cwd=root, env=self.env(), text=True,
                                capture_output=True, timeout=timeout or self.cfg.timeout_s)
        except subprocess.TimeoutExpired:
            raise ScoutError("TIMEOUT", f"scout {args[0]} timed out after {timeout or self.cfg.timeout_s}s "
                                        "(the model may still be warming up).", retryable=True) from None
        except OSError as exc:
            raise ScoutError("UNAVAILABLE", f"Could not run scout ({type(exc).__name__}).") from None
        doc = None
        for line in reversed((proc.stdout or "").splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    doc = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
        if isinstance(doc, dict) and isinstance(doc.get("error"), dict):
            err = doc["error"]
            raise ScoutError(str(err.get("code") or "ERROR"), _scrub(str(err.get("message") or ""), self.cfg.key),
                             bool(err.get("retryable")))
        if proc.returncode != 0 or not isinstance(doc, dict):
            tail = _scrub((proc.stderr or proc.stdout or "").strip()[-300:], self.cfg.key)
            raise ScoutError("ERROR", f"scout {args[0]} failed (exit {proc.returncode}): {tail}")
        return doc

    def status(self, root: str) -> dict:
        return self.run(["status"], root, timeout=60)

    def sync(self, root: str, wait: bool = True) -> dict:
        return self.run(["sync", "--wait"] if wait else ["sync"], root,
                        timeout=self.cfg.sync_timeout_s if wait else 60)

    def warm(self, root: str, trigger: bool = True) -> dict:
        return self.run(["warm", "--trigger"] if trigger else ["warm"], root,
                        timeout=60 if trigger else self.cfg.timeout_s)

    def explore(self, root: str, brief: str, max_results: Optional[int] = None,
                paths: Optional[List[str]] = None) -> ExploreResult:
        args = ["explore", brief[:20_000], "--max-results", str(max_results or self.cfg.max_results),
                "--max-seconds", str(max(30, self.cfg.timeout_s - 30))]
        if paths:
            args += ["--paths", *paths[:20]]
        return parse_explore(self.run(args, root))

    def search(self, root: str, query: str, k: int = 10) -> List[dict]:
        doc = self.run(["search", query[:2000], "-k", str(max(1, min(30, k)))], root, timeout=120)
        out = []
        for h in doc.get("hits") or []:
            path = _safe_rel(h.get("path"))
            if path:
                out.append({"path": path, "start": h.get("start_line"), "end": h.get("end_line"),
                            "snippet": h.get("snippet") or "", "score": h.get("score"),
                            "why": h.get("why") or ""})
        return out


# --------------------------------------------------------------- utilities
_adopt_locks: Dict[str, threading.Lock] = {}
_adopt_locks_guard = threading.Lock()


def adopt_checkout(clone_path: str, cache_dir: str, slug: str) -> str:
    """Move a fresh clone to `cache_dir/<owner>__<repo>` and return that path.

    Stage the (possibly slow, cross-device) move before replacing the cached
    checkout. The two renames leave a brief gap at the target path; existing
    sessions subsequently see the newer clone, not a revision-pinned checkout."""
    name = slug.replace("/", "__")
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / name
    with _adopt_locks_guard:
        lock = _adopt_locks.setdefault(name, threading.Lock())
    with lock:
        tag = f"{os.getpid()}-{threading.get_ident()}-{time.monotonic_ns()}"
        staging, old = cache / f".{name}.{tag}.new", cache / f".{name}.{tag}.old"
        shutil.move(clone_path, str(staging))
        try:
            if target.exists():
                os.replace(target, old)
            try:
                os.replace(staging, target)
            except OSError:
                if old.exists() and not target.exists():
                    os.replace(old, target)
                raise
        except OSError:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        shutil.rmtree(old, ignore_errors=True)
    return str(target)


def call_with_heartbeat(fn: Callable[[], Any], interval: float = 8.0) -> Iterator[Tuple[str, Any]]:
    """Run `fn` in a thread. Yields ("tick", seconds) while waiting, then
    ("done", result) or ("error", exception)."""
    box: Dict[str, Any] = {}

    def target():
        try:
            box["result"] = fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised as an event
            box["error"] = exc

    t0 = time.monotonic()
    th = threading.Thread(target=target, daemon=True, name="scout-call")
    th.start()
    while th.is_alive():
        th.join(interval)
        if th.is_alive():
            yield "tick", round(time.monotonic() - t0)
    if "error" in box:
        yield "error", box["error"]
    else:
        yield "done", box.get("result")


class SessionScout:
    """Scout bound to one scanned checkout: what ChatAgent and ContextEngineer use.
    `prefix` is the scanned folder inside the checkout ("" when the whole checkout
    was scanned); scout paths are checkout-relative, session paths scan-relative."""

    def __init__(self, client: ScoutClient, root: str, files: Mapping[str, Mapping[str, Any]],
                 prefix: str = ""):
        self.client, self.root, self.files = client, root, files
        self.prefix = prefix.strip("/")

    def local_path(self, path: str) -> Optional[str]:
        if not self.prefix:
            return path
        return path[len(self.prefix) + 1:] if path.startswith(self.prefix + "/") else None

    def explore(self, brief: str, max_results: Optional[int] = None) -> ExploreResult:
        paths = [f"{self.prefix}/**"] if self.prefix else None
        res = self.client.explore(self.root, brief, max_results=max_results, paths=paths)
        kept = []
        for h in res.hits:
            local = self.local_path(h.path)
            if local and local in self.files:
                h.path = local
                kept.append(h)
        res.hits = kept
        return res

    def search(self, query: str, k: int = 10) -> List[dict]:
        out = []
        for h in self.client.search(self.root, query, k=k):
            local = self.local_path(h["path"])
            if local and local in self.files:
                out.append({**h, "path": local})
        return out

    def chat_hits(self, result: ExploreResult) -> List[dict]:
        return hits_to_chat(result.hits, self.files)
