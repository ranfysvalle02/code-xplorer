#!/usr/bin/env python3
"""code-xplorer: local-first code analysis & Cursor-style context compiler for any model.

Flask orchestrator wiring together the xplorer package:
- Bounded session store with locked operations
- Path traversal protection, symlink validation, and automatic secret redaction
- Timeout-guarded, non-interactive Git subprocesses (GIT_TERMINAL_PROMPT=0)
- Cursor-style @mention resolver (@file, @symbol, @diff, @tree) + model-agnostic prompt export
- Import of answers as JSON changes (xplorer.changes/1), SEARCH/REPLACE, full files or diffs
- Optional Wayfinder scout retrieval (SCOUT_KEY + SCOUT_GATEWAY_URL + VS)
"""
from __future__ import annotations

import atexit
from collections import OrderedDict
import concurrent.futures
import fnmatch
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import unicodedata
from urllib.parse import urlparse
import uuid

from dotenv import load_dotenv
from flask import Flask, Response, g, jsonify, render_template, request, stream_with_context
from pymongo import MongoClient, UpdateOne
from pymongo.errors import ConnectionFailure, OperationFailure
from werkzeug.exceptions import HTTPException

from xplorer import db as dbmod
from xplorer import changeset as cs
from xplorer import indexer as idx
from xplorer import parsing
from xplorer import pipeline as pipe
from xplorer import roundtrip as rt
from xplorer import scout_bridge as sb
from xplorer.agent import ChatAgent
from xplorer.config import load_config
from xplorer.context_engineer import INTENTS, ContextEngineer, RepoIndex, est_tokens, is_sensitive_path
from xplorer.models import ModelRegistry

# --- Logging & Environment ------------------------------------------------
load_dotenv()
logging.basicConfig(
    level=os.getenv("XPLORER_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s - %(levelname)s - [%(threadName)s] %(message)s",
)
logger = logging.getLogger("code-xplorer")

# --- Security & Operational Constants -------------------------------------
MAX_SESSIONS = int(os.getenv("XPLORER_MAX_SESSIONS", "15"))
SESSION_TTL_SECONDS = int(os.getenv("XPLORER_SESSION_TTL", "14400"))  # 4 hours
MAX_REQUEST_BYTES = int(os.getenv("XPLORER_MAX_REQUEST_MB", "16")) * 1024 * 1024
GIT_CLONE_TIMEOUT = int(os.getenv("XPLORER_GIT_TIMEOUT", "180"))
GIT_DIFF_TIMEOUT = 20
MAX_FILE_BYTES_IN_PROMPT = int(os.getenv("XPLORER_MAX_PROMPT_FILE_BYTES", "512000"))
MAX_EDIT_FILE_BYTES = 5 * 1024 * 1024
IMPORT_UNDO_DEPTH = 10
# Generated/tooling directories that imported answers may never write into.
NO_WRITE_DIRS = {".git", "__pycache__", "node_modules", "venv", ".venv", ".mypy_cache",
                 ".pytest_cache", ".next", ".xplorer"}

# Optional comma-separated list of allowed local parent directories for /scan.
# Defaults to allowing local paths on localhost, or restricting if configured.
RAW_ALLOWED_ROOTS = [
    p.strip() for p in os.getenv("XPLORER_ALLOWED_ROOTS", "").split(",") if p.strip()
]
ALLOWED_ROOTS: List[Path] = [Path(p).expanduser().resolve() for p in RAW_ALLOWED_ROOTS]

# Never leak secrets into MongoDB, UI payloads, or exported prompts.
SENSITIVE_FILE_PATTERNS = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa",
    "id_ed25519",
    "*credentials*.json",
    "*service-account*.json",
    ".npmrc",
    ".pypirc",
    ".netrc",
)
SAFE_ENV_EXAMPLES = (".env.example", ".env.sample", ".env.template")

SAFE_MODEL_NAME_RE = re.compile(r"^[a-zA-Z0-9._:/\-]{1,128}$")
MENTION_RE = re.compile(r"(?:^|(?<=\s))@([A-Za-z0-9_./:\-]+)")


# --- Thread-Safe Bounded Session Store ------------------------------------
class SessionStore:
    """Thread-safe bounded LRU session store that protects running jobs and
    scopes structure/summary caches to the session lifecycle (zero leaks)."""

    def __init__(self, max_sessions: int = MAX_SESSIONS, ttl_seconds: int = SESSION_TTL_SECONDS):
        self._lock = threading.RLock()
        self._sessions: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._max_sessions = max_sessions
        self._ttl = ttl_seconds

    def create(self) -> Tuple[str, Dict[str, Any]]:
        with self._lock:
            self._evict_locked()
            session_id = str(uuid.uuid4())
            now = time.time()
            session: Dict[str, Any] = {
                "id": session_id,
                "created_at": now,
                "updated_at": now,
                "status": "starting",
                "message": "Initializing...",
                "scan_complete": False,
                "files_sent": False,
                "scanned_files_data": {},
                "structure_cache": {},       # Scoped per-session (replaces global dict)
                "summary_cache": {},         # Scoped per-session (replaces global dict)
                "repo_index": None,
                "indexing_status": {"running": False, "progress": 0, "total": 0, "message": ""},
                "error_message": None,
                "display_name": "",
                "codebase_id": None,
                "local_path": None,
                "git_url": None,
                "source": None,
                "change_summary": None,
                "scout": {"state": "off", "reason": scout_cfg.disabled_reason, "root": None},
            }
            self._sessions[session_id] = session
            return session_id, session

    def get(self, session_id: Optional[str]) -> Optional[Dict[str, Any]]:
        if not session_id:
            return None
        with self._lock:
            session = self._sessions.get(session_id)
            if session is not None:
                session["updated_at"] = time.time()
                self._sessions.move_to_end(session_id)
            return session

    def mutate(self, session_id: str, fn: Callable[[Dict[str, Any]], None]) -> bool:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return False
            fn(session)
            session["updated_at"] = time.time()
            return True

    def incr_progress(self, session_id: str, delta: int = 1) -> None:
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return
            idx_status = session.setdefault("indexing_status", {})
            idx_status["progress"] = max(0, idx_status.get("progress", 0) + delta)
            session["updated_at"] = time.time()

    @staticmethod
    def _is_busy(session: Dict[str, Any]) -> bool:
        if session.get("status") in ("starting", "cloning", "scanning"):
            return True
        return bool(session.get("indexing_status", {}).get("running", False))

    def _evict_locked(self) -> None:
        now = time.time()
        # 1. Evict expired idle sessions
        expired = [
            sid for sid, s in self._sessions.items()
            if not self._is_busy(s) and (now - s.get("updated_at", now)) > self._ttl
        ]
        for sid in expired:
            del self._sessions[sid]

        # 2. Enforce max_sessions by evicting oldest non-busy sessions first
        while len(self._sessions) >= self._max_sessions:
            victim = next(
                (sid for sid, s in self._sessions.items() if not self._is_busy(s)),
                None,
            )
            if victim is None:
                break  # All sessions are actively running; allow temporary overflow rather than crashing threads
            del self._sessions[victim]


# --- Application State Container ------------------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES

config = load_config()
registry = ModelRegistry(config)
sessions = SessionStore()
scout_cfg = sb.load_scout_config()
scout_client = sb.ScoutClient(scout_cfg)

mongo_client: Optional[MongoClient] = None
db = None
code_collection = None
codebase_state_collection = None
pipeline_runs_collection = None

_model_switch_lock = threading.RLock()
_index_create_lock = threading.Lock()
_repo_index_lock = threading.Lock()
_ensured_vector_indexes: set[str] = set()


# --- Security & Path Helpers ----------------------------------------------
def is_sensitive_file(rel_path: str) -> bool:
    """Filter out secret/credential files before indexing or prompt export."""
    name = os.path.basename(rel_path).lower()
    if name in SAFE_ENV_EXAMPLES:
        return False
    for pattern in SENSITIVE_FILE_PATTERNS:
        if fnmatch.fnmatch(name, pattern.lower()):
            return True
    return False


def validate_local_scan_path(raw_path: str) -> Path:
    """Resolve symlinks, confirm directory exists, and enforce XPLORER_ALLOWED_ROOTS."""
    expanded = Path(raw_path).expanduser().resolve()
    if not expanded.exists() or not expanded.is_dir():
        raise ValueError(f"Directory does not exist: '{raw_path}'")

    if ALLOWED_ROOTS:
        allowed = any(
            expanded == root or root in expanded.parents
            for root in ALLOWED_ROOTS
        )
        if not allowed:
            roots_str = ", ".join(str(r) for r in ALLOWED_ROOTS)
            raise PermissionError(
                f"Path '{expanded}' is outside XPLORER_ALLOWED_ROOTS ({roots_str})."
            )
    return expanded


def parse_github_input(input_string: str) -> Optional[Dict[str, str]]:
    s = input_string.strip()
    # Reject option-injection strings starting with '-'
    if s.startswith("-"):
        return None

    https_pattern = re.compile(
        r"^(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+?)(?:\.git)?/?$"
    )
    match = https_pattern.match(s)
    if match:
        owner, repo = match.groups()
        if owner != ".." and repo != "..":
            return {"url": f"https://github.com/{owner}/{repo}.git", "name": repo}

    ssh_pattern = re.compile(r"^git@github\.com:([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+?)(?:\.git)?$")
    match = ssh_pattern.match(s)
    if match:
        owner, repo = match.groups()
        return {"url": f"https://github.com/{owner}/{repo}.git", "name": repo}

    # Shorthand owner/repo (only if it does NOT exist as a local directory)
    shorthand_pattern = re.compile(r"^([A-Za-z0-9_\-]+)/([A-Za-z0-9_.\-]+)$")
    match = shorthand_pattern.match(s)
    if match and not os.path.exists(s):
        owner, repo = match.groups()
        return {"url": f"https://github.com/{owner}/{repo}.git", "name": repo}

    return None


def generate_codebase_id(path_or_url: str) -> str:
    normalized = path_or_url.strip()
    repo_info = parse_github_input(normalized)
    if repo_info:
        identifier = repo_info["url"].lower().removesuffix(".git")
    else:
        identifier = str(Path(normalized).expanduser().resolve())
    return hashlib.sha256(identifier.encode("utf-8")).hexdigest()


def _safe_git_env() -> Dict[str, str]:
    """Ensure git never hangs waiting for interactive username/password prompts."""
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GCM_INTERACTIVE"] = "never"
    return env


def clone_repo_to_tempdir(repo_url: str, depth: int = 1) -> str:
    temp_dir = tempfile.mkdtemp(prefix="xpl-clone-")
    logger.info(f"Cloning {repo_url} (depth={depth}) into {temp_dir}")
    try:
        subprocess.run(
            ["git", "clone", "--no-tags", "--depth", str(depth), "--", repo_url, temp_dir],
            check=True,
            capture_output=True,
            text=True,
            timeout=GIT_CLONE_TIMEOUT,
            env=_safe_git_env(),
        )
        return temp_dir
    except subprocess.TimeoutExpired as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise RuntimeError(f"Git clone timed out after {GIT_CLONE_TIMEOUT}s.") from exc
    except FileNotFoundError as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise RuntimeError("'git' is not installed or not in PATH.") from exc
    except subprocess.CalledProcessError as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        stderr = (exc.stderr or "").strip()
        raise RuntimeError(f"Git clone failed: {stderr}") from exc


# --- Request Parsing & Error Handling -------------------------------------
def get_json_body() -> Dict[str, Any]:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return {}
    return data


def _as_bool(value: Any, default: bool) -> bool:
    """JSON-ish booleans: "false"/"0"/"off" are False (bool("false") is True)."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return default


def _require_same_origin_json():
    """CSRF guard for endpoints that write to disk: JSON bodies force a CORS
    preflight, and any Origin header must match the host we're served from."""
    if not request.is_json:
        return jsonify({"error": "Content-Type must be application/json."}), 415
    origin = request.headers.get("Origin")
    if origin and urlparse(origin).netloc != request.host:
        return jsonify({"error": "Cross-origin request refused."}), 403
    return None


def sse_response(generator: Callable[[], Any]) -> Response:
    return Response(
        stream_with_context(generator()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.before_request
def attach_request_id() -> None:
    g.request_id = uuid.uuid4().hex[:8]


@app.errorhandler(HTTPException)
def handle_http_exception(exc: HTTPException):
    return jsonify({"error": exc.description, "code": exc.code}), exc.code


@app.errorhandler(Exception)
def handle_unexpected_exception(exc: Exception):
    logger.exception(f"[{getattr(g, 'request_id', '-')}] Unhandled exception: {exc}")
    return jsonify({"error": "Internal server error.", "detail": str(exc)}), 500


# --- Scanning & Structure Helpers -----------------------------------------
def scan_directory(path: str, session_id: str, include_secrets: bool = False) -> Dict[str, Dict[str, Any]]:
    scanned_files_data: Dict[str, Dict[str, Any]] = {}
    skipped_secrets = 0
    abs_root = os.path.abspath(path)
    logger.info(f"[{session_id}] Scanning directory: {abs_root}")

    for relative_path, content in parsing.iter_repo_files(abs_root):
        norm_rel = relative_path.replace("\\", "/")
        if not include_secrets and is_sensitive_file(norm_rel):
            skipped_secrets += 1
            continue
        _, file_tags = parsing.get_structure_or_windows(norm_rel, content)
        scanned_files_data[norm_rel] = {
            "content": content,
            "char_count": len(content),
            "tags": file_tags,
        }

    logger.info(
        f"[{session_id}] Scan complete: {len(scanned_files_data)} files "
        f"({skipped_secrets} sensitive file(s) excluded)."
    )
    sessions.mutate(session_id, lambda s: s.update({"scanned_files_data": scanned_files_data}))
    return scanned_files_data


def _structure_for(session: Dict[str, Any], file_path: str, content: str) -> List[Dict[str, Any]]:
    cache: Dict[str, Any] = session.setdefault("structure_cache", {})
    structure = cache.get(file_path)
    if structure is None:
        structure, _ = parsing.get_structure_or_windows(file_path, content)
        cache[file_path] = structure
    return structure


def _enclosing_scope(structure: List[Dict[str, Any]], item: Dict[str, Any]) -> str:
    start = item.get("start_line")
    end = item.get("end_line")
    if start is None:
        return ""
    best = None
    for other in structure:
        if other is item or other.get("type") != "class":
            continue
        o_start = other.get("start_line")
        o_end = other.get("end_line")
        if o_start is None:
            continue
        if o_start <= start and (o_end is None or (end or start) <= o_end):
            if best is None or o_start > best.get("start_line", 0):
                best = other
    return best["name"] if best else ""


# --- Vector Index & Snippet Indexing --------------------------------------
def ensure_active_vector_index(em, wait: bool = False) -> Tuple[Optional[str], Optional[int]]:
    if code_collection is None:
        return None, None
    with _index_create_lock:
        dims = registry.probe_dims(em)
        if em.id not in _ensured_vector_indexes:
            dbmod.ensure_vector_index(code_collection, em, dims)
            _ensured_vector_indexes.add(em.id)
    if wait:
        dbmod.wait_for_index_ready(code_collection, em.index_name)
    return em.index_name, dims


def _index_one_snippet(snippet_data: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    session_id = snippet_data["session_id"]
    codebase_id = snippet_data["codebase_id"]
    em = snippet_data["embedding_model"]
    fast_llm = snippet_data["fast_llm"]

    sessions.incr_progress(session_id, 1)

    file_path = snippet_data["file_path"]
    item_name = snippet_data["item_name"]
    code_to_process = snippet_data["code"]
    static_tags = snippet_data.get("tags", [])
    import_header = snippet_data.get("import_header", "")
    class_ctx = snippet_data.get("class_ctx", "")
    unique_id = f"{codebase_id}-{file_path}::{item_name}"

    if not code_to_process.strip():
        return "skipped", snippet_data

    try:
        analysis = idx.analyze_snippet(
            registry,
            file_path,
            item_name,
            code_to_process,
            model=fast_llm,
            import_header=import_header,
            class_ctx=class_ctx,
            static_tags=static_tags,
        )
        embed_text = idx.build_embedding_text(
            em, file_path, analysis.get("description", ""), code_to_process
        )
        embedding = registry.embed([embed_text], em, kind="doc")[0]

        combined_tags = sorted(set(static_tags + (analysis.get("tags") or [])))
        document = {
            "codebase_id": codebase_id,
            "session_id": session_id,
            "file_path": file_path,
            "item_name": item_name,
            "code": code_to_process,
            "llm_analysis": analysis,
            "tags": combined_tags,
            "updated_at": time.time(),
        }
        code_collection.update_one(
            {"_id": unique_id},
            {"$set": {**document, em.field_path: embedding}},
            upsert=True,
        )
        return "ok", snippet_data
    except Exception as exc:
        logger.error(f"[{session_id}] Failed to index snippet {unique_id}: {exc}")
        return "fail", snippet_data


def _collect_snippets(
    session: Dict[str, Any],
    files_data: Dict[str, Dict[str, Any]],
    session_id: str,
    codebase_id: str,
    em,
    fast_llm: str,
) -> List[Dict[str, Any]]:
    snippets: List[Dict[str, Any]] = []
    for file_path, data in files_data.items():
        content = data["content"]
        structure = _structure_for(session, file_path, content)
        file_ext = os.path.splitext(file_path)[1].lower()
        import_header = parsing.get_import_header(content, file_path)

        for item in structure:
            code_block = parsing.extract_code_block(
                content, item["start_line"], item.get("end_line"), file_ext
            )
            if not code_block.strip():
                continue
            snippets.append({
                "file_path": file_path,
                "item_name": item["name"],
                "code": code_block,
                "session_id": session_id,
                "codebase_id": codebase_id,
                "tags": item.get("tags", []),
                "import_header": import_header,
                "class_ctx": _enclosing_scope(structure, item),
                "embedding_model": em,
                "fast_llm": fast_llm,
            })
    return snippets


def process_and_index_snippets(
    files_data: Dict[str, Dict[str, Any]], session_id: str, codebase_id: str
) -> bool:
    """Index snippets in parallel. Returns True only if all snippets succeeded
    (so failed files aren't prematurely marked clean in codebase_state_collection)."""
    session = sessions.get(session_id)
    if session is None:
        return False

    if code_collection is None:
        # Local-only context compilation and export still work without MongoDB.
        msg = "MongoDB offline — local AST & prompt export ready (vector search disabled)."
        logger.warning(f"[{session_id}] {msg}")
        sessions.mutate(session_id, lambda s: s.update({
            "indexing_status": {"running": False, "progress": 0, "total": 0, "message": msg}
        }))
        return False

    with _model_switch_lock:
        em = registry.active_embedding()
        fast_llm = registry.active_fast_llm

    if not registry.embedding_available(em):
        msg = f"Embedding model '{em.id}' unavailable. Context Compiler works; pull model for vector search."
        logger.warning(f"[{session_id}] {msg}")
        sessions.mutate(session_id, lambda s: s.update({
            "indexing_status": {"running": False, "progress": 0, "total": 0, "message": msg}
        }))
        return False

    try:
        ensure_active_vector_index(em)
    except Exception as exc:
        logger.warning(f"[{session_id}] Could not ensure vector index yet: {exc}")

    snippets = _collect_snippets(session, files_data, session_id, codebase_id, em, fast_llm)
    if not snippets:
        sessions.mutate(session_id, lambda s: s.update({
            "indexing_status": {"running": False, "progress": 0, "total": 0, "message": "No snippets to index"}
        }))
        return True

    workers = 4 if em.provider == "voyage" else 3
    sessions.mutate(session_id, lambda s: s.update({
        "indexing_status": {
            "running": True,
            "progress": 0,
            "total": len(snippets),
            "message": f"Indexing with {em.label}...",
            "model": em.id,
        }
    }))

    failed: List[Dict[str, Any]] = []
    still_failed = 0
    try:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="idx-worker"
        ) as executor:
            futures = {executor.submit(_index_one_snippet, s): s for s in snippets}
            for future in concurrent.futures.as_completed(futures):
                try:
                    status, snip = future.result()
                    if status == "fail":
                        failed.append(snip)
                except Exception as exc:
                    logger.error(f"[{session_id}] Indexing worker raised: {exc}")
                    failed.append(futures[future])

        if failed:
            logger.info(f"[{session_id}] Retrying {len(failed)} failed snippet(s) serially.")
            for snip in failed:
                sessions.incr_progress(session_id, -1)
                status, _ = _index_one_snippet(snip)
                if status == "fail":
                    still_failed += 1

        final_msg = (
            f"Indexing complete ({still_failed} snippet(s) failed)."
            if still_failed
            else "Indexing complete"
        )
        sessions.mutate(session_id, lambda s: s["indexing_status"].update({"message": final_msg}))
        return still_failed == 0
    except Exception as exc:
        logger.exception(f"[{session_id}] Error during parallel indexing: {exc}")
        sessions.mutate(session_id, lambda s: s["indexing_status"].update({
            "message": f"Error during indexing: {exc}"
        }))
        return False
    finally:
        sessions.mutate(session_id, lambda s: s["indexing_status"].update({"running": False}))


def delete_indexed_files(codebase_id: str, file_paths: List[str]) -> None:
    if not file_paths or code_collection is None:
        return
    try:
        code_collection.delete_many({"codebase_id": codebase_id, "file_path": {"$in": file_paths}})
        if codebase_state_collection is not None:
            codebase_state_collection.delete_many(
                {"codebase_id": codebase_id, "file_path": {"$in": file_paths}}
            )
    except Exception as exc:
        logger.error(f"Failed deleting indexed files for {codebase_id}: {exc}")


def background_scan_and_index(session_id: str, path_or_url: str) -> None:
    scan_path: Optional[str] = None
    is_temp_dir = False

    if sessions.get(session_id) is None:
        return

    try:
        repo_info = parse_github_input(path_or_url)
        if repo_info:
            codebase_id = generate_codebase_id(path_or_url)
            sessions.mutate(session_id, lambda s: s.update({
                "codebase_id": codebase_id,
                "source": path_or_url,
                "git_url": repo_info["url"],
                "local_path": None,
                "display_name": repo_info["name"],
                "status": "cloning",
                "message": f"Cloning {repo_info['name']}...",
            }))
            scan_path = clone_repo_to_tempdir(repo_info["url"], depth=1)
            is_temp_dir = True
        else:
            validated_dir = validate_local_scan_path(path_or_url)
            scan_path = str(validated_dir)
            codebase_id = generate_codebase_id(scan_path)
            sessions.mutate(session_id, lambda s: s.update({
                "codebase_id": codebase_id,
                "source": scan_path,
                "git_url": None,
                "local_path": scan_path,
                "display_name": validated_dir.name or scan_path,
            }))

        sessions.mutate(session_id, lambda s: s.update({
            "status": "scanning",
            "message": "Scanning files & building AST index...",
        }))

        files_data = scan_directory(scan_path, session_id)
        session = sessions.get(session_id)
        if session is None:
            return

        if repo_info:
            kept = _keep_clone_for_scout(session_id, scan_path, repo_info["url"])
            if kept:
                scan_path, is_temp_dir = kept, False
                _start_scout(session_id, kept, repo_info["url"])
        else:
            _start_scout(session_id, scan_path)

        # Warm deterministic RepoIndex immediately for fast @mentions / ContextEngineer
        threading.Thread(
            target=_repo_index_for, args=(session,), daemon=True, name="warm-repo-idx"
        ).start()

        current_state = {
            path: hashlib.sha256(data["content"].encode("utf-8")).hexdigest()
            for path, data in files_data.items()
        }

        previous_state: Dict[str, str] = {}
        if codebase_state_collection is not None:
            previous_state = {
                doc["file_path"]: doc["content_hash"]
                for doc in codebase_state_collection.find({"codebase_id": codebase_id})
            }

        previous_paths = set(previous_state.keys())
        current_paths = set(current_state.keys())
        new_files = list(current_paths - previous_paths)
        deleted_files = list(previous_paths - current_paths)
        modified_files = [
            p for p in (previous_paths & current_paths) if previous_state[p] != current_state[p]
        ]

        # Ensure switching to a fresh embedding model triggers full vector coverage
        if code_collection is not None and not (new_files or modified_files):
            active_slug = registry.active_embedding().slug
            try:
                has_any = code_collection.find_one(
                    {"codebase_id": codebase_id, f"embeddings.{active_slug}": {"$exists": True}}
                )
                if has_any is None and code_collection.find_one({"codebase_id": codebase_id}) is None:
                    new_files = list(current_paths)
            except Exception:
                pass

        sessions.mutate(session_id, lambda s: s.update({
            "change_summary": {
                "new": len(new_files),
                "modified": len(modified_files),
                "deleted": len(deleted_files),
            },
            "scan_complete": True,
        }))

        if deleted_files:
            delete_indexed_files(codebase_id, deleted_files)

        files_to_index_paths = new_files + modified_files
        if not files_to_index_paths and not deleted_files:
            sessions.mutate(session_id, lambda s: s.update({
                "status": "complete",
                "message": "Codebase is ready & up-to-date.",
            }))
            return

        indexed_cleanly = True
        if files_to_index_paths:
            # Wipe stale symbol chunks for modified files before re-inserting renamed functions
            if modified_files and code_collection is not None:
                code_collection.delete_many(
                    {"codebase_id": codebase_id, "file_path": {"$in": modified_files}}
                )
            subset = {p: files_data[p] for p in files_to_index_paths}
            indexed_cleanly = process_and_index_snippets(subset, session_id, codebase_id)

        # Atomic bulk upsert of file hashes ONLY when indexing succeeded cleanly
        if indexed_cleanly and codebase_state_collection is not None and current_state:
            ops = [
                UpdateOne(
                    {"codebase_id": codebase_id, "file_path": path},
                    {"$set": {"content_hash": h, "updated_at": time.time()}},
                    upsert=True,
                )
                for path, h in current_state.items()
            ]
            if ops:
                codebase_state_collection.bulk_write(ops, ordered=False)

        sessions.mutate(session_id, lambda s: s.update({
            "status": "complete",
            "message": "All processes complete.",
        }))

    except PermissionError as exc:
        logger.warning(f"[{session_id}] Scan permission denied: {exc}")
        sessions.mutate(session_id, lambda s: s.update({
            "status": "error", "error_message": str(exc)
        }))
    except Exception as exc:
        logger.exception(f"[{session_id}] Error in background scan worker: {exc}")
        sessions.mutate(session_id, lambda s: s.update({
            "status": "error", "error_message": str(exc)
        }))
    finally:
        if is_temp_dir and scan_path and os.path.isdir(scan_path):
            shutil.rmtree(scan_path, ignore_errors=True)


def backfill_embeddings(session_id: str, codebase_id: str, em) -> None:
    if sessions.get(session_id) is None or code_collection is None:
        return
    try:
        if not registry.embedding_available(em):
            msg = f"Embedding model '{em.id}' is not available."
            sessions.mutate(session_id, lambda s: s.update({
                "status": "error",
                "error_message": msg,
                "indexing_status": {"running": False, "progress": 0, "total": 0, "message": msg},
            }))
            return

        ensure_active_vector_index(em)
        query = {"codebase_id": codebase_id, em.field_path: {"$exists": False}}
        docs = list(
            code_collection.find(query, {"_id": 1, "file_path": 1, "code": 1, "llm_analysis": 1})
        )
        total = len(docs)
        sessions.mutate(session_id, lambda s: s.update({
            "indexing_status": {
                "running": True,
                "progress": 0,
                "total": total,
                "message": f"Re-embedding with {em.label}...",
                "model": em.id,
            }
        }))

        if total > 0:
            batch = max(1, em.batch_size)
            for i in range(0, total, batch):
                chunk = docs[i : i + batch]
                texts = [
                    idx.build_embedding_text(
                        em,
                        d.get("file_path", ""),
                        (d.get("llm_analysis") or {}).get("description", ""),
                        d.get("code", ""),
                    )
                    for d in chunk
                ]
                try:
                    vecs = registry.embed(texts, em, kind="doc")
                    ops = [
                        UpdateOne({"_id": d["_id"]}, {"$set": {em.field_path: v}})
                        for d, v in zip(chunk, vecs)
                    ]
                    if ops:
                        code_collection.bulk_write(ops, ordered=False)
                except Exception as exc:
                    logger.error(f"[{session_id}] Backfill batch failed: {exc}")

                sessions.mutate(session_id, lambda s: s["indexing_status"].update({
                    "progress": min(total, i + len(chunk))
                }))

        dbmod.wait_for_index_ready(code_collection, em.index_name, timeout=120)
        sessions.mutate(session_id, lambda s: s.update({
            "status": "complete",
            "message": f"Now searching with {em.label}.",
            "indexing_status": {
                "running": False,
                "progress": total,
                "total": total,
                "message": "Re-embedding complete",
            },
        }))
    except Exception as exc:
        logger.exception(f"[{session_id}] Backfill error: {exc}")
        sessions.mutate(session_id, lambda s: s.update({
            "status": "error",
            "error_message": str(exc),
        }))
        sessions.mutate(session_id, lambda s: s["indexing_status"].update({"running": False}))


# --- Preselected UI Blocks & Cursor-Style @Mention Compiler ---------------
def build_preselected(session: Dict[str, Any], data: Dict[str, Any]) -> List[Dict[str, Any]]:
    scanned = session.get("scanned_files_data", {})
    blocks: List[Dict[str, Any]] = []

    snippets = data.get("custom_snippets")
    for snippet in snippets if isinstance(snippets, list) else []:
        if not isinstance(snippet, dict):
            continue
        blocks.append({
            "source": snippet.get("source", "custom snippet"),
            "content": str(snippet.get("content") or ""),
            "path": snippet.get("path"),
            "kind": "snippet",
            "fidelity": "excerpt",
        })

    summaries = data.get("selected_summaries")
    for summary in summaries if isinstance(summaries, list) else []:
        if not isinstance(summary, dict):
            continue
        desc = f"summary of {summary.get('name') or summary.get('path')}"
        blocks.append({
            "source": desc,
            "content": str(summary.get("content") or ""),
            "path": summary.get("path"),
            "kind": "summary",
            "fidelity": "summary",
        })

    selected = data.get("selected_items")
    for file_path, items in (selected.items() if isinstance(selected, dict) else []):
        if file_path not in scanned or not isinstance(items, list):
            continue
        content = scanned[file_path]["content"]
        if "__all__" in items:
            blocks.append({"source": f"FILE: {file_path}", "content": content, "path": file_path,
                           "kind": "file", "fidelity": "full"})
            continue
        structure = _structure_for(session, file_path, content)
        item_map = {s["name"]: s for s in structure}
        file_ext = os.path.splitext(file_path)[1].lower()
        for item_name in items:
            if item_name in item_map:
                item_data = item_map[item_name]
                block = parsing.extract_code_block(
                    content, item_data["start_line"], item_data.get("end_line"), file_ext
                )
                blocks.append({
                    "source": f"{file_path} ({item_data.get('type')}: {item_name})",
                    "content": block,
                    "path": file_path,
                    "kind": "symbol",
                    "fidelity": "snippet",
                    "lines": f"{item_data.get('start_line')}-{item_data.get('end_line')}",
                })
    return blocks


def _capture_git_diff(local_path: Optional[str], staged: bool = False) -> str:
    """Capture unstaged/staged git diff for @diff / @staged mentions."""
    if not local_path or not os.path.isdir(local_path):
        return ""
    cmd = ["git", "diff", "--staged"] if staged else ["git", "diff", "HEAD"]
    try:
        res = subprocess.run(
            cmd,
            cwd=local_path,
            capture_output=True,
            text=True,
            timeout=GIT_DIFF_TIMEOUT,
            env=_safe_git_env(),
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout[:120_000]  # Cap massive lockfile diffs
    except Exception as exc:
        logger.debug(f"git diff capture skipped: {exc}")
    return ""


def _render_compact_tree(paths: List[str], max_entries: int = 400) -> str:
    sorted_paths = sorted(paths)
    shown = sorted_paths[:max_entries]
    extra = len(sorted_paths) - len(shown)
    out = "\n".join(shown)
    if extra > 0:
        out += f"\n... (+{extra} more files)"
    return out


def resolve_cursor_mentions(
    session: Dict[str, Any], raw_task: str
) -> Tuple[str, List[Dict[str, Any]], List[str]]:
    """Parse Cursor-style @mentions out of a user prompt:
    - @tree             -> attaches compact repository file tree
    - @diff / @git:diff -> attaches current working tree git diff
    - @staged           -> attaches staged git diff
    - @path/to/file.py  -> attaches exact or fuzzy-matched file
    - @SymbolName       -> attaches matching function/class block across repo
    """
    scanned: Dict[str, Dict[str, Any]] = session.get("scanned_files_data", {})
    all_paths = list(scanned.keys())
    resolved_blocks: List[Dict[str, Any]] = []
    resolved_tokens: List[str] = []
    seen_sources: set[str] = set()

    mentions = MENTION_RE.findall(raw_task or "")
    def file_block(path: str) -> Dict[str, Any]:
        full = scanned[path]["content"]
        content = full[:MAX_FILE_BYTES_IN_PROMPT]
        block = {"source": f"FILE:{path}", "path": path, "kind": "file", "fidelity": "full",
                 "content": content}
        if len(content) < len(full):
            block["fidelity"] = "snippet"
            block["lines"] = f"1-{content.count(chr(10)) + 1}"
        return block

    for token in mentions:
        clean = token.rstrip(".,;:!?")
        low = clean.lower()

        if low == "tree":
            src = "REPO_TREE"
            if src not in seen_sources:
                resolved_blocks.append({
                    "source": src,
                    "path": "__tree__",
                    "kind": "tree",
                    "fidelity": "tree",
                    "content": _render_compact_tree(all_paths),
                })
                seen_sources.add(src)
                resolved_tokens.append(f"@{clean} -> repository tree")
            continue

        if low in ("diff", "git:diff", "staged", "git:staged"):
            is_staged = "staged" in low
            diff_text = _capture_git_diff(session.get("local_path"), staged=is_staged)
            src = "GIT_STAGED_DIFF" if is_staged else "GIT_WORKING_DIFF"
            if not diff_text:
                resolved_tokens.append(f"@{clean} -> (no {'staged' if is_staged else 'uncommitted'} changes)")
            elif src not in seen_sources:
                resolved_blocks.append({
                    "source": src,
                    "path": "__git_diff__",
                    "kind": "diff",
                    "fidelity": "diff",
                    "content": diff_text,
                })
                seen_sources.add(src)
                resolved_tokens.append(f"@{clean} -> {src}")
            continue

        # 1. Exact or suffix file path match
        exact_or_suffix = [
            p for p in all_paths if p == clean or p.endswith(f"/{clean}")
        ]
        if exact_or_suffix:
            # Pick shortest path match (closest to root)
            best_path = min(exact_or_suffix, key=len)
            if _blocked_path(best_path):
                resolved_tokens.append(f"@{clean} -> blocked (sensitive file)")
                continue
            src = f"FILE:{best_path}"
            if src not in seen_sources:
                resolved_blocks.append(file_block(best_path))
                seen_sources.add(src)
                resolved_tokens.append(f"@{clean} -> {best_path}")
            continue

        # 2. Folder prefix match (e.g. @xplorer/routes/)
        folder_prefix = clean.rstrip("/") + "/"
        folder_matches = [p for p in all_paths
                          if p.startswith(folder_prefix) and not _blocked_path(p)][:8]
        if folder_matches:
            for p in folder_matches:
                src = f"FILE:{p}"
                if src not in seen_sources:
                    resolved_blocks.append(file_block(p))
                    seen_sources.add(src)
            resolved_tokens.append(f"@{clean}/ -> {len(folder_matches)} file(s)")
            continue

        # 3. Symbol match across AST structures (e.g. @ChatAgent or @hybrid_search)
        found = False
        for p, fdata in scanned.items():
            structure = _structure_for(session, p, fdata["content"])
            hit = next((item for item in structure if item.get("name") == clean), None)
            if hit:
                found = True
                src = f"SYMBOL:{p}::{clean}"
                if src not in seen_sources and not _blocked_path(p):
                    ext = os.path.splitext(p)[1].lower()
                    block = parsing.extract_code_block(
                        fdata["content"], hit["start_line"], hit.get("end_line"), ext
                    )
                    resolved_blocks.append({
                        "source": src,
                        "path": p,
                        "kind": "symbol",
                        "fidelity": "snippet",
                        "symbol": clean,
                        "lines": f"{hit.get('start_line')}-{hit.get('end_line')}",
                        "content": block,
                    })
                    seen_sources.add(src)
                    resolved_tokens.append(f"@{clean} -> {p}:{hit.get('start_line')}")
                break
        if not found:
            resolved_tokens.append(f"@{clean} -> (not found)")

    return raw_task.strip(), resolved_blocks, resolved_tokens


def _normalize_pins(raw: Any, scanned: Dict[str, Any]) -> Dict[str, List[str]]:
    """ContextEngineer pins are {path: [symbol, ...] | ["__all__"]}. Also accepts
    the legacy {"files": [path, ...]} shape. Unknown/sensitive paths are dropped."""
    pins: Dict[str, List[str]] = {}
    if not isinstance(raw, dict):
        return pins
    legacy = raw.get("files") if "files" not in scanned else None
    if isinstance(legacy, list):
        for p in legacy:
            if isinstance(p, str):
                pins[p] = ["__all__"]
    for path, items in raw.items():
        if path == "files" and legacy is not None:
            continue
        if isinstance(items, str):
            items = [items]
        if isinstance(path, str) and isinstance(items, list):
            pins[path] = [i for i in items if isinstance(i, str)] or ["__all__"]
    return {p: v for p, v in pins.items() if p in scanned and not _blocked_path(p)}


def _blocked_path(path: Any) -> bool:
    """Never ship (or edit) credentials, whichever of the two sensitivity lists flags them."""
    if not isinstance(path, str) or not path or path.startswith("__"):
        return False
    return is_sensitive_file(path) or is_sensitive_path(path)


# --- Pipeline & Repo Index Helpers ----------------------------------------
def resolve_repo_for_session(
    session: Dict[str, Any]
) -> Tuple[Optional[str], bool, Optional[Callable[[], None]]]:
    local_path = session.get("local_path")
    if local_path and os.path.isdir(local_path):
        return local_path, pipe.git_available(local_path), None

    git_url = session.get("git_url")
    if git_url:
        try:
            temp_dir = clone_repo_to_tempdir(git_url, depth=80)
            return temp_dir, True, (lambda: shutil.rmtree(temp_dir, ignore_errors=True))
        except Exception as exc:
            logger.warning(f"Pipeline clone failed for {git_url}: {exc}")
            return None, False, None

    return None, False, None


def _session_has_git(session: Optional[Dict[str, Any]]) -> bool:
    if not session:
        return False
    local_path = session.get("local_path")
    if local_path and os.path.isdir(local_path):
        return pipe.git_available(local_path)
    return bool(session.get("git_url"))


def _repo_index_for(session: Dict[str, Any]) -> RepoIndex:
    with _repo_index_lock:
        index = session.get("repo_index")
        if index is None:
            files = {
                p: d["content"] for p, d in session.get("scanned_files_data", {}).items()
            }
            index = RepoIndex(files)
            session["repo_index"] = index
        return index


# --- Scout (Wayfinder agentic search), optional ---------------------------
def _set_scout(session_id: str, **fields: Any) -> None:
    def update(s: Dict[str, Any]) -> None:
        state = dict(s.get("scout") or {})
        state.update(fields, updated_at=time.time())
        s["scout"] = state
    sessions.mutate(session_id, update)


def _scout_lifecycle(session_id: str, scan_path: str, git_url: Optional[str] = None) -> None:
    """Background: policy check -> model warm-up trigger -> `scout sync --wait`."""
    try:
        checkout = sb.git_checkout(scan_path)
        if checkout is None:
            _set_scout(session_id, state="blocked", reason="Scout needs a git checkout (this scan has none).")
            return
        root, prefix = checkout
        allowed, reason = sb.check_policy(scout_cfg, root, git_url)
        if not allowed:
            _set_scout(session_id, state="blocked", reason=reason, root=None)
            return
        _set_scout(session_id, state="syncing", reason=reason, root=root, prefix=prefix, error=None)
        try:
            # Scale-to-zero model: start the cold start now so the first search is fast.
            scout_client.warm(root, trigger=True)
            _set_scout(session_id, warm_started_at=time.time())
        except sb.ScoutError as exc:
            logger.info(f"[{session_id}] Scout warm-up trigger failed: {exc.code}")
        status = scout_client.sync(root, wait=True)
        ready = status.get("state") in ("ready", "partial")
        _set_scout(session_id, state="ready" if ready else "error", index_state=status.get("state"),
                   coverage=status.get("coverage"),
                   error=None if ready else f"Index state is {status.get('state')!r} after sync.")
    except sb.ScoutError as exc:
        logger.warning(f"[{session_id}] Scout unavailable: {exc.code}: {exc.message}")
        _set_scout(session_id, state="error", error=f"{exc.code}: {exc.message}"[:300])
    except Exception as exc:
        logger.exception(f"[{session_id}] Scout lifecycle failed")
        _set_scout(session_id, state="error", error=type(exc).__name__)


def _start_scout(session_id: str, scan_path: str, git_url: Optional[str] = None) -> None:
    if not scout_cfg.enabled:
        return
    _set_scout(session_id, state="checking", reason=None, error=None)
    threading.Thread(target=_scout_lifecycle, args=(session_id, scan_path, git_url), daemon=True,
                     name=f"scout-{session_id[:6]}").start()


def _keep_clone_for_scout(session_id: str, clone_path: str, repo_url: str) -> Optional[str]:
    """GitHub scans clone into a temp dir that is deleted afterwards; scout needs a
    checkout that lives on. Keep public clones in the scout checkout cache."""
    if not scout_cfg.enabled:
        return None
    slug = sb.github_slug(repo_url)
    allowed, reason = sb.check_policy(scout_cfg, clone_path, repo_url)
    if not allowed or not slug:
        _set_scout(session_id, state="blocked", reason=reason)
        return None
    try:
        return sb.adopt_checkout(clone_path, scout_cfg.checkout_cache, slug)
    except OSError as exc:
        _set_scout(session_id, state="error", error=f"Could not keep the clone for scout ({exc}).")
        return None


def _session_scout(session: Optional[Dict[str, Any]], want: bool = True) -> Optional[sb.SessionScout]:
    state = (session or {}).get("scout") or {}
    if not want or not scout_cfg.enabled or state.get("state") != "ready" or not state.get("root"):
        return None
    return sb.SessionScout(scout_client, state["root"], session.get("scanned_files_data", {}),
                           prefix=state.get("prefix") or "")


def _scout_public(session: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    state = (session or {}).get("scout") or {}
    return {
        "configured": scout_cfg.enabled,
        "reason": state.get("reason") or scout_cfg.disabled_reason,
        "state": state.get("state") or "off",
        "error": state.get("error"),
        "coverage": state.get("coverage"),
        "indexState": state.get("index_state"),
        "warmStartedAt": state.get("warm_started_at"),
        "repoPolicy": scout_cfg.repo_policy,
    }


# --- Flask Routes ---------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/scan", methods=["POST"])
def scan():
    data = get_json_body()
    path_or_url = (data.get("path") or ".").strip() or "."

    # Fail fast synchronously on obviously invalid local paths before spawning worker
    if not parse_github_input(path_or_url):
        try:
            validate_local_scan_path(path_or_url)
        except PermissionError as exc:
            return jsonify({"error": str(exc)}), 403
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    session_id, _ = sessions.create()
    thread = threading.Thread(
        target=background_scan_and_index,
        args=(session_id, path_or_url),
        daemon=True,
        name=f"scan-{session_id[:6]}",
    )
    thread.start()
    return jsonify({"sessionId": session_id}), 202


@app.route("/scan_status/<session_id>")
def get_scan_status(session_id: str):
    session = sessions.get(session_id)
    if not session:
        return jsonify({"error": "Session not found."}), 404

    include_content = request.args.get("includeContent", "true").lower() != "false"
    response_data: Dict[str, Any] = {
        "status": session.get("status"),
        "message": session.get("message"),
        "error": session.get("error_message"),
        "displayName": session.get("display_name"),
        "indexingStatus": session.get("indexing_status", {}),
        "changeSummary": session.get("change_summary"),
        "scout": _scout_public(session),
    }

    if session.get("scan_complete") and not session.get("files_sent"):
        files_data = session.get("scanned_files_data", {})
        files_for_frontend = [
            {
                "path": path,
                "char_count": data["char_count"],
                "tags": data["tags"],
                **({"content": data["content"]} if include_content else {}),
            }
            for path, data in files_data.items()
        ]
        files_for_frontend.sort(key=lambda x: x["path"])
        response_data["files"] = files_for_frontend
        sessions.mutate(session_id, lambda s: s.update({"files_sent": True}))

    return jsonify(response_data)


@app.route("/file_content", methods=["POST"])
def get_file_content():
    """On-demand single-file fetch so large repos can poll /scan_status?includeContent=false."""
    data = get_json_body()
    session = sessions.get(data.get("sessionId"))
    file_path = data.get("path")
    if not session or not file_path:
        return jsonify({"error": "Valid sessionId and path are required."}), 400
    f_entry = session.get("scanned_files_data", {}).get(file_path)
    if not f_entry:
        return jsonify({"error": "File not found."}), 404
    return jsonify({"path": file_path, "content": f_entry["content"], "char_count": f_entry["char_count"]})


@app.route("/structure", methods=["POST"])
def get_structure():
    data = get_json_body()
    file_path = data.get("path")
    session = sessions.get(data.get("sessionId"))
    if not file_path or not session:
        return jsonify({"error": "Valid file path and session ID are required."}), 400

    scanned_files_data = session.get("scanned_files_data", {})
    if file_path not in scanned_files_data:
        return jsonify({"error": "File not found in scanned data for this session."}), 404

    content = scanned_files_data[file_path]["content"]
    return jsonify(_structure_for(session, file_path, content))


@app.route("/extract_snippet", methods=["POST"])
def extract_snippet():
    data = get_json_body()
    file_path = data.get("path")
    item_name = data.get("name")
    session = sessions.get(data.get("sessionId"))
    if not all([file_path, item_name, session]):
        return jsonify({"error": "File path, item name, and valid session ID are required."}), 400

    scanned_files_data = session.get("scanned_files_data", {})
    if file_path not in scanned_files_data:
        return jsonify({"error": "File not found in scanned data."}), 404

    content = scanned_files_data[file_path]["content"]
    structure = _structure_for(session, file_path, content)
    item_data = next((item for item in structure if item["name"] == item_name), None)
    if not item_data:
        return jsonify({"error": f"Item '{item_name}' not found in '{file_path}'"}), 404

    file_ext = os.path.splitext(file_path)[1].lower()
    block_content = parsing.extract_code_block(
        content, item_data["start_line"], item_data.get("end_line"), file_ext
    )
    return jsonify({"content": block_content})


@app.route("/summarize", methods=["POST"])
def summarize():
    data = get_json_body()
    session = sessions.get(data.get("sessionId"))
    file_path = data.get("path")
    item_name = data.get("name")
    if not session or not file_path:
        return jsonify({"error": "Valid session ID and file path are required."}), 400

    scanned_files_data = session.get("scanned_files_data", {})
    if file_path not in scanned_files_data:
        return jsonify({"error": "File not found in scanned data."}), 404

    if item_name:
        if code_collection is None:
            return jsonify({"error": "Database not available to fetch snippet summary."}), 503
        document = code_collection.find_one({
            "codebase_id": session.get("codebase_id"),
            "file_path": file_path,
            "item_name": item_name,
        })
        summary_text = ((document or {}).get("llm_analysis") or {}).get("summary")
        if summary_text:
            return jsonify({"answer": summary_text})
        return jsonify({"answer": "Summary not found in the index. It may still be processing."})

    summary_cache: Dict[str, str] = session.setdefault("summary_cache", {})
    if file_path in summary_cache:
        return jsonify({"answer": summary_cache[file_path]})

    content = scanned_files_data[file_path]["content"]
    try:
        answer = idx.summarize_long_text(
            registry, content, model=registry.active_fast_llm, label=file_path
        )
    except Exception as exc:
        return jsonify({"error": f"Summarization failed: {exc}"}), 500

    if "unavailable" not in answer.lower():
        summary_cache[file_path] = answer
    return jsonify({"answer": answer})


# --- Export: @mentions + context compiler -> paste-ready prompt ----------
# The /gemini/* paths are kept as aliases of the model-agnostic routes.
@app.route("/mentions/autocomplete", methods=["GET"])
@app.route("/gemini/autocomplete", methods=["GET"])
def mentions_autocomplete():
    """ Powers Cursor-style '@' autocomplete dropdown in the UI:
    GET /mentions/autocomplete?sessionId=...&q=agent """
    session = sessions.get(request.args.get("sessionId"))
    if not session:
        return jsonify({"items": []})
    q = (request.args.get("q") or "").strip().lower()
    scanned = session.get("scanned_files_data", {})

    suggestions: List[Dict[str, str]] = [
        {"token": "@tree", "kind": "special", "label": "Full repository file tree"},
        {"token": "@diff", "kind": "special", "label": "Uncommitted git diff (HEAD)"},
        {"token": "@staged", "kind": "special", "label": "Staged git diff (--staged)"},
    ]
    for path in scanned.keys():
        if not q or q in path.lower():
            suggestions.append({"token": f"@{path}", "kind": "file", "label": path})
        if len(suggestions) >= 35:
            break

    # Include top symbol matches if query >= 2 chars
    if len(q) >= 2 and len(suggestions) < 50:
        for path, fdata in scanned.items():
            for sym in _structure_for(session, path, fdata["content"]):
                name = sym.get("name", "")
                if q in name.lower():
                    suggestions.append({
                        "token": f"@{name}",
                        "kind": sym.get("type", "symbol"),
                        "label": f"{name} ({path})",
                    })
                    if len(suggestions) >= 50:
                        break
            if len(suggestions) >= 50:
                break

    if q:
        suggestions = [s for s in suggestions if q in s["token"].lower() or q in s["label"].lower()]
    return jsonify({"items": suggestions[:30]})


@app.route("/export/compile", methods=["POST"])
@app.route("/gemini/compile", methods=["POST"])
def export_compile():
    """Compile a paste-ready prompt for any model: @mentions + UI selections
    (explicit context) + ContextEngineer auto-retrieval (optionally scout) for the
    rest of the budget, wrapped in a strict response contract that /import/* parses."""
    data = get_json_body()
    session = sessions.get(data.get("sessionId"))
    if not session or not session.get("scanned_files_data"):
        return jsonify({"error": "Invalid session or repository scan not ready."}), 400

    raw_task = data.get("task")
    if not isinstance(raw_task, str) or not raw_task.strip():
        return jsonify({"error": "Provide a 'task' (supports @file, @folder/, @Symbol, @diff, @staged, @tree)."}), 400
    if len(raw_task) > 50_000:
        return jsonify({"error": "Task is too long (max 50,000 characters)."}), 400

    output_mode = data.get("outputMode") or rt.DEFAULT_OUTPUT_MODE
    if output_mode not in rt.OUTPUT_MODES:
        return jsonify({"error": f"Unknown outputMode '{output_mode}'.",
                        "allowed": list(rt.OUTPUT_MODES)}), 400

    try:
        budget = int(data.get("budget") or 120_000)
    except (TypeError, ValueError):
        budget = 120_000
    budget = max(2_000, min(budget, 1_500_000))

    include_tree = _as_bool(data.get("includeTree"), True)
    auto_expand = _as_bool(data.get("autoExpand"), True)
    use_llm = _as_bool(data.get("useLlm"), False)
    use_index = _as_bool(data.get("useIndex"), True)
    use_scout = _as_bool(data.get("useScout"), False)
    intent = data.get("intent") if data.get("intent") in INTENTS else "auto"
    scanned = session["scanned_files_data"]

    clean_task, mention_blocks, resolved_mentions = resolve_cursor_mentions(session, raw_task)
    explicit: List[Dict[str, Any]] = []
    for block in mention_blocks + build_preselected(session, data):
        if _blocked_path(block.get("path")):
            resolved_mentions.append(f"blocked sensitive file: {block['path']}")
            continue
        explicit.append(block)
    explicit_tokens = sum(est_tokens(b.get("content", "")) + 25 for b in explicit)

    # Whole files the user already supplied: pinned so the engineer expands from
    # them (imports, callers, tests), then dropped from its output to avoid duplicates.
    full_paths = {b["path"] for b in explicit if b.get("fidelity") == "full" and b.get("path") in scanned}
    pins = _normalize_pins(data.get("pinned"), scanned)
    pins.update({p: ["__all__"] for p in full_paths})

    tree_str = ""
    if include_tree and not any(b.get("kind") == "tree" for b in explicit):
        tree_str = _render_compact_tree(list(scanned.keys()))
    overhead = 1_500 + 2 * est_tokens(clean_task) + est_tokens(tree_str)
    remaining = budget - explicit_tokens - overhead

    auto_blocks: List[Dict[str, Any]] = []
    repo_map = ""
    engineer_meta: Dict[str, Any] = {}
    if auto_expand and remaining >= 1_500:
        engineer = ContextEngineer(
            _repo_index_for(session),
            registry=registry,
            coll=code_collection,
            codebase_id=session.get("codebase_id"),
            repo_path=session.get("local_path"),
            repo_name=session.get("display_name") or "repo",
            scout=_session_scout(session) if use_scout else None,
        )
        excluded_cost = sum(scanned[p]["char_count"] // 4 + 40 for p in full_paths)
        result = None
        try:
            for event in engineer.run(
                clean_task,
                budget_tokens=remaining + excluded_cost,
                intent=intent,
                use_llm=use_llm,
                use_index=bool(code_collection is not None and use_index),
                pinned=pins,
            ):
                if event.get("type") == "result":
                    result = event["result"]
        except Exception as exc:
            logger.exception("Export compile: context engineer failed")
            engineer_meta = {"error": f"Auto-retrieval failed: {exc}"}
        if result and engineer.last_pack:
            auto_blocks = [b for b in engineer.last_pack["blocks"]
                           if b["path"] not in full_paths and not _blocked_path(b["path"])]
            repo_map = engineer.last_pack["repo_map"]
            engineer_meta = {
                "intent": result["intent"],
                "usedTokens": result["used_tokens"],
                "scout": bool(engineer.scout is not None and engineer._scout_result is not None),
                "stats": result["stats"],
                "selections": [
                    {k: s[k] for k in ("path", "tier", "role", "reasons")}
                    for s in result["selections"]
                    if s["tier"] != "dropped" and s["path"] not in full_paths
                ][:40],
            }
    elif auto_expand:
        engineer_meta = {"skipped": "Explicit context already fills the budget."}

    if repo_map:
        tree_str = ""  # the engineer's repo map is a richer, budget-aware tree

    # Version tags let the import warn when a file changed after this export.
    for block in explicit + auto_blocks:
        path = block.get("path")
        if path in scanned and block.get("fidelity") in ("full", "snippet", "symbol"):
            block["sha"] = cs.content_tag(scanned[path]["content"])

    prompt, approx_tokens, redacted = rt.build_prompt(
        repo_name=session.get("display_name") or "repo",
        task=clean_task,
        explicit_blocks=explicit,
        auto_blocks=auto_blocks,
        repo_map=repo_map,
        tree=tree_str,
        output_mode=output_mode,
    )

    return jsonify({
        "prompt": prompt,
        "geminiPrompt": prompt,  # legacy key
        "responseFormat": rt.mode_format(output_mode),
        "approxTokens": approx_tokens,
        "budgetTokens": budget,
        "overBudget": approx_tokens > budget,
        "resolvedMentions": resolved_mentions,
        "pinnedCount": len(explicit),
        "autoCount": len(auto_blocks),
        "outputMode": output_mode,
        "secretsRedacted": redacted,
        "engineerMeta": engineer_meta,
    })


@app.route("/changes/schema", methods=["GET"])
def changes_schema():
    """The xplorer.changes/1 contract, for callers that use structured output APIs
    (Gemini responseSchema, OpenAI response_format, Ollama format, ...)."""
    return jsonify({
        "id": cs.SCHEMA_ID,
        "jsonSchema": cs.json_schema(),
        "defaultMode": rt.DEFAULT_OUTPUT_MODE,
        "modes": {name: {"label": m["label"], "format": m["format"], "contract": m["contract"]}
                  for name, m in rt.OUTPUT_MODES.items()},
    })


# --- Import: any model's answer -> preview -> apply -> undo ---------------
_import_apply_lock = threading.Lock()


def _session_root(session: Dict[str, Any]) -> Optional[str]:
    local_path = session.get("local_path")
    if local_path and os.path.isdir(local_path):
        return os.path.realpath(local_path)
    return None


def _fold(text: str) -> str:
    """Filesystem-safe comparison key: APFS/NTFS ignore case, and fold e.g. 'ſ' to 's'."""
    return unicodedata.normalize("NFKC", text).casefold()


def _edit_guard(rel: str) -> Optional[str]:
    parts = [_fold(p) for p in rel.split("/")]
    if any(p in NO_WRITE_DIRS for p in parts[:-1]) or parts[-1] == ".git":
        return f"Refusing to edit generated/tooling paths: {rel}"
    if _blocked_path(rel) or _blocked_path("/".join(parts)):
        return f"Refusing to edit a sensitive file: {rel}"
    return None


def _safe_target(root: str, rel: str) -> str:
    """Check that existing ancestors resolve inside the root and reject symlinked files."""
    target = os.path.join(root, *rel.split("/"))
    probe = target
    while not os.path.lexists(probe):
        probe = os.path.dirname(probe)
    real = os.path.realpath(probe)
    if os.path.commonpath([real, root]) != root:
        raise PermissionError(f"{rel} resolves outside the repository.")
    if any(_fold(p) in NO_WRITE_DIRS for p in Path(os.path.relpath(real, root)).parts):
        raise PermissionError(f"{rel} resolves into a protected directory.")
    if os.path.islink(target):
        raise PermissionError(f"{rel} is a symlink; refusing to edit through it.")
    return target


def _file_reader(session: Dict[str, Any]) -> Callable[[str], Optional[str]]:
    """Current text of a repo file (None if it doesn't exist). Reads the disk for
    local scans so previews are computed against what will actually be edited."""
    root = _session_root(session)
    scanned = session.get("scanned_files_data", {})

    def read(rel: str) -> Optional[str]:
        if root is None:
            entry = scanned.get(rel)
            return entry["content"] if entry else None
        target = _safe_target(root, rel)
        if not os.path.lexists(target):
            return None
        if not os.path.isfile(target):
            raise PermissionError(f"{rel} is not a regular file.")
        if os.path.getsize(target) > MAX_EDIT_FILE_BYTES:
            raise ValueError(f"{rel} is larger than {MAX_EDIT_FILE_BYTES // (1024 * 1024)} MB.")
        with open(target, "rb") as fh:
            raw = fh.read()
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError(f"{rel} is not UTF-8 text; refusing to edit it.") from None

    return read


def _plan_import(session: Dict[str, Any], answer: str) -> Dict[str, Any]:
    resolver = rt.make_path_resolver(session.get("scanned_files_data", {}).keys(), guard=_edit_guard)
    return rt.plan_answer(rt.parse_answer(answer), _file_reader(session), resolver)


def _atomic_write(target: str, text: str) -> None:
    parent = os.path.dirname(target)
    os.makedirs(parent, exist_ok=True)
    mode = stat.S_IMODE(os.stat(target).st_mode) if os.path.exists(target) else 0o644
    fd, tmp = tempfile.mkstemp(dir=parent, prefix=".xplorer-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _refresh_session_files(session_id: str, changes: Dict[str, Optional[str]]) -> bool:
    """Push written files back into the session (tree, @mentions, ContextEngineer)
    and re-index them in the background when MongoDB is available."""
    def update(s: Dict[str, Any]) -> None:
        scanned = s.setdefault("scanned_files_data", {})
        for path, text in changes.items():
            s.get("structure_cache", {}).pop(path, None)
            s.get("summary_cache", {}).pop(path, None)
            if text is None:
                scanned.pop(path, None)
                continue
            content = text.replace("\r\n", "\n")
            _, tags = parsing.get_structure_or_windows(path, content)
            scanned[path] = {"content": content, "char_count": len(content), "tags": tags}
        s["repo_index"] = None

    with _repo_index_lock:
        sessions.mutate(session_id, update)

    session = sessions.get(session_id)
    live_scout = _session_scout(session)
    if live_scout is not None:
        def resync() -> None:
            try:
                scout_client.sync(live_scout.root, wait=False)  # starts a background `scout sync`
            except sb.ScoutError as exc:
                logger.info(f"[{session_id}] Scout re-sync after import failed: {exc.code}")
        threading.Thread(target=resync, daemon=True, name=f"scout-resync-{session_id[:6]}").start()
    codebase_id = session.get("codebase_id") if session else None
    if code_collection is None or not codebase_id:
        return False

    def reindex() -> None:
        try:
            live = sessions.get(session_id) or {}
            scanned = live.get("scanned_files_data", {})
            updated = {p: scanned[p] for p, t in changes.items() if t is not None and p in scanned}
            removed = [p for p, t in changes.items() if t is None]
            code_collection.delete_many({"codebase_id": codebase_id, "file_path": {"$in": list(changes)}})
            delete_indexed_files(codebase_id, removed)
            if updated and process_and_index_snippets(updated, session_id, codebase_id) \
                    and codebase_state_collection is not None:
                codebase_state_collection.bulk_write([
                    UpdateOne(
                        {"codebase_id": codebase_id, "file_path": p},
                        {"$set": {"content_hash": hashlib.sha256(d["content"].encode("utf-8")).hexdigest(),
                                  "updated_at": time.time()}},
                        upsert=True,
                    )
                    for p, d in updated.items()
                ], ordered=False)
        except Exception:
            logger.exception(f"[{session_id}] Re-index after import failed")

    threading.Thread(target=reindex, daemon=True, name=f"reindex-{session_id[:6]}").start()
    return True


def _answer_from_request(data: Dict[str, Any]):
    answer = data.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return None, (jsonify({"error": "Paste the model's answer first."}), 400)
    if len(answer) > rt.MAX_ANSWER_CHARS:
        return None, (jsonify({"error": "Answer is too large (max 2,000,000 characters)."}), 413)
    return answer, None


@app.route("/import/preview", methods=["POST"])
@app.route("/gemini/answer/preview", methods=["POST"])
def import_preview():
    """Dry run: parse a model's answer (JSON changes or text blocks) and show
    exactly what would change."""
    data = get_json_body()
    session = sessions.get(data.get("sessionId"))
    if not session:
        return jsonify({"error": "Invalid or expired session. Please scan a repository again."}), 400
    answer, err = _answer_from_request(data)
    if err:
        return err
    output_mode = data.get("outputMode") if data.get("outputMode") in rt.OUTPUT_MODES else rt.DEFAULT_OUTPUT_MODE

    plan = _plan_import(session, answer)
    payload = rt.plan_to_json(plan)
    can_apply = _session_root(session) is not None
    payload.update({
        "canApply": can_apply,
        "applyBlockedReason": None if can_apply else
            "This session was scanned from GitHub, so there is no local checkout to edit. Download the patch instead.",
        "patch": "".join(f["diff"] for f in payload["files"] if f["status"] == "ok"),
        "repairPrompt": rt.build_repair_prompt(
            repo_name=session.get("display_name") or "repo",
            task=str(data.get("task") or ""),
            plan=plan,
            output_mode=output_mode,
        ),
        "undoDepth": len(session.get("import_undo") or []),
    })
    return jsonify(payload)


@app.route("/import/apply", methods=["POST"])
@app.route("/gemini/answer/apply", methods=["POST"])
def import_apply():
    """Write the selected files from a previewed answer. Each file is verified
    against its preview hash and written atomically; failures attempt rollback."""
    guard = _require_same_origin_json()
    if guard:
        return guard
    data = get_json_body()
    session_id = data.get("sessionId")
    session = sessions.get(session_id)
    if not session:
        return jsonify({"error": "Invalid or expired session. Please scan a repository again."}), 400
    answer, err = _answer_from_request(data)
    if err:
        return err
    paths = data.get("paths")
    base_hashes = data.get("baseHashes")
    if not isinstance(paths, list) or not paths or not all(isinstance(p, str) for p in paths) \
            or len(paths) > 200:
        return jsonify({"error": "'paths' must be a non-empty list of file paths."}), 400
    if not isinstance(base_hashes, dict):
        return jsonify({"error": "'baseHashes' from the preview are required."}), 400
    root = _session_root(session)
    if root is None:
        return jsonify({"error": "Applying edits requires a local scan; download the patch instead."}), 400

    with _import_apply_lock:
        plan = _plan_import(session, answer)
        by_path = {f.path: f for f in plan["files"]}
        selected = []
        for path in dict.fromkeys(paths):
            f = by_path.get(path)
            if f is None:
                return jsonify({"error": f"{path} is not edited by this answer."}), 400
            if f.status != "ok":
                return jsonify({"error": f"{path} cannot be applied: {f.error or f.status}."}), 409
            if path not in base_hashes or f.base_hash != base_hashes[path]:
                return jsonify({"error": f"{path} changed since the preview. Preview again before applying.",
                                "stale": path}), 409
            selected.append(f)
        chosen = {f.path for f in selected}
        for f in selected:
            partner = f.renamed_to or f.renamed_from
            if partner and partner not in chosen:
                return jsonify({"error": f"{f.renamed_from or f.path} → {f.renamed_to or f.path} is a rename: "
                                         "apply both files together."}), 400

        written = []
        try:
            for f in selected:
                target = _safe_target(root, f.path)
                if f.after is None:
                    os.remove(target)
                else:
                    _atomic_write(target, f.after)
                written.append(f)
        except Exception as exc:
            logger.exception("Import apply failed; rolling back")
            rollback_failed = []
            for w in reversed(written):
                try:
                    target = _safe_target(root, w.path)
                    if w.before is None:
                        os.remove(target)
                    else:
                        _atomic_write(target, w.before)
                except Exception:
                    logger.exception(f"Rollback failed for {w.path}")
                    rollback_failed.append(w.path)
            if rollback_failed:
                return jsonify({
                    "error": f"Writing failed ({exc}); rollback failed for: "
                             f"{', '.join(rollback_failed)}. Check those files and rescan the repository.",
                    "rollbackFailed": rollback_failed,
                }), 500
            return jsonify({"error": f"Writing failed ({exc}); {len(written)} file(s) rolled back."}), 500

        entry = {
            "id": uuid.uuid4().hex[:12],
            "at": time.time(),
            "files": [{"path": f.path, "before": f.before, "afterHash": f.after_hash} for f in selected],
        }

        def push(s: Dict[str, Any]) -> None:
            stack = s.setdefault("import_undo", [])
            stack.append(entry)
            del stack[:-IMPORT_UNDO_DEPTH]

        sessions.mutate(session_id, push)
        reindexing = _refresh_session_files(session_id, {f.path: f.after for f in selected})

    return jsonify({
        "applied": [{"path": f.path, "created": not f.exists, "deleted": f.after is None,
                     "charCount": len(f.after.replace("\r\n", "\n")) if f.after is not None else 0}
                    for f in selected],
        "undoId": entry["id"],
        "undoDepth": len(sessions.get(session_id).get("import_undo") or []),
        "reindexing": reindexing,
    })


@app.route("/import/undo", methods=["POST"])
@app.route("/gemini/answer/undo", methods=["POST"])
def import_undo():
    """Revert the most recent apply, but only if none of its files were changed since."""
    guard = _require_same_origin_json()
    if guard:
        return guard
    data = get_json_body()
    session_id = data.get("sessionId")
    session = sessions.get(session_id)
    if not session:
        return jsonify({"error": "Invalid or expired session. Please scan a repository again."}), 400
    root = _session_root(session)
    if root is None:
        return jsonify({"error": "Nothing to undo for a GitHub scan."}), 400

    with _import_apply_lock:
        stack = session.get("import_undo") or []
        if not stack:
            return jsonify({"error": "Nothing to undo."}), 400
        entry = stack[-1]
        read = _file_reader(session)
        conflicts = []
        applied_content: Dict[str, Optional[str]] = {}
        for item in entry["files"]:
            current = read(item["path"])
            if item["afterHash"] is None:  # the apply deleted (or renamed away) this file
                ok = current is None
            else:
                ok = current is not None and rt.sha256(current) == item["afterHash"]
            if ok:
                applied_content[item["path"]] = current
            else:
                conflicts.append(item["path"])
        if conflicts:
            return jsonify({"error": "These files changed after the apply, so undo was refused: "
                                     + ", ".join(conflicts), "conflicts": conflicts}), 409

        restored: Dict[str, Optional[str]] = {}
        try:
            for item in entry["files"]:
                target = _safe_target(root, item["path"])
                if item["before"] is None:
                    os.remove(target)
                else:
                    _atomic_write(target, item["before"])
                restored[item["path"]] = item["before"]
        except Exception as exc:
            logger.exception("Import undo failed; restoring applied state")
            rollback_failed = []
            for path in reversed(restored):
                try:
                    if applied_content[path] is None:
                        os.remove(_safe_target(root, path))
                    else:
                        _atomic_write(_safe_target(root, path), applied_content[path])
                except Exception:
                    logger.exception(f"Undo rollback failed for {path}")
                    rollback_failed.append(path)
            if rollback_failed:
                return jsonify({
                    "error": f"Undo failed ({exc}); restoring the applied state failed for: "
                             f"{', '.join(rollback_failed)}. Check those files and rescan the repository.",
                    "rollbackFailed": rollback_failed,
                }), 500
            return jsonify({"error": f"Undo failed ({exc}); applied files were restored. Try again."}), 500
        sessions.mutate(session_id, lambda s: s["import_undo"].pop())
        _refresh_session_files(session_id, restored)

    return jsonify({
        "restored": [{"path": p, "deleted": t is None,
                      "charCount": len(t.replace("\r\n", "\n")) if t is not None else 0}
                     for p, t in restored.items()],
        "undoDepth": len(sessions.get(session_id).get("import_undo") or []),
    })


# --- Existing Chat, Search, Pipeline & Context Routes ---------------------
@app.route("/chat", methods=["POST"])
def chat():
    data = get_json_body()
    session = sessions.get(data.get("sessionId"))
    if not session:
        return jsonify({"error": "Invalid or expired session. Please scan a repository again."}), 400

    user_question = (data.get("question") or "").strip()
    if not user_question:
        return jsonify({"error": "No user question found in the request."}), 400

    clean_q, mention_blocks, _ = resolve_cursor_mentions(session, user_question)
    preselected = mention_blocks + build_preselected(session, data)

    agent = ChatAgent(registry, code_collection, config,
                      scout=_session_scout(session, _as_bool(data.get("useScout"), True)))
    try:
        answer, trace = agent.answer(
            session.get("codebase_id"),
            clean_q,
            history=data.get("history", []),
            preselected=preselected,
        )
    except Exception as exc:
        logger.error(f"Chat agent failed: {exc}")
        return jsonify({"error": f"Chat failed: {exc}"}), 500
    return jsonify({"answer": answer, "trace": trace})


@app.route("/chat/stream", methods=["POST"])
def chat_stream():
    data = get_json_body()
    session = sessions.get(data.get("sessionId"))
    if not session:
        return jsonify({"error": "Invalid or expired session. Please scan a repository again."}), 400

    user_question = (data.get("question") or "").strip()
    if not user_question:
        return jsonify({"error": "No user question found in the request."}), 400

    clean_q, mention_blocks, _ = resolve_cursor_mentions(session, user_question)
    preselected = mention_blocks + build_preselected(session, data)
    codebase_id = session.get("codebase_id")
    history = data.get("history", [])
    agent = ChatAgent(registry, code_collection, config,
                      scout=_session_scout(session, _as_bool(data.get("useScout"), True)))

    def generate():
        try:
            for event in agent.run(codebase_id, clean_q, history=history, preselected=preselected):
                yield f"data: {json.dumps(event, default=str)}\n\n"
        except Exception as exc:
            logger.error(f"Chat stream failed: {exc}")
            yield f"data: {json.dumps({'type': 'answer', 'answer': f'[Error: {exc}]', 'trace': {}})}\n\n"

    return sse_response(generate)


@app.route("/search", methods=["POST"])
def search():
    data = get_json_body()
    if data.get("engine") == "scout":
        session = sessions.get(data.get("sessionId"))
        query = (data.get("query") or "").strip()
        live_scout = _session_scout(session)
        if not query or live_scout is None:
            return jsonify({"error": "Scout search needs a query and a session whose scout index is ready.",
                            "scout": _scout_public(session)}), 400
        try:
            hits = live_scout.search(query, k=10)
        except sb.ScoutError as exc:
            return jsonify({"error": f"Scout search failed: {exc.message}"}), 502
        return jsonify([{"file_path": h["path"], "item_name": f"L{h['start']}-{h['end']}",
                         "code": h["snippet"], "score": h["score"], "engine": "scout",
                         "scoreDetails": {"value": h["score"] or 0}, "tags": ["scout"],
                         "llm_analysis": {"summary": h["why"] or "scout semantic hit"}} for h in hits])

    if code_collection is None:
        return jsonify({"error": "Search is not available. Check MongoDB configuration."}), 503

    query = (data.get("query") or "").strip()
    session = sessions.get(data.get("sessionId"))
    if not query or not session:
        return jsonify({"error": "Valid search query and sessionId are required."}), 400

    codebase_id = session.get("codebase_id")
    if not codebase_id:
        return jsonify({"error": "Could not determine codebase for this session."}), 400

    em = registry.active_embedding()
    if not registry.embedding_available(em):
        return jsonify({"error": f"Embedding model '{em.id}' is unavailable."}), 503

    try:
        query_embedding = registry.embed([query], em, kind="query")[0]
        results = dbmod.hybrid_search(
            code_collection, codebase_id, query, query_embedding, em, limit=10
        )
        return jsonify(results)
    except Exception as exc:
        logger.error(f"Search error: {exc}")
        return jsonify({"error": f"An error occurred during search: {exc}"}), 500


@app.route("/pipelines/templates")
def pipelines_templates():
    session = sessions.get(request.args.get("sessionId"))
    has_git = _session_has_git(session)
    return jsonify({
        "has_git": has_git,
        "templates": pipe.builtin_templates(has_git),
        "approaches": pipe.approach_catalog(has_git),
    })


@app.route("/pipelines/plan", methods=["POST"])
def pipelines_plan():
    data = get_json_body()
    ask = (data.get("ask") or "").strip()
    if not ask:
        return jsonify({"error": "An 'ask' is required."}), 400
    approach = data.get("approach", "thorough")
    model = (data.get("model") or "").strip() or None
    has_git = _session_has_git(sessions.get(data.get("sessionId")))
    try:
        spec = pipe.plan_pipeline(registry, ask, approach=approach, has_git=has_git, model=model)
        return jsonify({"spec": spec, "approaches": pipe.approach_catalog(has_git)})
    except Exception as exc:
        logger.error(f"Pipeline planning failed: {exc}")
        return jsonify({"error": f"Planning failed: {exc}"}), 500


@app.route("/pipelines/run", methods=["POST"])
def pipelines_run():
    data = get_json_body()
    session = sessions.get(data.get("sessionId"))
    spec = data.get("spec")
    ask = data.get("ask", "")
    if not session:
        return jsonify({"error": "Invalid or expired session. Please scan a repository again."}), 400
    if not isinstance(spec, dict) or not spec.get("steps"):
        return jsonify({"error": "A pipeline spec with at least one step is required."}), 400

    repo_path, has_git, cleanup = resolve_repo_for_session(session)
    runner = pipe.PipelineRunner(
        registry,
        code_collection,
        session.get("codebase_id"),
        repo_path=repo_path,
        has_git=has_git,
        runs_collection=pipeline_runs_collection,
    )

    def generate():
        try:
            for event in runner.run(spec, ask=ask):
                yield f"data: {json.dumps(event, default=str)}\n\n"
        except Exception as exc:
            logger.error(f"Pipeline run failed: {exc}")
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"
        finally:
            if cleanup:
                cleanup()

    return sse_response(generate)


@app.route("/pipelines/run_step", methods=["POST"])
def pipelines_run_step():
    data = get_json_body()
    session = sessions.get(data.get("sessionId"))
    spec = data.get("spec")
    step_id = data.get("stepId")
    if not session:
        return jsonify({"error": "Invalid or expired session. Please scan a repository again."}), 400
    if not isinstance(spec, dict) or not spec.get("steps") or not step_id:
        return jsonify({"error": "Valid 'spec' and 'stepId' are required."}), 400

    target = next((s for s in spec.get("steps", []) if s.get("id") == step_id), None)
    if target and target.get("type") == "git":
        repo_path, has_git, cleanup = resolve_repo_for_session(session)
    else:
        repo_path, has_git, cleanup = None, False, None

    runner = pipe.PipelineRunner(
        registry,
        code_collection,
        session.get("codebase_id"),
        repo_path=repo_path,
        has_git=has_git,
        runs_collection=pipeline_runs_collection,
    )

    def generate():
        try:
            for event in runner.run_step(
                spec,
                step_id,
                ask=data.get("ask", ""),
                run_id=data.get("runId"),
                prior_trail=data.get("trail"),
            ):
                yield f"data: {json.dumps(event, default=str)}\n\n"
        except Exception as exc:
            logger.error(f"Pipeline step re-run failed: {exc}")
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"
        finally:
            if cleanup:
                cleanup()

    return sse_response(generate)


@app.route("/pipelines/runs")
def pipelines_runs():
    if pipeline_runs_collection is None:
        return jsonify({"runs": []})
    session = sessions.get(request.args.get("sessionId"))
    codebase_id = session.get("codebase_id") if session else None
    query = {"codebase_id": codebase_id} if codebase_id else {}
    runs = list(
        pipeline_runs_collection.find(query, {"trail": 0, "spec": 0})
        .sort("created_at", -1)
        .limit(25)
    )
    return jsonify({"runs": runs})


@app.route("/pipelines/runs/<run_id>")
def pipelines_run_detail(run_id: str):
    if pipeline_runs_collection is None:
        return jsonify({"error": "No run store available."}), 404
    run = pipeline_runs_collection.find_one({"_id": run_id})
    if not run:
        return jsonify({"error": "Run not found."}), 404
    return jsonify(run)


@app.route("/context/engineer", methods=["POST"])
def context_engineer():
    data = get_json_body()
    session = sessions.get(data.get("sessionId"))
    if not session:
        return jsonify({"error": "Invalid or expired session. Please scan a repository again."}), 400
    if not session.get("scanned_files_data"):
        return jsonify({"error": "The scan hasn't produced any files yet."}), 400

    raw_task = (data.get("task") or "").strip()
    if not raw_task:
        return jsonify({"error": "Describe the task you want context for."}), 400

    # @mentions pin their files (or symbols) into the pack.
    clean_task, mention_blocks, resolved_mentions = resolve_cursor_mentions(session, raw_task)
    scanned = session["scanned_files_data"]
    pinned = _normalize_pins(data.get("pinned"), scanned)
    for b in mention_blocks:
        p = b.get("path")
        if p not in scanned or _blocked_path(p):
            continue
        if b.get("kind") == "symbol" and pinned.get(p) != ["__all__"]:
            pinned.setdefault(p, [])
            if b["symbol"] not in pinned[p]:
                pinned[p].append(b["symbol"])
        else:
            pinned[p] = ["__all__"]

    try:
        budget = int(data.get("budget") or 64_000)
    except (TypeError, ValueError):
        budget = 64_000
    budget = max(1_000, min(budget, 1_500_000))
    intent = data.get("intent") if data.get("intent") in INTENTS else "auto"

    engineer = ContextEngineer(
        _repo_index_for(session),
        registry=registry,
        coll=code_collection,
        codebase_id=session.get("codebase_id"),
        repo_path=session.get("local_path"),
        repo_name=session.get("display_name") or "repo",
        scout=_session_scout(session, _as_bool(data.get("useScout"), False)),
    )

    def generate():
        try:
            if resolved_mentions:
                yield f"data: {json.dumps({'type': 'mentions', 'resolved': resolved_mentions})}\n\n"
            for event in engineer.run(
                clean_task,
                budget_tokens=budget,
                intent=intent,
                use_llm=bool(data.get("useLlm", True)),
                use_index=bool(code_collection is not None and data.get("useIndex", True)),
                pinned=pinned,
            ):
                yield f"data: {json.dumps(event, default=str)}\n\n"
        except Exception as exc:
            logger.exception("Context engineering failed")
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"

    return sse_response(generate)


# --- Model & Health Routes ------------------------------------------------
@app.route("/scout/status")
def scout_status():
    return jsonify(_scout_public(sessions.get(request.args.get("sessionId"))))


@app.route("/scout/sync", methods=["POST"])
def scout_sync():
    """Re-run policy check + warm-up + sync for the session's checkout."""
    data = get_json_body()
    session_id = data.get("sessionId")
    session = sessions.get(session_id)
    if not session:
        return jsonify({"error": "Invalid or expired session."}), 400
    if not scout_cfg.enabled:
        return jsonify({"error": f"Scout is off: {scout_cfg.disabled_reason}"}), 400
    root = (session.get("scout") or {}).get("root") or session.get("local_path")
    if not root:
        return jsonify({"error": "This scan has no checkout for scout."}), 400
    if (session.get("scout") or {}).get("state") in ("checking", "syncing"):
        return jsonify(_scout_public(session)), 202
    _start_scout(session_id, root, session.get("git_url"))
    return jsonify(_scout_public(sessions.get(session_id))), 202


@app.route("/scout/warm", methods=["POST"])
def scout_warm():
    """Trigger the model cold start (~1 s); the model is ready a few minutes later."""
    session = sessions.get(get_json_body().get("sessionId"))
    live_scout = _session_scout(session)
    if live_scout is None:
        return jsonify({"error": "Scout is not ready for this session.", "scout": _scout_public(session)}), 400
    try:
        scout_client.warm(live_scout.root, trigger=True)
    except sb.ScoutError as exc:
        return jsonify({"error": exc.message}), 502
    _set_scout(session["id"], warm_started_at=time.time())
    return jsonify(_scout_public(sessions.get(session["id"])))


@app.route("/health")
def health():
    data = registry.health()
    data["scout"] = {"configured": scout_cfg.enabled, "reason": scout_cfg.disabled_reason,
                     "repoPolicy": scout_cfg.repo_policy}
    data["mongo"] = {"up": False, "indexes": []}
    if code_collection is not None and mongo_client is not None:
        try:
            mongo_client.admin.command("ping")
            data["mongo"]["up"] = True
            data["mongo"]["indexes"] = dbmod.index_states(code_collection)
        except Exception as exc:
            data["mongo"]["error"] = str(exc)
    return jsonify(data)


@app.route("/models")
def models():
    em_active = registry.active_embedding()
    embedding_models = [
        m.to_dict(available=registry.embedding_available(m))
        for m in registry.embedding_catalog()
    ]
    return jsonify({
        "embedding_models": embedding_models,
        "chat_models": registry.chat_model_catalog(),
        "active": {
            "embedding": em_active.id,
            "llm": registry.active_llm,
            "fast_llm": registry.active_fast_llm,
        },
    })


def _valid_chat_model_ids() -> set[str]:
    catalog = registry.chat_model_catalog() or []
    ids: set[str] = set()
    for item in catalog:
        if isinstance(item, str):
            ids.add(item)
        elif isinstance(item, dict):
            for key in ("id", "name", "model"):
                if item.get(key):
                    ids.add(str(item[key]))
    return ids


@app.route("/models/select", methods=["POST"])
def models_select():
    data = get_json_body()
    session_id = data.get("sessionId")
    changed_embedding = False
    valid_chat_ids = _valid_chat_model_ids()

    with _model_switch_lock:
        for field, attr in (("llm", "active_llm"), ("fast_llm", "active_fast_llm")):
            requested = (data.get(field) or "").strip()
            if requested:
                if not SAFE_MODEL_NAME_RE.match(requested):
                    return jsonify({"error": f"Invalid model identifier for '{field}'."}), 400
                if valid_chat_ids and requested not in valid_chat_ids:
                    return jsonify({"error": f"Unknown chat model: '{requested}'."}), 400
                setattr(registry, attr, requested)

        req_emb = (data.get("embedding_id") or "").strip()
        if req_emb and req_emb != registry.active_embedding_id:
            em = registry.get_embedding(req_emb)
            if em is None:
                return jsonify({"error": f"Unknown embedding model: {req_emb}"}), 400
            if not registry.embedding_available(em):
                return jsonify({"error": f"Embedding model '{em.id}' is not available yet."}), 400
            registry.active_embedding_id = req_emb
            changed_embedding = True

        response = {
            "active": {
                "embedding": registry.active_embedding_id,
                "llm": registry.active_llm,
                "fast_llm": registry.active_fast_llm,
            },
            "reembedding": False,
        }

    session = sessions.get(session_id) if changed_embedding else None
    if session and session.get("codebase_id") and code_collection is not None:
        em = registry.active_embedding()
        codebase_id = session["codebase_id"]
        sessions.mutate(session_id, lambda s: s.update({
            "status": "scanning",
            "message": f"Re-embedding with {em.label}...",
            "files_sent": True,
            "indexing_status": {
                "running": True,
                "progress": 0,
                "total": 0,
                "message": "Starting re-embed...",
            },
        }))
        threading.Thread(
            target=backfill_embeddings,
            args=(session_id, codebase_id, em),
            daemon=True,
            name=f"backfill-{session_id[:6]}",
        ).start()
        response["reembedding"] = True

    return jsonify(response)


@app.route("/models/pull", methods=["POST"])
def models_pull():
    data = get_json_body()
    model_name = (data.get("model") or "").strip().removeprefix("ollama/")
    if not model_name or not SAFE_MODEL_NAME_RE.match(model_name):
        return jsonify({"error": "A valid model name is required."}), 400

    def generate():
        try:
            for progress in registry.pull_stream(model_name):
                yield f"data: {json.dumps(progress)}\n\n"
            yield f"data: {json.dumps({'status': 'done'})}\n\n"
        except Exception as exc:
            logger.error(f"Model pull failed for {model_name}: {exc}")
            yield f"data: {json.dumps({'status': 'error', 'error': str(exc)})}\n\n"

    return sse_response(generate)


# --- Backend Initialization -----------------------------------------------
_backend_initialized = False
_backend_init_lock = threading.Lock()


def init_backend() -> None:
    global _backend_initialized, mongo_client, db, code_collection, codebase_state_collection, pipeline_runs_collection
    with _backend_init_lock:
        if _backend_initialized:
            return
        _backend_initialized = True

        try:
            if not config.mdb_uri:
                raise ValueError("MDB_URI is not set.")
            mongo_client = MongoClient(config.mdb_uri, serverSelectionTimeoutMS=8000)
            mongo_client.admin.command("ping")
            logger.info("MongoDB client connected.")
            db, code_collection, codebase_state_collection = dbmod.setup_database_and_collection(
                mongo_client, config.db_name, config.collection_name
            )
            if code_collection is not None:
                dbmod.ensure_text_index(code_collection)
                if codebase_state_collection is not None:
                    codebase_state_collection.create_index(
                        [("codebase_id", 1), ("file_path", 1)], unique=True
                    )
                pipeline_runs_collection = db[f"{config.collection_name}_pipeline_runs"]
                pipeline_runs_collection.create_index("codebase_id")
                pipeline_runs_collection.create_index("created_at")
                atexit.register(mongo_client.close)
        except (ConnectionFailure, ValueError, OperationFailure) as exc:
            logger.warning(
                f"MongoDB unavailable ({exc}). Running in stateless AST + prompt export mode."
            )
            mongo_client = db = code_collection = codebase_state_collection = pipeline_runs_collection = None

        try:
            active_id, auto = registry.resolve_startup_embedding()
            if auto:
                logger.warning(f"Configured embedding unavailable; fell back to '{active_id}'.")
            logger.info(f"Active embedding model: {registry.active_embedding_id}")
        except Exception as exc:
            logger.warning(f"Startup embedding check skipped: {exc}")


init_backend()


if __name__ == "__main__":
    host = config.flask_host or "127.0.0.1"
    port = int(config.flask_port or 5000)
    if host not in ("127.0.0.1", "localhost", "::1") and not ALLOWED_ROOTS:
        logger.warning(
            f"SECURITY WARNING: Binding to non-loopback host '{host}' without XPLORER_ALLOWED_ROOTS set! "
            "Set XPLORER_ALLOWED_ROOTS=/path/to/projects to sandbox local filesystem access."
        )

    print("--- code-xplorer ---")
    print(f"Embedding: {registry.active_embedding_id} | LLM: {registry.active_llm}")
    print(f"Server:    http://{host}:{port}")
    print("Export:    POST /export/compile (@file, @symbol, @diff, @tree) -> any model")
    print(f"Import:    POST /import/preview|apply|undo ({cs.SCHEMA_ID} JSON, SEARCH/REPLACE, diffs)")
    print(f"Scout:     {'enabled' if scout_cfg.enabled else 'off — ' + str(scout_cfg.disabled_reason)}")
    print("-----------------------------------------------")
    app.run(host=host, port=port, debug=False, threaded=True)