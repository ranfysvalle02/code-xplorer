"""Context engineer: compile the *right* context for a task into a paste-ready
`PROMPT.txt` (and a human-readable `context.md`).

Instead of dumping search hits until a character cap, every candidate file is
assigned one of four fidelity tiers and packed into a token budget:

    full      the complete file           (primary edit targets, small files)
    snippets  import header + exact units  (big files where only a few units matter)
    skeleton  signatures/contracts only    (dependencies: exact APIs, ~10-20% of the tokens)
    summary   a one-line purpose in the repo map (peripheral files)

Pipeline (each stage emits a trace event, like the chat agent):

    analyze  -> deterministic repo index: units, symbols, local import graph, BM25
    plan     -> intent + keywords + likely files/symbols (fast LLM, heuristic fallback)
    retrieve -> lexical BM25 + hybrid vector/full-text search + task mentions + git
    expand   -> imports (skeleton), definitions of used symbols, callers, tests
    pack     -> budget knapsack: demote under pressure, promote/coalesce with slack
    gap      -> optional LLM check for anything an engineer would have to guess
    compile  -> context.md + PROMPT.txt, every block carrying a "why" receipt

Everything works without an LLM or an index (deterministic mode); those only
sharpen the selection when available.
"""
import ast
import logging
import math
import os
import posixpath
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from typing import List

from pydantic import BaseModel, Field

from . import parsing

logger = logging.getLogger("xplorer.context")

TIERS = ("full", "snippets", "skeleton", "summary")
TIER_LABELS = {"full": "full file", "snippets": "focused snippets",
               "skeleton": "skeleton (signatures)", "summary": "summary only"}
TIER_MARKS = {"full": "[F]", "snippets": "[S]", "skeleton": "[K]", "summary": "[·]"}
INTENTS = ("implement", "debug", "refactor", "review", "explain")
BUDGET_PRESETS = (4000, 8000, 16000, 24000, 32000, 64000, 128000)

# Role priority (lower = more important) and how far each role may be promoted.
_ROLE_PRIORITY = {"pinned": 0, "primary": 1, "relevant": 2, "gap": 3, "definition": 4,
                  "test": 5, "caller": 6, "dependency": 7}
_SMALL_FILE_TOKENS = 600

_STOPWORDS = set("""
a an the and or but if then else of to in on at by for with from into onto about as is are was
were be been being it its this that these those there here we you i me my our your their them
they he she his her do does did done doing can could should would will shall may might must
please make makes made need needs want wants so such than too very just also not no yes how
what why when where which who whom whose all any some each every more most less few many much
use using used get gets set sets new add adds added adding change changes changed changing
update updates updated updating create creates created implement implementing implemented fix
fixes fixed fixing bug bugs issue issues work works working code codebase file files function
functions method methods class classes thing things way like let lets support supports
explain review refactor debug help into across within without other only same still even
""".split())

_INTENT_PATTERNS = [
    ("debug", r"\b(bugs?|fix(es|ing)?|errors?|exceptions?|traceback|crash(es|ing)?|fail(s|ed|ing|ure)?|"
              r"broken|wrong|debug|doesn'?t work|not working|regression|stack ?trace|invalid|"
              r"unexpected(ly)?|undefined|hangs?|stuck|timeouts?|times out|50[0-9]|40[0-9]|"
              r"why (do|does|did|am|is|are) (i|we|it|users?|they) (get|see|hit|receive))\b"),
    ("refactor", r"\b(refactor\w*|rename|clean ?up|restructure|simplif\w+|reorganiz\w+|dedupe|"
                 r"deduplicate|split up|extract (a|the|into)|move .* (to|into))\b"),
    ("review", r"\b(review|audit|security|vulnerab\w*|risks?|smells?|assess\w*|harden\w*)\b"),
    ("implement", r"\b(add|implement|create|build|support|introduce|feature|enable|allow|integrate|"
                  r"write|make)\b"),
    ("explain", r"(\?\s*$|\b(explain|how (does|do|is)|what (is|does|are)|walk me|understand|overview|"
                r"describe|where (is|are|does))\b)"),
]

_TEST_PATH_RE = re.compile(
    r"(^|/)(tests?|__tests__|spec)/|(^|/)test_[^/]+$|_test\.\w+$|\.(test|spec)\.\w+$")
_IDENT_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
_SUBWORD_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
_COMMON_SYMBOLS = {"__init__", "main", "run", "get", "set", "init", "setup", "index", "test",
                   "update", "create", "delete", "load", "save", "start", "stop", "close",
                   "open", "read", "write", "render", "handle", "process", "call", "default",
                   "constructor", "toString", "file_contents", "app", "self", "cls",
                   # builtin / stdlib method names that collide with user symbols
                   "add", "append", "extend", "insert", "remove", "pop", "clear", "copy", "keys",
                   "values", "items", "join", "split", "strip", "format", "replace", "find",
                   "search", "match", "sub", "sort", "sorted", "filter", "map", "reduce", "send",
                   "emit", "encode", "decode", "dump", "dumps", "loads", "parse", "compile",
                   "exec", "list", "dict", "next", "iter", "len", "print", "log", "info",
                   "warning", "error", "debug", "exists", "then", "catch", "push", "slice",
                   "forEach", "fetch", "json", "text", "wrapper", "decorator", "inner", "callback"}


def est_tokens(text):
    """~4 chars/token: the same heuristic the UI's context meter uses."""
    return (len(text or "") + 3) // 4


# Context packs get pasted into third-party tools: never ship secrets.
_SENSITIVE_NAMES = {".env", ".npmrc", ".pypirc", ".netrc", ".htpasswd", "id_rsa", "id_dsa",
                    "id_ecdsa", "id_ed25519", "credentials", "credentials.json", "secrets.json",
                    "secrets.yml", "secrets.yaml", "service-account.json"}
_SENSITIVE_EXTS = {".pem", ".key", ".p12", ".pfx", ".jks", ".keystore", ".der", ".kdbx"}
_SAFE_ENV_SUFFIXES = (".example", ".sample", ".template", ".dist", ".defaults")
_SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_\-]{20,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b|\bgithub_pat_[A-Za-z0-9_]{40,}\b"),
    re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    re.compile(r"\b[rs]k_live_[0-9A-Za-z]{20,}\b"),
    re.compile(r"\bpa-[A-Za-z0-9_\-]{30,}\b"),  # Voyage AI
]


def is_sensitive_path(path):
    name = posixpath.basename(path.replace(os.sep, "/")).lower()
    if name.startswith(".env") and not name.endswith(_SAFE_ENV_SUFFIXES):
        return True
    return name in _SENSITIVE_NAMES or os.path.splitext(name)[1] in _SENSITIVE_EXTS


def redact_secrets(text):
    """Replace high-confidence secret formats; returns (text, count)."""
    count = 0
    for pat in _SECRET_PATTERNS:
        text, n = pat.subn("<redacted-secret>", text)
        count += n
    return text, count


def _stem(tok):
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


@lru_cache(maxsize=200_000)
def _ident_tokens(ident):
    low = ident.lower().strip("_$")
    if len(low) < 2:
        return ()
    out = [_stem(low)]
    parts = [p.lower() for p in _SUBWORD_RE.findall(ident)]
    if len(parts) > 1:
        out.extend(_stem(p) for p in parts if len(p) >= 2)
    return tuple(out)


def tokenize(text):
    """Identifier-aware tokens: whole identifiers plus their snake/camel subwords."""
    out = []
    for ident in _IDENT_RE.findall(text or ""):
        out.extend(_ident_tokens(ident))
    return out


def detect_intent(task, with_confidence=False):
    """Keyword intent detection; falls back to "implement". With
    `with_confidence`, also returns whether a pattern actually matched."""
    text = (task or "").lower()
    for intent, pattern in _INTENT_PATTERNS:
        if re.search(pattern, text):
            return (intent, True) if with_confidence else intent
    return ("implement", False) if with_confidence else "implement"


def _is_test_path(path):
    return bool(_TEST_PATH_RE.search(path.replace(os.sep, "/")))


def _fence(text, lang=""):
    longest = max((len(m) for m in re.findall(r"`{3,}", text or "")), default=0)
    ticks = "`" * max(3, longest + 1)
    return f"{ticks}{lang}\n{text.rstrip()}\n{ticks}"


_LANG_BY_EXT = {".py": "python", ".js": "javascript", ".jsx": "jsx", ".ts": "typescript",
                ".tsx": "tsx", ".go": "go", ".rs": "rust", ".java": "java", ".rb": "ruby",
                ".md": "markdown", ".json": "json", ".yml": "yaml", ".yaml": "yaml",
                ".html": "html", ".css": "css", ".sh": "bash", ".sql": "sql", ".toml": "toml",
                ".c": "c", ".h": "c", ".cpp": "cpp", ".cs": "csharp", ".kt": "kotlin",
                ".php": "php", ".swift": "swift"}


def _lang(path):
    return _LANG_BY_EXT.get(os.path.splitext(path)[1].lower(), "")


# ------------------------------------------------------------------ repo index
@dataclass
class Unit:
    path: str
    name: str
    kind: str
    start: int
    end: int
    idents: set = field(default_factory=set)
    calls: set = field(default_factory=set)
    nested: bool = False


@dataclass
class FileInfo:
    path: str
    content: str
    tokens: int
    units: list
    imports: set = field(default_factory=set)
    imported_by: set = field(default_factory=set)
    is_test: bool = False
    is_code: bool = False


_CODE_EXTS = {".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".go", ".rs", ".java", ".kt",
              ".cs", ".rb", ".php", ".swift", ".scala", ".c", ".h", ".cc", ".cpp", ".hpp", ".dart",
              ".vue", ".svelte"}
_CALL_RE = re.compile(r"(\.?)([A-Za-z_$][\w$]*)\s*\(")


def _distinctive(name):
    core = name.strip("_")
    return "_" in core or core != core.lower() or len(core) >= 8


def _call_names(code, own_name):
    """Names called in `code`. Attribute calls (`x.chat(`) only count for
    distinctive names, so `self.ollama.chat(` doesn't link to an unrelated `chat`."""
    out = set()
    for dot, name in _CALL_RE.findall(code):
        if name != own_name and (not dot or _distinctive(name)):
            out.add(name)
    return out


class RepoIndex:
    """Deterministic, LLM-free index over a repo's files. Build once per scan and
    reuse across compiles."""

    def __init__(self, files):
        self.files = {}
        self.symbols = defaultdict(list)       # name -> [(path, unit name)]
        self._skeletons = {}
        self._render_cache = {}
        self.purposes = {}                     # path -> one-line purpose (from the index, if any)
        self._py_import_specs = {}

        for path, content in files.items():
            path = path.replace(os.sep, "/")
            if is_sensitive_path(path):
                continue
            units = []
            ext = os.path.splitext(path)[1].lower()
            py_tree = None
            if ext == ".py":
                try:
                    py_tree = ast.parse(content)
                except (SyntaxError, ValueError):
                    py_tree = None
            try:
                structure = parsing.get_structure_fast(path, content, py_tree)
            except Exception:
                structure = []
            all_lines = content.splitlines()
            n_lines = len(all_lines) or 1
            for item in structure:
                start = item.get("start_line") or 1
                end = item.get("end_line")
                if not end:
                    # The JS/TS regex's leading \s* can start a match on a preceding blank line.
                    while start < n_lines and not all_lines[start - 1].strip():
                        start += 1
                    end = _js_unit_end(all_lines, content, start, ext)
                end = min(end, n_lines)
                # Pull decorators (@app.route(...), @dataclass, @Component) into the unit.
                while item.get("type") != "block" and start > 1 \
                        and all_lines[start - 2].lstrip().startswith("@"):
                    start -= 1
                code = "\n".join(all_lines[start - 1:end])
                units.append(Unit(path, item["name"], item.get("type", "block"), start, end,
                                  set(_IDENT_RE.findall(code)), _call_names(code, item["name"])))
            funcs = [u for u in units if u.kind == "function"]
            for u in units:
                u.nested = u.kind == "function" and any(
                    o is not u and o.start < u.start and u.end <= o.end for o in funcs)
                if u.kind in ("function", "class", "interface") and not u.nested:
                    self.symbols[u.name].append((path, u.name))
            self.files[path] = FileInfo(path, content, est_tokens(content), units,
                                        is_test=_is_test_path(path), is_code=ext in _CODE_EXTS)
            self._py_import_specs[path] = _python_import_specs(py_tree) if py_tree is not None else []

        self._suffix_index = self._build_suffix_index()
        for info in self.files.values():
            info.imports = self._resolve_imports(info) - {info.path}
        for info in self.files.values():
            for dep in info.imports:
                self.files[dep].imported_by.add(info.path)
        self._build_bm25()

    # ------------------------------------------------------------ imports
    def _build_suffix_index(self):
        idx = defaultdict(set)
        for path in self.files:
            parts = path.split("/")
            for i in range(len(parts)):
                idx["/".join(parts[i:])].add(path)
        return idx

    def _lookup(self, candidate):
        if candidate in self.files:
            return {candidate}
        hits = self._suffix_index.get(candidate, set())
        return hits if len(hits) <= 2 else set()

    def _resolve_imports(self, info):
        ext = os.path.splitext(info.path)[1].lower()
        found = set()
        if ext == ".py":
            for mod, level, names in self._py_import_specs.get(info.path, []):
                if level:
                    base = posixpath.dirname(info.path).split("/") if "/" in info.path else []
                    if level > 1:
                        base = base[:len(base) - (level - 1)] if level - 1 <= len(base) else []
                    prefix = [p for p in base if p] + (mod.split(".") if mod else [])
                    lookup = (lambda c: {c} if c in self.files else set())
                else:
                    prefix = mod.split(".") if mod else []
                    lookup = self._lookup
                if not prefix and not names:
                    continue
                stem = "/".join(prefix)
                cands = []
                if stem:
                    cands += [f"{stem}.py", f"{stem}/__init__.py"]
                for n in names:
                    if n != "*":
                        cands.append(f"{stem}/{n}.py" if stem else f"{n}.py")
                for c in cands:
                    found |= lookup(c)
        elif ext in (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"):
            for spec in re.findall(r"""(?:from|import|require)\s*\(?\s*['"](\.{1,2}/[^'"]+)['"]""",
                                   info.content):
                base = posixpath.normpath(posixpath.join(posixpath.dirname(info.path), spec))
                for suffix in ("", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
                               "/index.ts", "/index.tsx", "/index.js", "/index.jsx"):
                    if base + suffix in self.files:
                        found.add(base + suffix)
                        break
        return found

    # --------------------------------------------------------------- BM25
    def _build_bm25(self):
        self.unit_tf = {}
        self.unit_len = {}
        df = Counter()
        for info in self.files.values():
            path_toks = tokenize(info.path.replace("/", " ").replace(".", " "))
            lines = info.content.splitlines()
            for u in info.units:
                code = "\n".join(lines[u.start - 1:u.end])
                toks = tokenize(code) + tokenize(u.name) * 3 + path_toks * 2
                tf = Counter(toks)
                key = (u.path, u.name)
                self.unit_tf[key] = tf
                self.unit_len[key] = sum(tf.values())
                df.update(tf.keys())
        self.n_units = max(1, len(self.unit_tf))
        self.avg_len = (sum(self.unit_len.values()) / self.n_units) if self.unit_len else 1.0
        self.idf = {t: math.log(1 + (self.n_units - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def bm25(self, query_tokens, k1=1.2, b=0.75):
        """Return {(path, unit): (score, matched_terms)}."""
        q = [t for t in dict.fromkeys(query_tokens) if t in self.idf]
        scores = {}
        if not q:
            return scores
        for key, tf in self.unit_tf.items():
            s = 0.0
            matched = []
            dl = self.unit_len[key]
            for t in q:
                f = tf.get(t)
                if not f:
                    continue
                matched.append(t)
                s += self.idf[t] * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / self.avg_len))
            if s > 0:
                scores[key] = (s, matched)
        return scores

    # ----------------------------------------------------------- renderers
    def unit(self, path, name):
        for u in self.files[path].units:
            if u.name == name:
                return u
        return None

    def skeleton(self, path):
        if path not in self._skeletons:
            try:
                self._skeletons[path] = parsing.extract_skeleton(path, self.files[path].content)
            except Exception as e:
                logger.debug(f"skeleton failed for {path}: {e}")
                self._skeletons[path] = None
        return self._skeletons[path]

    def purpose(self, path):
        if self.purposes.get(path):
            return self.purposes[path]
        info = self.files[path]
        text = info.content.lstrip()
        m = re.match(r'(?:#![^\n]*\n\s*)?(?:"""|\'\'\')\s*(.+?)(?:\n\s*\n|"""|\'\'\')', text, re.DOTALL)
        if m and os.path.splitext(path)[1] == ".py":
            line = " ".join(m.group(1).split())
        else:
            line = ""
            for raw in text.splitlines()[:8]:
                s = raw.strip()
                if s.startswith(("#!", "<!", "<?")):
                    continue
                if s.startswith(("# ", "// ", "/* ", "* ", "-- ")) and len(s) > 6:
                    line = s.lstrip("#/*- ").strip()
                    break
                if s.startswith("#") and os.path.splitext(path)[1] == ".md":
                    line = s.lstrip("# ").strip()
                    break
            if not line:
                title = re.search(r"<title>\s*([^<]{3,120})</title>", info.content[:5000], re.I)
                if title:
                    line = "web page: " + " ".join(title.group(1).split())
        if not line:
            named = [u.name for u in info.units if u.kind in ("class", "function", "interface")]
            if named:
                line = "defines " + ", ".join(named[:5]) + (" ..." if len(named) > 5 else "")
        if len(line) > 110:
            line = line[:107].rstrip() + "..."
        return line

    def snippets(self, path, items):
        """Import header + the selected units (merged line ranges), with the
        enclosing class header when a method is shown without its class."""
        key = (path, frozenset(items))
        if key in self._render_cache:
            return self._render_cache[key]
        info = self.files[path]
        lines = info.content.splitlines()
        chosen = [u for u in info.units if u.name in items or f"{u.name}@{u.start}" in items]
        if not chosen:
            return None
        ranges = sorted((u.start, u.end) for u in chosen)
        merged = []
        for s, e in ranges:
            if merged and s <= merged[-1][1] + 2:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        classes = [u for u in info.units if u.kind == "class"]
        header = parsing.get_import_header(info.content, path)
        parts = []
        if header:
            parts.append(header)
        state = [text for ln, text in _python_module_state(info.content, path)
                 if not any(s <= ln <= e for s, e in merged)]
        if state:
            parts.append("# module-level state\n" + "\n".join(state))
        cursor = 1
        comment = "#" if os.path.splitext(path)[1] in (".py", ".rb", ".sh", ".yml", ".yaml", ".toml") else "//"
        for s, e in merged:
            if s > cursor:
                parts.append(f"{comment} ... (lines {cursor}-{s - 1} omitted)")
            enclosing = [c for c in classes if c.start < s <= c.end and not (c.start >= s)]
            if enclosing:
                c = max(enclosing, key=lambda c: c.start)
                parts.append(f"{lines[c.start - 1].rstrip()}  {comment} (enclosing, L{c.start})")
            parts.append("\n".join(lines[s - 1:e]))
            cursor = e + 1
        if cursor <= len(lines):
            parts.append(f"{comment} ... (lines {cursor}-{len(lines)} omitted)")
        text = "\n".join(parts)
        result = (text, [(s, e) for s, e in merged])
        self._render_cache[key] = result
        return result


_JS_CONTINUATION = tuple(",([{=+-*/&|?:.")


def _js_unit_end(lines, content, start, ext):
    """End line of a regex-found JS/TS declaration. Brace-scan only when the
    declaration opens a block; a one-line `const x = require(...)` must not
    swallow the next function."""
    for i in range(start - 1, min(len(lines), start + 5)):
        line = lines[i]
        code = line.split("//")[0]
        if "{" in code or "=>" in code or re.search(r"\bfunction\b", code):
            block = parsing.extract_code_block(content, start, None, ext)
            return start + max(0, block.count("\n"))
        stripped = code.rstrip()
        if stripped.endswith(";") or not stripped.endswith(_JS_CONTINUATION):
            return i + 1
    return start


def _python_module_state(content, path, max_lines=25):
    """Short top-level assignments (globals, singletons, constants) as
    (line, source) pairs; they tell a model where shared state lives."""
    if not path.endswith(".py"):
        return []
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return []
    lines = content.splitlines()
    out = []
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.lineno == node.end_lineno:
            text = lines[node.lineno - 1].rstrip()
            if len(text) <= 160 and not text.lstrip().startswith(("__all__", "__version__")):
                out.append((node.lineno, text))
        if len(out) >= max_lines:
            break
    return out


def _python_import_specs(tree):
    specs = []
    for node in parsing.iter_python_statements(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                specs.append((a.name, 0, []))
        elif isinstance(node, ast.ImportFrom):
            specs.append((node.module or "", node.level or 0, [a.name for a in node.names]))
    return specs


# ------------------------------------------------------------------ candidates
@dataclass
class Candidate:
    path: str
    score: float = 0.0
    role: str = "relevant"
    reasons: list = field(default_factory=list)
    items: set = field(default_factory=set)
    desired: str = "snippets"
    locked: bool = False
    tier: str = None
    tokens: int = 0
    lines: list = field(default_factory=list)

    def merge(self, other):
        self.score = max(self.score, other.score)
        if _ROLE_PRIORITY.get(other.role, 9) < _ROLE_PRIORITY.get(self.role, 9):
            self.role = other.role
        for r in other.reasons:
            if r not in self.reasons:
                self.reasons.append(r)
        self.items |= other.items
        if TIERS.index(other.desired) < TIERS.index(self.desired):
            self.desired = other.desired
        self.locked = self.locked or other.locked


class ContextPlan(BaseModel):
    intent: str = Field(default="")
    keywords: List[str] = Field(default_factory=list)
    symbols: List[str] = Field(default_factory=list)
    paths: List[str] = Field(default_factory=list)
    sub_queries: List[str] = Field(default_factory=list)


class GapCheck(BaseModel):
    missing_paths: List[str] = Field(default_factory=list)
    missing_symbols: List[str] = Field(default_factory=list)
    reason: str = Field(default="")


_PLAN_SYSTEM = """You are a context engineer. Given a coding task and an outline of a repository
(paths + symbols), decide what context a senior engineer needs to do the task without guessing.
Return JSON:
{"intent": one of implement|debug|refactor|review|explain,
 "keywords": 3-10 search terms (identifiers, domain nouns),
 "symbols": exact symbol names from the outline that are central to the task,
 "paths": exact file paths from the outline most likely to be read or edited (max 8),
 "sub_queries": 1-3 short natural-language search queries}
Only use paths/symbols that appear in the outline. Return ONLY the JSON object."""

_GAP_SYSTEM = """You audit a context pack before it is sent to a coding model. Given the task, what
is already included, and a list of other files with their symbols, name anything the model would
have to GUESS about (a called function's definition, a config/schema, a type, a caller that must
change). Return JSON {"missing_paths": [...], "missing_symbols": [...], "reason": "..."} using ONLY
paths/symbols from the provided list (max 3 each). Return empty lists if nothing important is missing."""

_INTENT_INSTRUCTIONS = {
    "implement": [
        "Implement the task with minimal, complete changes that follow the existing patterns shown.",
        "Reuse helpers and APIs visible in the context; do not invent functions, fields or modules.",
        "Return changes as unified diffs (or complete replacement functions) with file paths.",
    ],
    "debug": [
        "Find the root cause before proposing a fix; cite the exact file and lines as evidence.",
        "Propose the minimal fix, then a test that would have caught the bug.",
        "If the evidence is inconclusive, say what to log or inspect next instead of guessing.",
    ],
    "refactor": [
        "Preserve behavior exactly; keep public signatures unless the task asks otherwise.",
        "Update every affected call site shown in the context and list any you cannot see.",
        "Return changes as unified diffs with file paths.",
    ],
    "review": [
        "Review for correctness bugs, security issues and risky design; skip style nitpicks.",
        "For each finding give severity, file, a verbatim quote as evidence, and a suggested fix.",
        "Do not report issues you cannot tie to code shown in the context.",
    ],
    "explain": [
        "Explain clearly and concretely, grounded only in the code shown.",
        "Cite sources as `path::symbol`; say plainly when something is not in the context.",
    ],
}


# -------------------------------------------------------------------- engineer
class ContextEngineer:
    def __init__(self, index, registry=None, coll=None, codebase_id=None, repo_path=None,
                 repo_name="", scout=None):
        self.index = index
        # Optional scout_bridge.SessionScout: agentic search ranges as a retrieval signal.
        self.scout = scout
        self._scout_result = None
        self.registry = registry
        self.coll = coll
        self.codebase_id = codebase_id
        self.repo_path = repo_path
        self.repo_name = repo_name or (os.path.basename(os.path.abspath(repo_path)) if repo_path else "repo")
        # Structured copy of the last compiled pack, for callers that render their own prompt.
        self.last_pack = None

    # ----------------------------------------------------------------- run
    def run(self, task, budget_tokens=24000, intent="auto", use_llm=True, use_index=True,
            pinned=None, use_scout=True):
        """Generator yielding trace events, then {"type": "result", "result": {...}}."""
        task = (task or "").strip()
        budget = max(1000, int(budget_tokens or 24000))
        idx = self.index
        use_llm = bool(use_llm and self.registry is not None)
        use_index = bool(use_index and self.coll is not None and self.codebase_id
                         and self.registry is not None)

        yield {"type": "step", "stage": "analyze", "detail": {
            "files": len(idx.files), "units": idx.n_units,
            "symbols": len(idx.symbols),
            "import_edges": sum(len(f.imports) for f in idx.files.values())}}

        # 1. Plan
        plan = self._heuristic_plan(task)
        if use_llm:
            llm_plan = self._llm_plan(task)
            if llm_plan is not None:
                plan = self._merge_plans(plan, llm_plan)
        if intent in INTENTS:
            plan.intent = intent
        yield {"type": "step", "stage": "plan", "detail": {
            "intent": plan.intent, "keywords": plan.keywords[:12], "symbols": plan.symbols[:8],
            "paths": plan.paths[:8], "sub_queries": plan.sub_queries[:3],
            "planner": "llm+heuristic" if use_llm else "heuristic"}}

        # 2. Retrieve (scout first: it is slow, so it reports progress while it runs)
        self._scout_result = None
        if self.scout is not None and use_scout and task:
            yield from self._run_scout(task, plan)
        unit_scores, file_signals = self._retrieve(task, plan, use_index)
        file_scores = self._file_scores(unit_scores, file_signals, plan.intent)
        self._file_score_cache = file_scores
        yield {"type": "step", "stage": "retrieve", "detail": {
            "scored_files": len(file_scores),
            "top": [{"path": p, "score": round(s, 3)} for p, s in
                    sorted(file_scores.items(), key=lambda kv: -kv[1])[:8]],
            "semantic": file_signals.get("__semantic_used__", False),
            "scout": file_signals.get("__scout_used__", False)}}

        # 3. Expand
        cands = self._seed_candidates(file_scores, unit_scores, file_signals, budget, plan)
        self._apply_pins(cands, pinned or {})
        added = self._expand(cands, plan.intent)
        yield {"type": "step", "stage": "expand", "detail": {
            "candidates": len(cands),
            "added": [{"path": c.path, "role": c.role} for c in added][:12]}}

        # 4. Pack
        self._annotate_purposes(cands)
        packed = self._pack(cands, budget, task, plan.intent)
        yield {"type": "step", "stage": "pack", "detail": self._pack_detail(packed, budget)}

        # 5. Gap check (LLM)
        if use_llm:
            gaps = self._gap_check(task, packed)
            if gaps:
                for g in gaps:
                    if g.path in cands:
                        cands[g.path].merge(g)
                    else:
                        cands[g.path] = g
                self._annotate_purposes(cands)
                packed = self._pack(cands, budget, task, plan.intent)
            yield {"type": "step", "stage": "gap_check", "detail": {
                "added": [{"path": g.path, "reason": g.reasons[-1]} for g in gaps]}}

        # 6. Compile
        result = self._compile(task, plan.intent, budget, packed)
        yield {"type": "step", "stage": "compile", "detail": {
            "used_tokens": result["used_tokens"], "budget": budget,
            "files": len([s for s in result["selections"] if s["tier"] not in ("summary", "dropped")]),
            "secrets_redacted": result["stats"]["secrets_redacted"]}}
        yield {"type": "result", "result": result}

    def compile(self, task, **kwargs):
        """Non-streaming convenience wrapper: returns (result, trace_steps)."""
        steps, result = [], None
        for ev in self.run(task, **kwargs):
            if ev["type"] == "result":
                result = ev["result"]
            else:
                steps.append(ev)
        return result, steps

    # ---------------------------------------------------------------- plan
    def _mentions(self, task):
        """Files and symbols named in the task. Returns (paths, strong_symbols,
        weak_symbols): identifier-looking names (snake_case, CamelCase, `code`)
        are strong; plain words that happen to match a symbol are weak."""
        paths, strong, weak = [], [], []
        for m in re.findall(r"[\w./-]+\.\w{1,5}\b", task):
            m = m.strip("./")
            hits = self.index._lookup(m)
            if not hits:
                hits = {p for p in self.index.files if posixpath.basename(p) == m}
            if not hits and "/" not in m:
                hits = self.index._lookup(m.replace(".", "/") + ".py")
            if 0 < len(hits) <= 3:
                paths.extend(sorted(hits))
        backticked = set(re.findall(r"`([^`]+)`", task))
        for ident in set(_IDENT_RE.findall(task)):
            if ident not in self.index.symbols or ident in _COMMON_SYMBOLS or len(ident) < 3 \
                    or len(self.index.symbols[ident]) > 4:
                continue
            looks_like_code = ("_" in ident or ident != ident.lower()
                               or any(ident in b for b in backticked))
            if looks_like_code:
                strong.append(ident)
            elif ident.lower() not in _STOPWORDS:
                weak.append(ident)
        return list(dict.fromkeys(paths)), strong, weak

    def _heuristic_plan(self, task):
        paths, strong, _ = self._mentions(task)
        kws = [t for t in tokenize(task) if t not in _STOPWORDS and len(t) > 2]
        intent, self._intent_confident = detect_intent(task, with_confidence=True)
        return ContextPlan(intent=intent, keywords=list(dict.fromkeys(kws)),
                           symbols=strong, paths=paths, sub_queries=[task] if task else [])

    def _outline(self, max_chars=9000):
        lines = []
        for path in sorted(self.index.files):
            info = self.index.files[path]
            names = [u.name for u in info.units if u.kind in ("class", "function", "interface")]
            lines.append(f"{path}: {', '.join(names[:10])}" if names else path)
        text = "\n".join(lines)
        if len(text) > max_chars:
            text = "\n".join(sorted(self.index.files))[:max_chars]
        return text

    def _llm_plan(self, task):
        from .agent import _safe_json_chat
        messages = [
            {"role": "system", "content": _PLAN_SYSTEM},
            {"role": "user", "content": f"Task:\n{task}\n\nRepository outline:\n{self._outline()}"},
        ]
        plan = _safe_json_chat(self.registry, messages, ContextPlan,
                               self.registry.active_fast_llm, None)
        if plan is None:
            return None
        plan.paths = [p for p in (self._resolve_path(x) for x in plan.paths) if p][:8]
        plan.symbols = [s for s in plan.symbols if s in self.index.symbols][:10]
        plan.keywords = [k for k in plan.keywords if isinstance(k, str)][:12]
        plan.sub_queries = [q for q in plan.sub_queries if isinstance(q, str) and q.strip()][:3]
        if plan.intent not in INTENTS:
            plan.intent = ""
        return plan

    def _merge_plans(self, base, llm):
        # Explicit wording ("fix", "why do I get", "refactor") beats a model's guess.
        confident = getattr(self, "_intent_confident", False)
        return ContextPlan(
            intent=base.intent if confident or not llm.intent else llm.intent,
            keywords=list(dict.fromkeys(base.keywords + [t for k in llm.keywords for t in tokenize(k)
                                                        if t not in _STOPWORDS])),
            symbols=list(dict.fromkeys(base.symbols + llm.symbols)),
            paths=list(dict.fromkeys(base.paths + llm.paths)),
            sub_queries=list(dict.fromkeys(base.sub_queries + llm.sub_queries)),
        )

    def _resolve_path(self, p):
        if not isinstance(p, str):
            return None
        p = p.strip().strip("`'\"./")
        if p in self.index.files:
            return p
        hits = self.index._lookup(p)
        return next(iter(hits)) if len(hits) == 1 else None

    # ------------------------------------------------------------ retrieve
    def _run_scout(self, task, plan):
        from .scout_bridge import build_brief, call_with_heartbeat

        brief = build_brief(task, "", plan.sub_queries[1:])
        yield {"type": "step", "stage": "scout", "detail": {"status": "searching"}}
        for kind, value in call_with_heartbeat(lambda: self.scout.explore(brief)):
            if kind == "tick":
                yield {"type": "step", "stage": "scout", "detail": {"status": "waiting", "seconds": value}}
            elif kind == "error":
                logger.warning(f"Scout unavailable for context engineering: {value}")
                yield {"type": "step", "stage": "scout", "detail": {"status": "failed",
                                                                   "error": str(value)[:300]}}
            else:
                self._scout_result = value
                yield {"type": "step", "stage": "scout", "detail": {
                    "status": "done", "ranges": [f"{h.path}:{h.start}-{h.end}" for h in value.hits][:12],
                    "verified": sum(1 for h in value.hits if h.verified),
                    "budget_exhausted": value.budget_exhausted,
                    "seconds": round(value.wall_ms / 1000, 1)}}

    def _scout_signals(self, unit_scores, file_signals):
        """Each range boosts the units it overlaps (most overlap first), ranked by
        scout's order; unverified backfill counts for less."""
        idx = self.index
        for rank, h in enumerate(self._scout_result.hits if self._scout_result else []):
            info = idx.files.get(h.path)
            if info is None:
                continue
            boost = (1.5 if h.verified else 0.9) / (1 + rank * 0.3)
            why = f"scout #{rank + 1}: {h.why[:90]}" if h.why else f"scout #{rank + 1}"
            overlaps = sorted(((min(u.end, h.end) - max(u.start, h.start) + 1, u) for u in info.units
                               if u.start <= h.end and h.start <= u.end and not u.nested),
                              key=lambda x: -x[0])
            if not overlaps:
                file_signals[h.path]["score"] += boost
                file_signals[h.path]["reasons"].append(why)
                continue
            for k, (_, u) in enumerate(overlaps[:3]):
                entry = unit_scores[(h.path, u.name)]
                entry["score"] += boost * (1.0 if k == 0 else 0.5)
                if why not in entry["reasons"]:
                    entry["reasons"].append(why)
        if self._scout_result is not None:
            file_signals["__scout_used__"] = True

    def _retrieve(self, task, plan, use_index):
        idx = self.index
        unit_scores = defaultdict(lambda: {"score": 0.0, "reasons": []})
        file_signals = defaultdict(lambda: {"score": 0.0, "reasons": []})
        # Scout first, so its reasons lead each unit's receipt.
        self._scout_signals(unit_scores, file_signals)

        # Lexical BM25 over identifier-aware tokens (normalized to 0..1).
        q_tokens = plan.keywords + [t for s in plan.symbols for t in tokenize(s)]
        lex = idx.bm25(q_tokens)
        if lex:
            top = max(s for s, _ in lex.values())
            for key, (s, matched) in lex.items():
                norm = s / top
                if norm < 0.08:
                    continue
                entry = unit_scores[key]
                entry["score"] += norm
                entry["reasons"].append("lexical match: " + ", ".join(matched[:4]))

        # Semantic + full-text hybrid search over the vector index.
        if use_index:
            try:
                em = self.registry.active_embedding()
                if self.registry.embedding_available(em):
                    from . import db as dbmod
                    for q in (plan.sub_queries or [task])[:3]:
                        vec = self.registry.embed([q], em, kind="query")[0]
                        hits = dbmod.hybrid_search(self.coll, self.codebase_id, q, vec, em, limit=12)
                        for rank, h in enumerate(hits):
                            key = (h.get("file_path"), h.get("item_name"))
                            if key[0] not in idx.files:
                                continue
                            entry = unit_scores[key]
                            entry["score"] += 0.9 / (1 + rank * 0.35)
                            if "semantic hit (hybrid search)" not in entry["reasons"]:
                                entry["reasons"].append("semantic hit (hybrid search)")
                            purpose = (h.get("llm_analysis") or {}).get("purpose")
                            if purpose and key[0] not in idx.purposes:
                                idx.purposes[key[0]] = purpose[:110]
                    file_signals["__semantic_used__"] = True
            except Exception as e:
                logger.warning(f"Hybrid search unavailable for context engineering: {e}")

        for (path, name), lit in self._literal_hits(task):
            entry = unit_scores[(path, name)]
            entry["score"] += 1.2
            entry["reasons"].append(f"contains `{lit}`")

        # Verbatim mentions are the strongest signal there is.
        mention_paths, mention_symbols, weak_symbols = self._mentions(task)
        for p in mention_paths:
            file_signals[p]["score"] += 1.6
            file_signals[p]["reasons"].append("named in the task")
        for sym in mention_symbols:
            for path, name in idx.symbols[sym]:
                entry = unit_scores[(path, name)]
                entry["score"] += 1.6
                entry["reasons"].append(f"`{sym}` named in the task")
        for sym in weak_symbols:
            for path, name in idx.symbols[sym]:
                entry = unit_scores[(path, name)]
                entry["score"] += 0.5
                entry["reasons"].append(f"task word matches `{sym}`")
        mention_symbols = mention_symbols + weak_symbols

        for p in plan.paths:
            if p not in mention_paths:
                file_signals[p]["score"] += 0.6
                file_signals[p]["reasons"].append("AI planner flagged it")
        for sym in plan.symbols:
            if sym in mention_symbols:
                continue
            for path, name in idx.symbols.get(sym, []):
                entry = unit_scores[(path, name)]
                entry["score"] += 0.5
                entry["reasons"].append(f"AI planner flagged `{sym}`")

        for path, why, boost in self._git_signals(plan.intent):
            file_signals[path]["score"] += boost
            file_signals[path]["reasons"].append(why)

        return unit_scores, file_signals

    def _literal_hits(self, task, max_files=8):
        """Units containing route-like paths or quoted strings from the task
        (endpoints, error messages, config keys)."""
        lits = re.findall(r"""(?<![\w.])(/[\w\-{}<>:]+(?:/[\w\-{}<>:.]+)*)""", task)
        lits += [q for q in re.findall(r"""["'\u201c]([^"'\u201d]{4,120})["'\u201d]""", task)]
        lits += [b for b in re.findall(r"`([^`]{3,120})`", task) if not _IDENT_RE.fullmatch(b)]
        hits = []
        for lit in dict.fromkeys(l.strip() for l in lits if len(l.strip()) >= 3):
            if lit in self.index.files:
                continue
            files = [f for f in self.index.files.values() if lit in f.content][:max_files + 1]
            if not files or len(files) > max_files:
                continue
            for info in files:
                for line_no, line in enumerate(info.content.splitlines(), 1):
                    if lit not in line:
                        continue
                    covering = [u for u in info.units if u.start <= line_no <= u.end]
                    if covering:
                        best = min(covering, key=lambda u: u.end - u.start)
                        hits.append(((info.path, best.name), lit))
        return list(dict.fromkeys(hits))

    def _git_signals(self, intent):
        if not self.repo_path or not os.path.isdir(self.repo_path):
            return []
        try:
            def git(*args):
                return subprocess.run(["git", "-C", self.repo_path, *args], capture_output=True,
                                      text=True, timeout=10)
            prefix_res = git("rev-parse", "--show-prefix")
            if prefix_res.returncode != 0:
                return []
            prefix = prefix_res.stdout.strip()

            def rel(p):
                p = p.strip().strip('"')
                if " -> " in p:
                    p = p.split(" -> ")[-1]
                if prefix and not p.startswith(prefix):
                    return None
                p = p[len(prefix):] if prefix else p
                return p if p in self.index.files else None

            out = []
            for line in git("status", "--porcelain").stdout.splitlines():
                p = rel(line[3:])
                if p:
                    out.append((p, "has uncommitted changes (git)", 0.25))
            if intent in ("debug", "review"):
                seen = {p for p, _, _ in out}
                log = git("log", "-n5", "--name-only", "--pretty=format:").stdout
                for line in log.splitlines():
                    p = rel(line) if line.strip() else None
                    if p and p not in seen:
                        seen.add(p)
                        out.append((p, "changed in the last 5 commits (git)", 0.12))
            return out
        except Exception:
            return []

    def _file_scores(self, unit_scores, file_signals, intent="implement"):
        per_file = defaultdict(list)
        for (path, _), entry in unit_scores.items():
            per_file[path].append(entry["score"])
        # Prose (README, docs, LICENSE) matches lots of words but is rarely what a
        # code task needs; down-weight it unless it is named outright.
        prose_weight = 0.75 if intent in ("explain", "review") else 0.45
        scores = {}
        for path in set(per_file) | {p for p in file_signals if p in self.index.files}:
            vals = sorted(per_file.get(path, []), reverse=True)
            s = (vals[0] if vals else 0.0) + 0.25 * sum(vals[1:3])
            if not self.index.files[path].is_code:
                s *= prose_weight
            s += file_signals[path]["score"] if path in file_signals else 0.0
            if s > 0:
                scores[path] = s
        return scores

    # -------------------------------------------------------------- expand
    def _seed_candidates(self, file_scores, unit_scores, file_signals, budget, plan):
        cands = {}
        if not file_scores:
            return cands
        ranked = sorted(file_scores.items(), key=lambda kv: -kv[1])
        top = ranked[0][1]
        max_seeds = max(3, min(14, budget // 3000))
        n_primary = 1 if budget < 12000 else 2
        for i, (path, score) in enumerate(ranked[:max_seeds]):
            if i > 0 and score < 0.25 * top:
                break
            info = self.index.files[path]
            scored = {n: e for (p, n), e in unit_scores.items() if p == path}
            # A class unit aggregates every method's tokens; when its methods
            # score on their own, show those (the class header comes along).
            for u in info.units:
                if u.kind == "class" and u.name in scored and any(
                        o.name in scored and o is not u and u.start < o.start and o.end <= u.end
                        for o in info.units):
                    scored.pop(u.name)
            units = sorted(scored.items(), key=lambda kv: -kv[1]["score"])
            hot = [n for n, e in units if e["score"] >= 0.45 * units[0][1]["score"]][:5] if units else []
            reasons = list(file_signals[path]["reasons"]) if path in file_signals else []
            for n, e in units[:3]:
                for r in e["reasons"]:
                    tagged = r if "`" in r else f"{r} in `{n}`"
                    if tagged not in reasons:
                        reasons.append(tagged)
            role = "primary" if (i < n_primary and score >= 0.5 * top) or "named in the task" in reasons \
                else "relevant"
            full_cap = max(1500, int(budget * (0.35 if role == "primary" else 0.18)))
            desired = "full" if info.tokens <= full_cap or not hot else "snippets"
            if info.tokens <= _SMALL_FILE_TOKENS:
                desired = "full"
            cands[path] = Candidate(path, score=score, role=role, reasons=reasons[:6],
                                    items=set(hot), desired=desired)
        return cands

    def _apply_pins(self, cands, pinned):
        for path, items in (pinned or {}).items():
            path = path.replace(os.sep, "/")
            if path not in self.index.files:
                continue
            items = list(items or [])
            whole = "__all__" in items or not items
            c = Candidate(path, score=99.0, role="pinned", reasons=["pinned by you"],
                          items=set() if whole else set(items),
                          desired="full" if whole else "snippets", locked=True)
            if path in cands:
                cands[path].merge(c)
                if whole:
                    cands[path].desired = "full"
            else:
                cands[path] = c

    def _expand(self, cands, intent):
        idx = self.index
        added = []
        seeds = sorted(cands.values(), key=lambda c: -c.score)

        def add(c):
            if c.path in cands:
                cands[c.path].merge(c)
            else:
                cands[c.path] = c
                added.append(c)

        for seed in seeds:
            info = idx.files[seed.path]
            hot_units = [u for u in info.units if u.name in seed.items] or \
                        (info.units if seed.desired == "full" else [])
            # Definitions of symbols the seed's hot code actually uses.
            used = Counter()
            for u in (hot_units if info.is_code else []):
                for ident in u.idents:
                    defs = idx.symbols.get(ident)
                    if not defs or ident in _COMMON_SYMBOLS or len(ident) < 3 or len(defs) > 3:
                        continue
                    if any(p == seed.path for p, _ in defs):
                        continue  # a local definition shadows same-named ones elsewhere
                    for path, name in defs:
                        if path == seed.path or not idx.files[path].is_code \
                                or not self._related(seed.path, path):
                            continue
                        def_unit = idx.unit(path, name)
                        if ident in u.calls or (def_unit and def_unit.kind != "function"):
                            used[(path, name)] += 1
            for (path, name), _ in used.most_common(6):
                item = idx.unit(path, name)
                items = {name}
                if item and item.kind == "class" and item.end - item.start > 40:
                    # Big class: its header + constructor say how to use it.
                    ctor = [u for u in idx.files[path].units if u.name in ("__init__", "constructor")
                            and item.start < u.start <= item.end]
                    items = {f"{ctor[0].name}@{ctor[0].start}"} if ctor else set()
                add(Candidate(path, score=seed.score * 0.5, role="definition",
                              reasons=[f"defines `{name}` used by {seed.path}"],
                              items=items, desired="snippets" if items else "skeleton"))
            # Local imports: give the contracts, not the bodies.
            for dep in sorted(info.imports):
                if idx.files[dep].tokens < 80 and not idx.files[dep].units[1:]:
                    continue  # e.g. an empty package __init__.py
                add(Candidate(dep, score=seed.score * 0.4, role="dependency",
                              reasons=[f"imported by {seed.path}"], desired="skeleton"))

        if intent in ("debug", "review", "explain"):
            for seed in seeds:
                self._add_state_writers(seed)

        primaries = [c for c in seeds if c.role in ("primary", "pinned")]
        if intent in ("implement", "refactor", "debug", "review"):
            for seed in primaries:
                defined = {u.name for u in idx.files[seed.path].units
                           if u.kind in ("function", "class", "interface")
                           and (not seed.items or u.name in seed.items)
                           and u.name not in _COMMON_SYMBOLS and len(idx.symbols.get(u.name, [])) <= 2}
                callers = defaultdict(set)
                for info in idx.files.values():
                    if info.path == seed.path or info.is_test or not info.is_code \
                            or not self._related(info.path, seed.path):
                        continue
                    for u in info.units:
                        if u.nested or u.kind == "class":
                            continue
                        hit = (defined & u.calls) | {d for d in defined & u.idents if d[:1].isupper()}
                        if hit:
                            callers[info.path].add((u.name, sorted(hit)[0]))
                limit = 6 if intent == "refactor" else 3
                for path, pairs in sorted(callers.items(), key=lambda kv: -len(kv[1]))[:limit]:
                    sym = sorted(pairs)[0][1]
                    add(Candidate(path, score=seed.score * 0.35, role="caller",
                                  reasons=[f"calls `{sym}` from {seed.path}"],
                                  items={n for n, _ in pairs}, desired="snippets"))

        if intent in ("implement", "debug", "refactor"):
            for seed in primaries:
                stem = posixpath.splitext(posixpath.basename(seed.path))[0].lower()
                names = {u.name for u in idx.files[seed.path].units if len(u.name) > 3}
                found = 0
                for info in idx.files.values():
                    if not info.is_test or info.path == seed.path or found >= 2:
                        continue
                    base = posixpath.basename(info.path).lower()
                    if not (seed.path in info.imports or (len(stem) > 2 and stem in base)):
                        continue
                    hits = {u.name for u in info.units if u.idents & names}
                    found += 1
                    add(Candidate(info.path, score=seed.score * 0.4, role="test",
                                  reasons=[f"tests {seed.path}"], items=hits,
                                  desired="full" if info.tokens <= 1500 or not hits else "snippets"))
        return added

    def _add_state_writers(self, seed, max_units=3):
        """Debugging data flow: if hot code reads module-level state, include
        the units in the same file that mutate it."""
        info = self.index.files[seed.path]
        state = {re.split(r"[\s:=]", text.strip(), maxsplit=1)[0]
                 for _, text in _python_module_state(info.content, seed.path)}
        hot = [u for u in info.units if u.name in seed.items]
        read = {n for n in state if any(n in u.idents for u in hot) and len(n) > 3}
        if not read:
            return
        lines = info.content.splitlines()
        added = 0
        for name in sorted(read):
            pat = re.compile(rf"(\bdel\s+{re.escape(name)}\b|\b{re.escape(name)}\s*(\[[^\]]*\])?\s*"
                             rf"(=|\+=|-=)(?!=)|\b{re.escape(name)}\.(pop|clear|update|setdefault|remove)\()")
            for u in info.units:
                if u.name in seed.items or u.kind == "class" or added >= max_units:
                    continue
                if any(pat.search(l) for l in lines[u.start - 1:u.end]):
                    seed.items.add(u.name)
                    added += 1
                    reason = f"mutates `{name}` (read by the hot code)"
                    if reason not in seed.reasons:
                        seed.reasons.append(reason)

    def _related(self, user, provider):
        """True when `user` can plausibly reference `provider`: it imports it
        or, for languages whose imports we don't resolve, they share a
        directory or top-level package."""
        info = self.index.files[user]
        if provider in info.imports:
            return True
        resolvable = (".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")
        if user.endswith(resolvable):
            return False  # we resolve these languages' imports, so trust the graph
        return posixpath.dirname(user) == posixpath.dirname(provider) \
            or user.split("/")[0] == provider.split("/")[0]

    def _annotate_purposes(self, cands):
        """Pull one-line purposes from the semantic index when available."""
        if self.coll is None or not self.codebase_id:
            return
        missing = [p for p in cands if p not in self.index.purposes]
        if not missing:
            return
        try:
            docs = self.coll.find({"codebase_id": self.codebase_id, "file_path": {"$in": missing}},
                                  {"_id": 0, "file_path": 1, "llm_analysis.purpose": 1})
            for d in docs:
                purpose = (d.get("llm_analysis") or {}).get("purpose")
                if purpose and "fallback" not in purpose.lower() and d["file_path"] not in self.index.purposes:
                    self.index.purposes[d["file_path"]] = purpose[:110]
        except Exception as e:
            logger.debug(f"purpose lookup failed: {e}")

    # ---------------------------------------------------------------- pack
    def _render(self, c, tier):
        """Return (text, line_ranges) for a candidate at a tier, or None."""
        info = self.index.files[c.path]
        if tier == "full":
            return info.content, []
        if tier == "snippets":
            if not c.items:
                return None
            return self.index.snippets(c.path, c.items)
        if tier == "skeleton":
            sk = self.index.skeleton(c.path)
            if not sk or est_tokens(sk) >= 0.8 * info.tokens:
                return None
            return sk, []
        if tier == "summary":
            return self.index.purpose(c.path) or "", []
        return None

    @staticmethod
    def _wrapper_overhead(c):
        return 20 + est_tokens(c.path) + sum(est_tokens(r) for r in c.reasons[:2])

    def _cost(self, c, tier):
        r = self._render(c, tier)
        if r is None:
            return None
        if tier == "summary":
            return est_tokens(r[0]) + 2  # lives in the repo map line
        return est_tokens(r[0]) + self._wrapper_overhead(c)

    def _chain(self, c):
        start = TIERS.index(c.desired)
        return [t for t in TIERS[start:] if self._render(c, t) is not None]

    def _max_tier(self, c):
        info = self.index.files[c.path]
        if c.role in ("pinned", "primary", "relevant"):
            return "full"
        if info.tokens <= _SMALL_FILE_TOKENS:
            return "full"
        return "snippets" if c.items else "skeleton"

    def _pack(self, cands, budget, task, intent):
        for c in cands.values():
            c.tier, c.tokens, c.lines = None, 0, []
        order = sorted(cands.values(), key=lambda c: (not c.locked, _ROLE_PRIORITY.get(c.role, 9), -c.score))
        reserve = est_tokens(self._scaffold(task, intent)) + self._repo_map_reserve(budget, cands)
        remaining = budget - reserve

        for c in order:
            for t in self._chain(c):
                cost = self._cost(c, t)
                if c.locked or cost <= remaining:
                    c.tier, c.tokens = t, cost
                    remaining -= cost
                    break

        # Promote with any slack: coalesce near-complete snippets into full files,
        # then upgrade the most valuable candidates one tier at a time.
        for c in sorted(cands.values(), key=lambda c: -c.score):
            if c.tier is None:
                continue
            ceiling = TIERS.index(self._max_tier(c))
            while TIERS.index(c.tier) > ceiling:
                up_idx = TIERS.index(c.tier) - 1
                up = None
                while up_idx >= ceiling:
                    if self._render(c, TIERS[up_idx]) is not None:
                        up = TIERS[up_idx]
                        break
                    up_idx -= 1
                if up is None:
                    break
                delta = self._cost(c, up) - c.tokens
                coalesce = (c.tier == "snippets" and up == "full"
                            and c.tokens >= 0.65 * self._cost(c, "full"))
                if delta <= remaining and (coalesce or remaining - delta >= 0.05 * budget
                                           or c.role in ("primary", "pinned")):
                    remaining -= delta
                    c.tier, c.tokens = up, c.tokens + delta
                else:
                    break

        for c in cands.values():
            if c.tier == "snippets":
                c.lines = self._render(c, "snippets")[1]
        return [c for c in sorted(cands.values(), key=lambda c: (_ROLE_PRIORITY.get(c.role, 9), -c.score))]

    def _pack_detail(self, packed, budget):
        by_tier = Counter(c.tier or "dropped" for c in packed)
        return {"budget": budget, "used_tokens": sum(c.tokens for c in packed if c.tier),
                "by_tier": dict(by_tier),
                "selected": [{"path": c.path, "tier": c.tier, "tokens": c.tokens}
                             for c in packed if c.tier and c.tier != "summary"][:16]}

    # ----------------------------------------------------------- gap check
    def _gap_check(self, task, packed):
        from .agent import _safe_json_chat
        included = [c for c in packed if c.tier and c.tier != "summary"]
        inc_paths = {c.path for c in included}
        listing = []
        for c in included:
            extra = f" items={sorted(c.items)[:6]}" if c.tier == "snippets" else ""
            listing.append(f"- {c.path} [{c.tier}]{extra}")
        others = []
        for path in sorted(self.index.files):
            if path in inc_paths:
                continue
            names = [u.name for u in self.index.files[path].units
                     if u.kind in ("class", "function", "interface")][:10]
            others.append(f"{path}: {', '.join(names)}" if names else path)
        messages = [
            {"role": "system", "content": _GAP_SYSTEM},
            {"role": "user", "content": (f"Task:\n{task}\n\nAlready included:\n" + "\n".join(listing) +
                                         "\n\nOther files:\n" + "\n".join(others)[:7000])},
        ]
        gap = _safe_json_chat(self.registry, messages, GapCheck, self.registry.active_fast_llm, None)
        if gap is None:
            return []
        # Small models hallucinate "missing" files; only accept suggestions that
        # are grounded in retrieval scores, the import graph, or included code.
        scores = getattr(self, "_file_score_cache", {})
        referenced = set()
        for c in included:
            for u in self.index.files[c.path].units:
                if c.tier == "full" or u.name in c.items:
                    referenced |= u.idents

        floor = 0.15 * max(scores.values(), default=0)

        def grounded(path):
            info = self.index.files[path]
            return (scores.get(path, 0) > floor and scores.get(path, 0) > 0) \
                or bool((info.imports | info.imported_by) & inc_paths)

        out, seen = [], set()
        why = (gap.reason or "AI gap check: needed to avoid guessing").strip()[:140]
        for p in gap.missing_paths[:3]:
            path = self._resolve_path(p)
            if path and path not in inc_paths and path not in seen and grounded(path):
                seen.add(path)
                out.append(Candidate(path, score=0.5, role="gap", reasons=[f"gap check: {why}"],
                                     desired="skeleton"))
        tier_of = {c.path: c for c in included}
        for sym in gap.missing_symbols[:3]:
            if sym not in referenced:
                continue
            for path, name in self.index.symbols.get(sym, [])[:2]:
                have = tier_of.get(path)
                if have and (have.tier == "full" or name in have.items):
                    continue  # already in the pack
                if (path, name) in seen:
                    continue
                seen.add((path, name))
                out.append(Candidate(path, score=0.5, role="gap",
                                     reasons=[f"gap check: needs `{sym}`"], items={name},
                                     desired="snippets"))
        return out

    # ------------------------------------------------------------- compile
    def _scaffold(self, task, intent):
        rules = "\n".join(f"- {r}" for r in _INTENT_INSTRUCTIONS.get(intent, []))
        return (f"<context_pack>\n<role>...</role>\n<task intent=\"{intent}\">\n{task}\n</task>\n"
                f"<how_to_read>...</how_to_read>\n<files></files>\n<task_reminder>\n{task}\n</task_reminder>\n"
                f"<instructions>\n{rules}\n</instructions>\n</context_pack>") + " " * 900

    def _repo_map_reserve(self, budget, cands):
        text = self._repo_map({p: None for p in cands}, cap_tokens=self._map_cap(budget))
        return est_tokens(text) + 4 * len(cands)

    @staticmethod
    def _map_cap(budget):
        return max(250, min(2500, int(budget * 0.1)))

    def _repo_map(self, tiers, cap_tokens):
        """Indented tree of the repo with fidelity marks; collapses untouched
        directories when the repo is too big for the budget."""
        paths = sorted(self.index.files)
        # O(files) precompute so collapse checks are O(1) per directory.
        dir_counts, tier_dirs = Counter(), set()
        for p in paths:
            parts = p.split("/")[:-1]
            for i in range(1, len(parts) + 1):
                prefix = "/".join(parts[:i]) + "/"
                dir_counts[prefix] += 1
                if p in tiers:
                    tier_dirs.add(prefix)

        def render(collapse):
            tree = {}
            for p in paths:
                node = tree
                parts = p.split("/")
                for part in parts[:-1]:
                    node = node.setdefault(part + "/", {})
                node[parts[-1]] = p
            lines = []

            def walk(node, depth, prefix):
                for name in sorted(node, key=lambda n: (not n.endswith("/"), n)):
                    val = node[name]
                    indent = "  " * depth
                    if isinstance(val, dict):
                        dir_path = prefix + name
                        if collapse and dir_path not in tier_dirs:
                            lines.append(f"{indent}{name} ({dir_counts[dir_path]} files)")
                            continue
                        lines.append(f"{indent}{name}")
                        walk(val, depth + 1, dir_path)
                    else:
                        if collapse == "only" and val not in tiers:
                            continue
                        tier = tiers.get(val)
                        mark = f"  {TIER_MARKS[tier]}" if tier else ""
                        purpose = self.index.purpose(val) if val in tiers else ""
                        lines.append(f"{indent}{name}{mark}{(' — ' + purpose) if purpose else ''}")
            walk(tree, 0, "")
            return "\n".join(lines)

        for mode in (False, True, "only"):
            text = render(mode)
            if est_tokens(text) <= cap_tokens:
                return text
        return text[:cap_tokens * 4]

    def _ordered_blocks(self, packed, for_prompt):
        blocks = [c for c in packed if c.tier and c.tier != "summary"]
        rank = {"skeleton": 0, "snippets": 1, "full": 2}
        if for_prompt:
            # Contracts first, primary code last: closest to the task at the end.
            return sorted(blocks, key=lambda c: (rank[c.tier], -_ROLE_PRIORITY.get(c.role, 9), c.score))
        return sorted(blocks, key=lambda c: (_ROLE_PRIORITY.get(c.role, 9), -c.score))

    @staticmethod
    def _lines_attr(c):
        return ", ".join(f"{s}-{e}" for s, e in c.lines)

    def _compile(self, task, intent, budget, packed):
        tiers = {c.path: c.tier for c in packed if c.tier}
        repo_map = self._repo_map(tiers, cap_tokens=self._map_cap(budget))
        legend = "legend: [F] full file  [S] focused snippets  [K] skeleton (signatures only)  [·] summary only"
        rules = _INTENT_INSTRUCTIONS.get(intent, _INTENT_INSTRUCTIONS["implement"])

        # ---------------- PROMPT.txt (paste-ready, structured for LLM attention)
        p = [f'<context_pack repo="{self.repo_name}" intent="{intent}">',
             "<role>",
             f"You are a senior software engineer working in the `{self.repo_name}` codebase. The context below "
             "was selected for this specific task by an automated context engineer.",
             "</role>", "",
             f'<task intent="{intent}">', task, "</task>", "",
             "<how_to_read>",
             "- fidelity=\"full\": the complete file.",
             "- fidelity=\"snippets\": only the listed line ranges; omitted regions are marked. Do not assume "
             "what omitted code does.",
             "- fidelity=\"skeleton\": signatures, types and docstrings only; bodies are elided as `...`.",
             "- Files in the repo map without a mark exist but were not included.",
             "</how_to_read>", "",
             "<repo_map>", legend, repo_map, "</repo_map>", "",
             "<files>"]
        pack_blocks = []
        for c in self._ordered_blocks(packed, for_prompt=True):
            text = self._render(c, c.tier)[0]
            attrs = f'path="{c.path}" fidelity="{c.tier}"'
            if c.tier == "snippets":
                attrs += f' lines="{self._lines_attr(c)}"'
            attrs += f' why="{"; ".join(c.reasons[:2]).replace(chr(34), chr(39))}"'
            p += [f"<file {attrs}>", text.rstrip(), "</file>", ""]
            pack_blocks.append({
                "path": c.path, "role": c.role, "content": text,
                "fidelity": "snippet" if c.tier == "snippets" else c.tier,
                "lines": self._lines_attr(c) if c.tier == "snippets" else "",
                "why": "; ".join(c.reasons[:2]),
            })
        self.last_pack = {"repo_map": repo_map, "blocks": pack_blocks}
        p += ["</files>", "",
              f'<task_reminder intent="{intent}">', task, "</task_reminder>", "",
              "<instructions>"] + [f"- {r}" for r in rules] + [
              "- If something essential is missing from this context, name exactly what you need instead "
              "of guessing.",
              "</instructions>",
              "</context_pack>"]
        prompt_txt = "\n".join(p) + "\n"

        # ---------------- context.md (human-readable, with receipts)
        selections = []
        for c in packed:
            sel = {"path": c.path, "tier": c.tier or "dropped", "role": c.role,
                   "score": round(c.score, 3), "tokens": c.tokens, "reasons": c.reasons[:4],
                   "items": sorted({i.split("@")[0] for i in c.items}) if c.tier == "snippets" else [],
                   "lines": c.lines if c.tier == "snippets" else []}
            if c.tier == "skeleton":
                sel["content"] = redact_secrets(self._render(c, "skeleton")[0])[0]
            selections.append(sel)
        prompt_txt, redacted = redact_secrets(prompt_txt)
        used = est_tokens(prompt_txt)
        by_tier = Counter(c.tier for c in packed if c.tier)

        md = [f"# Context pack — {self.repo_name}", "",
              f"**Task** ({intent}): {task}", "",
              f"**Budget:** ~{used:,} / {budget:,} tokens · "
              + " · ".join(f"{by_tier.get(t, 0)} {TIER_LABELS[t]}" for t in TIERS), "",
              "## Why each piece is here", "",
              "| File | Fidelity | ~Tokens | Role | Why |", "|---|---|---:|---|---|"]
        for c in packed:
            if not c.tier:
                continue
            why = "; ".join(c.reasons[:3]).replace("|", "\\|")
            md.append(f"| `{c.path}` | {TIER_LABELS[c.tier]} | {c.tokens:,} | {c.role} | {why} |")
        dropped = [c for c in packed if not c.tier]
        if dropped:
            md += ["", "_Considered but left out to stay within budget:_ "
                   + ", ".join(f"`{c.path}`" for c in dropped[:12])]
        md += ["", "## Repo map", "", _fence(legend + "\n" + repo_map), ""]
        for c in self._ordered_blocks(packed, for_prompt=False):
            text = self._render(c, c.tier)[0]
            title = f"## `{c.path}` — {TIER_LABELS[c.tier]}"
            if c.tier == "snippets":
                title += f" (lines {self._lines_attr(c)})"
            md += [title, "", f"> {'; '.join(c.reasons[:3])}", "", _fence(text, _lang(c.path)), ""]
        md += ["## Task", "", task, "", "## Instructions", ""] + [f"- {r}" for r in rules]
        context_md = redact_secrets("\n".join(md) + "\n")[0]

        return {
            "task": task, "intent": intent, "budget": budget, "used_tokens": used,
            "repo": self.repo_name,
            "stats": {"files_indexed": len(self.index.files), "candidates": len(packed),
                      "by_tier": {t: by_tier.get(t, 0) for t in TIERS},
                      "dropped": len(dropped), "secrets_redacted": redacted},
            "selections": selections,
            "prompt_txt": prompt_txt,
            "context_md": context_md,
        }
