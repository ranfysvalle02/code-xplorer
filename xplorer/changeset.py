"""`xplorer.changes/1`: a provider-neutral JSON protocol for small, structured code changes.

One object travels both ways:

* Export: `contract(mode)` is the response contract pasted into any model's prompt, and
  `json_schema()` is the same contract as a JSON Schema for APIs with structured output
  (Gemini `responseSchema`, OpenAI `response_format`, Ollama `format`, ...). The schema is
  deliberately flat (one change object with an `op` enum and optional fields, no `oneOf`),
  because that is the subset every structured-output implementation accepts.
* Import: `extract()` finds the object in whatever came back (raw JSON, a ```json fence,
  prose around it, trailing commas, raw newlines inside strings) and `validate()` turns it
  into `Change` records. `roundtrip.py` applies them with the same verified, all-or-nothing
  engine as SEARCH/REPLACE blocks and unified diffs.
* Interchange: `minimal_changes()` turns any before/after pair into the smallest set of
  unique `replace` ops, so an answer in any format can be re-exported as a portable,
  re-appliable changeset.

Pure functions only: no Flask, no disk access.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

SCHEMA_ID = "xplorer.changes/1"

OPS = ("replace", "insert", "replace_symbol", "create", "rewrite", "delete", "rename")
SEVERITIES = ("critical", "high", "medium", "low", "info")
MAX_CHANGES = 400


def content_tag(text: Optional[str]) -> Optional[str]:
    """Short, line-ending-insensitive version tag of a file's text (shown in exports as
    `sha="..."` and echoed back by the model as `base`)."""
    if text is None:
        return None
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()[:8]


# ------------------------------------------------------------------ schema
def json_schema() -> Dict[str, Any]:
    change = {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": list(OPS)},
            "path": {"type": "string", "description": "Repo-relative path, exactly as shown in the context."},
            "find": {"type": "string", "description": "replace: exact current lines to replace."},
            "replace": {"type": "string", "description": "replace: the new lines."},
            "anchor": {"type": "string", "description": "insert: exact current line(s) to insert next to."},
            "symbol": {"type": "string",
                       "description": "replace_symbol / insert: function or class name, e.g. Store.get."},
            "position": {"type": "string", "enum": ["before", "after"],
                         "description": "insert: before or after the anchor/symbol (default after)."},
            "content": {"type": "string",
                        "description": "insert / replace_symbol / create / rewrite: the new text."},
            "to": {"type": "string", "description": "rename: the new repo-relative path."},
            "line": {"type": "integer", "description": "Optional 1-based line hint for disambiguation."},
            "base": {"type": "string", "description": "Optional: the sha=\"...\" of the file you edited."},
            "why": {"type": "string", "description": "One short reason for this change."},
        },
        "required": ["op", "path"],
    }
    finding = {
        "type": "object",
        "properties": {
            "severity": {"type": "string", "enum": list(SEVERITIES)},
            "path": {"type": "string"},
            "line": {"type": "integer"},
            "quote": {"type": "string", "description": "Verbatim offending line(s)."},
            "issue": {"type": "string"},
            "fix": {"type": "string"},
        },
        "required": ["severity", "issue"],
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": SCHEMA_ID,
        "title": "Structured code changes",
        "type": "object",
        "properties": {
            "schema": {"type": "string", "enum": [SCHEMA_ID]},
            "summary": {"type": "string"},
            "plan": {"type": "array", "items": {"type": "string"}},
            "findings": {"type": "array", "items": finding},
            "changes": {"type": "array", "items": change},
            "need_context": {"type": "array", "items": {"type": "string"},
                             "description": "@path or @Symbol you need but were not shown."},
            "next_task": {"type": "string"},
        },
        "required": ["summary", "changes"],
    }


# ---------------------------------------------------------------- contract
_EXAMPLE = {
    "schema": SCHEMA_ID,
    "summary": "Let SessionStore.get return a default.",
    "plan": ["Add a default parameter", "Cover it with a test"],
    "changes": [
        {"op": "replace", "path": "pkg/store.py", "base": "1a2b3c4d",
         "find": "    def get(self, sid):\n        return SESSIONS.get(sid)",
         "replace": "    def get(self, sid, default=None):\n        return SESSIONS.get(sid, default)",
         "why": "callers need a fallback"},
        {"op": "insert", "path": "tests/test_store.py", "symbol": "test_put", "position": "after",
         "content": "def test_get_default():\n    assert SessionStore().get(\"x\", 1) == 1\n"},
    ],
    "need_context": [],
    "next_task": "",
}

_OP_RULES = [
    "replace: `find` is copied character-for-character from the current file (indentation, quotes, "
    "comments, blank lines) and must match exactly one place. Keep it small: the changed lines plus 1-3 "
    "unchanged lines. Many small replace ops beat one big one.",
    "insert: adds `content` before/after an `anchor` (exact existing line(s), unique in the file) or a "
    "`symbol`, without repeating existing code.",
    "replace_symbol: replaces a whole function/method/class/struct/impl (decorators and attributes "
    "included) by name with `content`; no need to copy the old body. Qualify members as Class.method "
    "(Go: Type.Method, Rust: Type.method, Markdown: a heading, nested as \"Parent > Child\"). Start "
    "`content` with a doc comment only to replace the existing one. Works in Python, JS/TS, Java, "
    "Kotlin, Scala, Groovy, C, C++, C#, Go, Rust, Swift, PHP, Dart, Ruby, Elixir, Lua, Julia and "
    "Markdown; elsewhere use replace.",
    "create: a new file with the full `content`. rewrite: the full new `content` of an existing file "
    "(only for small files or near-total rewrites).",
    "delete: removes a file. rename: moves `path` to `to` (edit it at its old path first, if needed).",
    "Ops on the same file apply in order; each must match the file as it is after the previous ones.",
    "Copy `find`/`anchor` only from fidelity=\"full\", \"snippet\" or \"symbol\" text, never from "
    "skeletons, summaries, excerpts, diffs or the tree. Copy each file's sha=\"...\" into `base`.",
    "Strings are JSON: escape newlines as \\n, quotes as \\\", backslashes as \\\\.",
    "Never write placeholders such as \"... existing code ...\", and never write <redacted-secret>: "
    "everything you emit is written to disk verbatim.",
    "If you need a file or symbol that is not shown, do not guess it: list it in need_context "
    "(e.g. \"@path/to/file.py\", \"@SymbolName\").",
]

MODES: Dict[str, Dict[str, str]] = {
    "json_changes": {
        "label": "Structured changes (JSON)",
        "role": "Act as an expert pair-programmer making minimal, surgical, production-quality changes.",
        "goal": "Make the change. `changes` must contain every edit; `findings` may be empty.",
    },
    "json_review": {
        "label": "Adversarial review + fixes (JSON)",
        "role": "Act as a meticulous adversarial reviewer: bugs, races, security, performance.",
        "goal": ("Put every issue in `findings`, most severe first, each with a verbatim `quote`. Only "
                 "report issues supported by the shown code. Add `changes` only for fixes you are sure of."),
    },
    "json_plan": {
        "label": "Architecture & plan (JSON, no edits)",
        "role": "Act as a principal engineer. Analyse before anyone writes code.",
        "goal": ("Do not change code: `changes` must be []. Put grounded observations and risks in "
                 "`findings`, numbered steps naming exact files and symbols in `plan`, and a one-paragraph "
                 "implementation task for the first step (naming files as @path) in `next_task`."),
    },
}


def contract(mode: str = "json_changes") -> str:
    """The response contract for a prompt. Same shape for every mode; the goal differs."""
    spec = MODES.get(mode) or MODES["json_changes"]
    return "\n".join([
        "Your answer is applied to the repository automatically by a parser. Reply with ONE JSON object "
        f"following the `{SCHEMA_ID}` schema below, and nothing else: no prose before or after it.",
        "",
        spec["goal"],
        "",
        "Schema (TypeScript notation; `?` = optional):",
        "{",
        f'  "schema": "{SCHEMA_ID}",',
        '  "summary": string,                 // one line: what this answer does',
        '  "plan"?: string[],                 // at most 5 short bullets',
        '  "findings"?: {severity: "critical"|"high"|"medium"|"low"|"info", path?: string, line?: number,',
        '                quote?: string, issue: string, fix?: string}[],',
        '  "changes": {op: "' + '"|"'.join(OPS) + '", path: string,',
        '              find?, replace?, anchor?, symbol?, position?: "before"|"after", content?, to?: string,',
        '              line?: number, base?: string, why?: string}[],',
        '  "need_context"?: string[],',
        '  "next_task"?: string',
        "}",
        "",
        "Rules for changes:",
        *[f"- {r}" for r in _OP_RULES],
        "",
        "Example:",
        json.dumps(_EXAMPLE, indent=2),
    ])


# --------------------------------------------------------------- extraction
_JSON_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})[ \t]*(json5?|jsonc)?[ \t]*$", re.I | re.M)
_LOOKS_JSON_RE = re.compile(r'"(?:changes|findings)"\s*:', re.I)


def looks_like_changeset(text: str) -> bool:
    """Cheap test: is this answer meant to be JSON changes (even if malformed)?"""
    head = text.lstrip()
    return bool(_LOOKS_JSON_RE.search(text)) and (head.startswith("{") or "```" in text or "~~~" in text
                                                  or bool(re.search(r"^\s*\{", text, re.M)))


def _fenced_blocks(text: str) -> List[str]:
    out, lines, i = [], text.split("\n"), 0
    while i < len(lines):
        m = _JSON_FENCE_RE.match(lines[i])
        if not m:
            i += 1
            continue
        fence, body, j = m.group(1), [], i + 1
        while j < len(lines):
            s = lines[j].strip()
            if s.startswith(fence[0] * len(fence)) and not s.strip(fence[0]):
                break
            body.append(lines[j])
            j += 1
        out.append("\n".join(body))
        i = j + 1
    return out


def _balanced_objects(text: str) -> List[str]:
    """Top-level {...} spans, string-aware."""
    out, depth, start, in_str, esc = [], 0, -1, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                out.append(text[start:i + 1])
    return out


def _repair(text: str) -> str:
    """Remove the two JSON mistakes models make most: trailing commas and // comments."""
    out, i, n, in_str, esc = [], 0, len(text), False, False
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        elif ch == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "]}":
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _loads(candidate: str) -> Tuple[Optional[Any], Optional[str], bool]:
    """(value, error, repaired). strict=False accepts raw newlines/tabs inside strings."""
    try:
        return json.loads(candidate, strict=False), None, False
    except json.JSONDecodeError as exc:
        first = exc
    try:
        return json.loads(_repair(candidate), strict=False), None, True
    except json.JSONDecodeError:
        return None, f"{first.msg} at line {first.lineno}, column {first.colno}", False


def extract(text: str) -> Tuple[Optional[dict], List[str], Optional[str]]:
    """Find the changeset object in an answer. Returns (obj, notes, error)."""
    stripped = (text or "").strip()
    candidates = [stripped] if stripped.startswith("{") else []
    candidates += sorted(_fenced_blocks(text), key=len, reverse=True)
    candidates += sorted(_balanced_objects(text), key=len, reverse=True)
    error = None
    seen = set()
    for cand in candidates:
        cand = cand.strip()
        if not cand or cand in seen:
            continue
        seen.add(cand)
        value, err, repaired = _loads(cand)
        if err:
            error = error or err
            continue
        if isinstance(value, list) and value and all(isinstance(v, dict) and "op" in v for v in value):
            value = {"changes": value}
        if isinstance(value, dict) and any(k in value for k in ("changes", "findings", "plan", "summary")):
            notes = []
            if repaired:
                notes.append("Repaired invalid JSON (trailing commas or // comments).")
            if cand != stripped:
                notes.append("Extracted the JSON object from surrounding text.")
            return value, notes, None
    return None, [], error or "No JSON object with a \"changes\" list was found."


# ---------------------------------------------------------------- validation
@dataclass
class Change:
    index: int
    op: str
    path: Optional[str]
    find: Optional[str] = None
    replace: Optional[str] = None
    anchor: Optional[str] = None
    symbol: Optional[str] = None
    position: str = "after"
    content: Optional[str] = None
    to: Optional[str] = None
    line: Optional[int] = None
    base: Optional[str] = None
    why: str = ""
    error: Optional[str] = None


@dataclass
class Changeset:
    changes: List[Change]
    summary: str = ""
    plan: List[str] = field(default_factory=list)
    findings: List[dict] = field(default_factory=list)
    need_context: List[str] = field(default_factory=list)
    next_task: Optional[str] = None
    notes: List[str] = field(default_factory=list)


def _text(value: Any) -> Optional[str]:
    """Strings pass through; a list of lines is joined (some models prefer arrays)."""
    if value is None:
        return None
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return "\n".join(v[:-1] if v.endswith("\n") else v for v in value)
    if isinstance(value, str):
        return value
    return None


def _str_list(value: Any, cap: int) -> List[str]:
    if isinstance(value, str):
        value = [value] if value.strip() else []
    if not isinstance(value, list):
        return []
    return [v.strip() for v in value if isinstance(v, str) and v.strip()][:cap]


def validate(obj: dict) -> Changeset:
    """Normalize a decoded object. Invalid changes carry an `error`; nothing is dropped
    silently, so the importer can report and repair each one."""
    notes = []
    schema = obj.get("schema") or obj.get("$schema")
    if isinstance(schema, str) and schema not in (SCHEMA_ID, "") and schema.startswith("xplorer.changes/"):
        notes.append(f"Answer declares {schema}; reading it as {SCHEMA_ID}.")
    raw_changes = obj.get("changes")
    if raw_changes is None:
        raw_changes = []
    if not isinstance(raw_changes, list):
        raw_changes = []
        notes.append("\"changes\" is not a list; ignored.")
    if len(raw_changes) > MAX_CHANGES:
        notes.append(f"Only the first {MAX_CHANGES} of {len(raw_changes)} changes were read.")
        raw_changes = raw_changes[:MAX_CHANGES]

    changes = []
    for i, raw in enumerate(raw_changes, 1):
        if not isinstance(raw, dict):
            changes.append(Change(i, "?", None, error="Change is not a JSON object."))
            continue
        op = str(raw.get("op") or raw.get("type") or "").strip().lower().replace("-", "_")
        op = {"edit": "replace", "search_replace": "replace", "add": "create", "new": "create",
              "write": "rewrite", "overwrite": "rewrite", "remove": "delete", "move": "rename",
              "replace_function": "replace_symbol", "replace_class": "replace_symbol"}.get(op, op)
        line = raw.get("line")
        try:
            line = int(line) if line is not None and not isinstance(line, bool) else None
        except (TypeError, ValueError):
            line = None
        position = str(raw.get("position") or "after").strip().lower()
        c = Change(
            index=i, op=op,
            path=raw.get("path") if isinstance(raw.get("path"), str) else None,
            find=_text(raw.get("find", raw.get("search"))),
            replace=_text(raw.get("replace")),
            anchor=_text(raw.get("anchor")),
            symbol=raw.get("symbol").strip() if isinstance(raw.get("symbol"), str) else None,
            position=position if position in ("before", "after") else "after",
            content=_text(raw.get("content")),
            to=raw.get("to") if isinstance(raw.get("to"), str) else None,
            line=line if line and line > 0 else None,
            base=str(raw["base"]).strip().lower()[:16] if raw.get("base") else None,
            why=str(raw.get("why") or "")[:300],
        )
        c.error = _check(c, position)
        changes.append(c)

    findings = []
    for f in obj.get("findings") or []:
        if not isinstance(f, dict) or not (f.get("issue") or f.get("description")):
            continue
        sev = str(f.get("severity") or "info").lower()
        findings.append({
            "severity": sev if sev in SEVERITIES else "info",
            "path": f.get("path") if isinstance(f.get("path"), str) else None,
            "line": f.get("line") if isinstance(f.get("line"), int) else None,
            "quote": _text(f.get("quote")) or "",
            "issue": str(f.get("issue") or f.get("description")),
            "fix": str(f.get("fix") or ""),
        })
    findings.sort(key=lambda f: SEVERITIES.index(f["severity"]))

    need = []
    for tok in _str_list(obj.get("need_context"), 20):
        tok = tok.lstrip("@").strip()
        if tok and tok.lower() not in ("none", "n/a") and tok not in need:
            need.append(tok)
    nxt = obj.get("next_task")
    return Changeset(changes=changes, summary=str(obj.get("summary") or "")[:500],
                     plan=_str_list(obj.get("plan"), 12), findings=findings[:100], need_context=need,
                     next_task=nxt.strip() if isinstance(nxt, str) and nxt.strip() else None, notes=notes)


def _check(c: Change, raw_position: str) -> Optional[str]:
    if c.op not in OPS:
        return f"Unknown op {c.op!r}; use one of: {', '.join(OPS)}."
    if not c.path or not c.path.strip():
        return "Missing \"path\"."
    if c.op == "replace":
        if c.find is None or not c.find.strip():
            return "replace needs a non-empty \"find\" (use create for new files, insert to add lines)."
        if c.replace is None:
            return "replace needs \"replace\" (use \"\" to delete the lines)."
    elif c.op == "insert":
        if c.content is None or not c.content.strip():
            return "insert needs \"content\"."
        if bool(c.anchor and c.anchor.strip()) == bool(c.symbol):
            return "insert needs exactly one of \"anchor\" or \"symbol\"."
        if raw_position not in ("before", "after"):
            return "\"position\" must be \"before\" or \"after\"."
    elif c.op == "replace_symbol":
        if not c.symbol:
            return "replace_symbol needs \"symbol\"."
        if c.content is None:
            return "replace_symbol needs \"content\" (use \"\" to delete the symbol)."
    elif c.op in ("create", "rewrite"):
        if c.content is None:
            return f"{c.op} needs \"content\"."
    elif c.op == "rename":
        if not c.to or not c.to.strip():
            return "rename needs \"to\"."
    return None


def lines_of(text: Optional[str]) -> List[str]:
    """Split a JSON string field into lines; one trailing newline is not an extra line."""
    if not text:
        return []
    text = text.replace("\r\n", "\n")
    if text.endswith("\n"):
        text = text[:-1]
    return text.split("\n")


# ------------------------------------------------------------- interchange
def _nocr(s: str) -> str:
    return s[:-1] if s.endswith("\r") else s


def _count(lines: List[str], block: List[str]) -> int:
    n = len(block)
    if not n:
        return 0
    return sum(1 for i in range(len(lines) - n + 1) if lines[i:i + n] == block)


def minimal_changes(path: str, before: Optional[str], after: Optional[str],
                    max_context: int = 8) -> List[dict]:
    """The smallest ordered list of ops that turns `before` into `after`. Each `find`
    is unique in the file as it is when that op applies (top to bottom)."""
    if before is None and after is None:
        return []
    if before is None:
        return [{"op": "create", "path": path, "content": after.replace("\r\n", "\n")}]
    if after is None:
        return [{"op": "delete", "path": path}]
    a = [_nocr(l) for l in before.split("\n")]
    b = [_nocr(l) for l in after.split("\n")]
    if a == b:
        return []
    groups = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if groups and i1 - groups[-1][1] <= 2:
            groups[-1] = (groups[-1][0], i2, groups[-1][2], j2)
        else:
            groups.append((i1, i2, j1, j2))

    ops = []
    for i1, i2, j1, j2 in groups:
        working = b[:j1] + a[i1:]  # earlier ops already applied, this one and later ones not yet
        old, new = a[i1:i2], b[j1:j2]
        start, end = j1, j1 + len(old)
        k_before = k_after = 0
        find = old
        while True:
            find = working[start - k_before:end + k_after]
            if find and any(x.strip() for x in find) and _count(working, find) == 1:
                break
            can_before, can_after = start - k_before > 0, end + k_after < len(working)
            if (k_before + k_after) >= 2 * max_context or not (can_before or can_after):
                break
            if can_before and (k_before <= k_after or not can_after):
                k_before += 1
            else:
                k_after += 1
        pre, post = working[start - k_before:start], working[end:end + k_after]
        op = {"op": "replace", "path": path, "find": "\n".join(find),
              "replace": "\n".join(pre + new + post), "line": start - k_before + 1}
        if not find or not any(x.strip() for x in find) or _count(working, find) != 1:
            # Whitespace-only or unavoidably repeated context: the line hint picks the spot.
            op["why"] = "positioned by line hint"
        ops.append(op)
    return ops


def to_document(file_changes: List[Tuple[str, Optional[str], Optional[str]]], summary: str = "",
                plan: Optional[List[str]] = None) -> dict:
    """A canonical changeset for (path, before, after) triples."""
    changes = []
    for path, before, after in file_changes:
        tag = content_tag(before)
        for op in minimal_changes(path, before, after):
            if tag and op["op"] != "create":
                op["base"] = tag
            changes.append(op)
    return {"schema": SCHEMA_ID, "summary": summary, "plan": list(plan or []), "changes": changes}
