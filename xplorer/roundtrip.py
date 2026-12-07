"""Model-agnostic export/import round trip: compile a paste-ready prompt for any
model (Gemini, Claude, ChatGPT, a local model, an agent), then bring the answer back.

Outbound, `build_prompt` wraps the selected context in a prompt with a strict,
machine-parseable response contract: `xplorer.changes/1` JSON (see changeset.py,
the default) or text blocks. Inbound, `parse_answer` + `plan_answer` turn whatever
comes back (JSON changes, SEARCH/REPLACE blocks, FULL FILE blocks or unified diffs,
including chat-UI copy artifacts) into verified per-file results. A file is only
ever changed all-or-nothing: if one of its edits does not apply cleanly, none of
them are, and `build_repair_prompt` asks the model to fix exactly those.

Pure functions only: no Flask, no disk access. Callers supply `read_file` and
`resolve_path`, which is where sandboxing lives.
"""
from __future__ import annotations

import difflib
import hashlib
import html
import posixpath
import re
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from . import changeset as cs
from . import symbols
from .context_engineer import est_tokens, redact_secrets

REDACTED = "<redacted-secret>"
MAX_ANSWER_CHARS = 2_000_000

# ---------------------------------------------------------------- protocol
_SR_SHAPE = """```
path/to/file.ext
<<<<<<< SEARCH
exact existing lines, copied verbatim from the file
=======
the new lines that replace them
>>>>>>> REPLACE
```"""

_FULL_SHAPE = """```
path/to/file.ext
<<<<<<< FULL FILE
the complete new contents of the file
>>>>>>> END FILE
```"""

_COMMON_BLOCK_RULES = [
    "Line 1 inside the fence is the repo-relative path exactly as written in a path=\"...\" "
    "attribute. No language tag, backticks, bold or \"File:\" prefix on that line.",
    "If the code inside a block contains ``` lines, open and close that block with ```` "
    "(four backticks) instead.",
    "Never write placeholders such as \"... existing code ...\" or \"rest unchanged\", and never "
    f"write {REDACTED}: anything you emit is written to disk verbatim.",
    "Do not rename or delete files; describe such steps in prose instead.",
]

_NEED_CONTEXT_RULE = ("If you need a file or symbol that is not shown, do not guess its contents. "
                      "Finish your answer with one line: NEED_CONTEXT: @path/to/file.ext @SymbolName")


def _sr_contract() -> str:
    rules = [
        "SEARCH is copied character-for-character from the current file: same indentation, quotes, "
        "comments and blank lines. Copy only from fidelity=\"full\", \"snippet\" or \"symbol\" text — "
        "never from \"skeleton\", \"summary\", \"excerpt\" or \"diff\" text, and never from the tree.",
        "Keep each SEARCH small but unique within its file: the lines you change plus 2-3 unchanged "
        "lines of context. Several small blocks beat one large block.",
        "Blocks for the same file apply top to bottom; each SEARCH must match the file as it is "
        "after the previous blocks have been applied.",
        "New file: leave SEARCH empty. Remove lines: leave REPLACE empty.",
    ] + _COMMON_BLOCK_RULES + ["Do not emit unified diffs or whole files."]
    return "\n".join([
        "Your answer is applied to the repository automatically by a parser. Follow this protocol exactly.",
        "",
        "1. Start with a short plan: at most 5 bullets.",
        "2. Emit one fenced block per change, in exactly this shape:",
        "",
        _SR_SHAPE,
        "",
        "Rules for edit blocks:",
        *[f"- {r}" for r in rules],
        "",
        f"3. {_NEED_CONTEXT_RULE}",
    ])


def _full_contract() -> str:
    rules = [
        "Emit one block per file you change or create, containing the entire file — not a fragment.",
        "Files you do not change must not appear.",
    ] + _COMMON_BLOCK_RULES
    return "\n".join([
        "Your answer is applied to the repository automatically by a parser. Follow this protocol exactly.",
        "",
        "1. Start with a short architectural note: at most 5 bullets.",
        "2. Emit each changed file in exactly this shape:",
        "",
        _FULL_SHAPE,
        "",
        "Rules:",
        *[f"- {r}" for r in rules],
        "",
        f"3. {_NEED_CONTEXT_RULE}",
    ])


OUTPUT_MODES: Dict[str, Dict[str, str]] = {
    **{name: {"label": spec["label"], "role": spec["role"], "contract": cs.contract(name), "format": "json"}
       for name, spec in cs.MODES.items()},
    "cursor_edits": {
        "label": "Surgical edits (SEARCH/REPLACE)",
        "role": "Act as an expert pair-programmer making minimal, surgical, production-quality changes.",
        "contract": _sr_contract(),
        "format": "text",
    },
    "full_files": {
        "label": "Complete files",
        "role": "Act as an expert engineer delivering complete, drop-in replacement files.",
        "contract": _full_contract(),
        "format": "text",
    },
    "architect": {
        "label": "Architecture & plan (no edits)",
        "role": "Act as a principal engineer. Analyse before anyone writes code.",
        "format": "text",
        "contract": "\n".join([
            "Do not write edit blocks. Structure your answer as:",
            "1. Findings — grounded in the shown code; cite each one as `path` + symbol.",
            "2. Risks and edge cases — concurrency, failure modes, security, migrations.",
            "3. Plan — numbered steps, each naming the exact files and symbols to change.",
            "4. On the last lines, exactly:",
            "   NEXT_TASK: <one-paragraph implementation task for the first step, naming files as @path>",
            f"   {_NEED_CONTEXT_RULE}",
        ]),
    },
    "review": {
        "label": "Adversarial review (+ optional fixes)",
        "role": "Act as a meticulous adversarial reviewer: bugs, races, security, performance.",
        "format": "text",
        "contract": "\n".join([
            "List findings ordered by severity (critical, high, medium, low). For each: severity, `path`, "
            "a verbatim quote of the offending line(s), why it is wrong, and the fix.",
            "Only report issues supported by the shown code; say \"none found\" rather than speculate.",
            "For each fix you are confident in, also emit an edit block so it can be applied "
            "automatically, using this protocol:",
            "",
            _sr_contract(),
        ]),
    },
}

DEFAULT_OUTPUT_MODE = "json_changes"

# Which follow-up modes keep the user in the same family (JSON vs text blocks).
FOLLOW_UP_MODES = {"json": {"edit": "json_changes", "review": "json_review"},
                   "text": {"edit": "cursor_edits", "review": "review"}}


def mode_format(output_mode: Optional[str]) -> str:
    return (OUTPUT_MODES.get(output_mode or "") or OUTPUT_MODES[DEFAULT_OUTPUT_MODE])["format"]


_HOW_TO_READ = [
    "Every <item> and <file> body is the file's current text, verbatim, unless its fidelity says otherwise.",
    "fidelity=\"full\": the whole file. fidelity=\"snippet\" / \"symbol\": exact excerpts (lines=\"a-b\"). "
    "Lines such as \"... (lines 10-40 omitted)\" or ending in \"(enclosing, L12)\" are annotations, "
    "not file text; omitted regions are unknown — do not guess them.",
    "fidelity=\"skeleton\": signatures only, bodies elided — reference material, not editable text.",
    "fidelity=\"diff\": uncommitted git changes. fidelity=\"summary\" / \"excerpt\": notes that may not "
    "be verbatim.",
    "sha=\"...\" is a version tag of the whole file as shown; it lets the importer detect files that "
    "changed after this prompt was made.",
    f"{REDACTED} marks a credential removed before sharing.",
    "<explicit_context> was hand-picked by the user and outranks <auto_retrieved_context>.",
]


def _attr(value) -> str:
    return (str(value).replace("&", "&amp;").replace('"', "&quot;")
            .replace("<", "&lt;").replace("\n", " "))


def build_prompt(*, repo_name: str, task: str, explicit_blocks: Iterable[dict] = (),
                 auto_blocks: Iterable[dict] = (), repo_map: str = "", tree: str = "",
                 output_mode: str = DEFAULT_OUTPUT_MODE) -> Tuple[str, int, int]:
    """Assemble the export prompt. Returns (prompt, approx_tokens, secrets_redacted).

    Layout follows long-context guidance: task preview first, bulky context in
    the middle, the output contract and the task itself last. Blocks may carry a
    `sha` (changeset.content_tag of the whole file) so the import can detect drift."""
    if output_mode not in OUTPUT_MODES:
        output_mode = DEFAULT_OUTPUT_MODE
    mode = OUTPUT_MODES[output_mode]
    out = [f'<context_pack repo="{_attr(repo_name)}" mode="{_attr(output_mode)}">',
           "<role>", f"You are working in the `{repo_name}` codebase. {mode['role']}", "</role>", "",
           "<task_preview>", task, "</task_preview>", "",
           "<how_to_read>", *[f"- {r}" for r in _HOW_TO_READ], "</how_to_read>", ""]
    if repo_map.strip():
        out += ["<repo_map>",
                "legend: [F] full file  [S] focused snippets  [K] skeleton  [·] summary only",
                repo_map.rstrip(), "</repo_map>", ""]
    if tree.strip():
        out += ["<repository_tree>", tree.rstrip(), "</repository_tree>", ""]

    explicit = list(explicit_blocks)
    if explicit:
        out.append("<explicit_context>")
        for b in explicit:
            attrs = [f'path="{_attr(b.get("path") or b.get("source") or "snippet")}"',
                     f'kind="{_attr(b.get("kind") or "pinned")}"',
                     f'fidelity="{_attr(b.get("fidelity") or "excerpt")}"']
            if b.get("lines"):
                attrs.append(f'lines="{_attr(b["lines"])}"')
            if b.get("sha"):
                attrs.append(f'sha="{_attr(b["sha"])}"')
            if b.get("source") and b.get("source") != b.get("path"):
                attrs.append(f'source="{_attr(b["source"])}"')
            out += [f"<item {' '.join(attrs)}>", (b.get("content") or "").rstrip(), "</item>"]
        out += ["</explicit_context>", ""]

    auto = list(auto_blocks)
    if auto:
        out.append("<auto_retrieved_context>")
        for b in auto:
            attrs = [f'path="{_attr(b["path"])}"', f'fidelity="{_attr(b["fidelity"])}"']
            if b.get("lines"):
                attrs.append(f'lines="{_attr(b["lines"])}"')
            if b.get("sha"):
                attrs.append(f'sha="{_attr(b["sha"])}"')
            if b.get("why"):
                attrs.append(f'why="{_attr(b["why"])}"')
            out += [f"<file {' '.join(attrs)}>", (b.get("content") or "").rstrip(), "</file>"]
        out += ["</auto_retrieved_context>", ""]

    out += [f'<output_contract mode="{_attr(output_mode)}">', mode["contract"], "</output_contract>", "",
            "<task>", task, "</task>", "",
            "Respond now, following <output_contract> exactly.",
            "</context_pack>"]
    prompt, redacted = redact_secrets("\n".join(out) + "\n")
    return prompt, est_tokens(prompt), redacted


# ------------------------------------------------------------------ parsing
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})\s*([^`]*?)\s*$")
_SEARCH_RE = re.compile(r"^(?P<prefix>.*?)<{5,9} ?SEARCH\s*$")
_DIVIDER_RE = re.compile(r"^\s*={7}\s*$")
_REPLACE_END_RE = re.compile(r"^\s*>{5,9} ?REPLACE\s*$")
_FULL_RE = re.compile(r"^(?P<prefix>.*?)<{5,9} ?FULL[ _-]?FILE\s*$", re.I)
_FULL_END_RE = re.compile(r"^\s*>{5,9} ?END(?:[ _-]?OF)?[ _-]?FILE\s*$", re.I)
_DIFF_OLD_RE = re.compile(r"--- (?P<path>\S+)")
_DIFF_NEW_RE = re.compile(r"^\+\+\+ (?P<path>\S+)")
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_NEED_RE = re.compile(r"^[\s*_>`#-]*NEED_CONTEXT[*_`]*\s*:\s*(.+)$", re.M | re.I)
_NEXT_RE = re.compile(r"^[\s*_>`#-]*NEXT_TASK[*_`]*\s*:\s*(.+)$", re.M | re.I)
_ESCAPED_MARKERS_RE = re.compile(r"(?:&lt;){5,9} ?SEARCH|(?:&gt;){5,9} ?REPLACE|(?:&lt;){5,9} ?FULL", re.I)
_AUTOLINK_RE = re.compile(r"\[((?:https?|ftp)://[^\]\s]+)\]\(\1\)")
_ENTITY_RE = re.compile(r"&(?:lt|gt|amp|quot|#39|#x27);")
_MARKUP_EXTS = {".html", ".htm", ".xhtml", ".xml", ".svg", ".vue", ".jinja", ".j2", ".jsp", ".erb"}
_PATH_TOKEN_RE = re.compile(r"^[\w.@+~\-/]+$")
_BARE_FILENAMES = {"makefile", "dockerfile", "procfile", "license", "gemfile", "rakefile",
                   "jenkinsfile", "vagrantfile", "brewfile", "caddyfile", "justfile"}
_PLACEHOLDER_RE = re.compile(
    r"^\s*(?:#|//|/\*+|\*|<!--|--|;|\{/\*)?\s*(?:"
    r"(?:\.\.\.|…)\s*\(?\s*(?:rest|remaining|existing|unchanged|other|previous|same|more|omitted|keep)\b"
    r"|(?:the\s+)?rest\s+of\s+(?:the\s+)?(?:code|file|function|class|method|implementation|module|component)\b"
    r"|(?:existing|previous|original|unchanged)\s+(?:code|implementation|logic|content|methods|functions)"
    r"\s*(?:here|remains|unchanged|stays|goes\s+here)?\s*(?:\.\.\.|…)?\s*(?:\*/|-->|\*\})?\s*$)",
    re.I)


@dataclass
class Hunk:
    old_start: int
    lines: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def old(self) -> List[str]:
        return [t for op, t in self.lines if op in " -"]

    @property
    def new(self) -> List[str]:
        return [t for op, t in self.lines if op in " +"]


@dataclass
class Edit:
    index: int
    kind: str  # "replace" | "full" | "udiff" | "insert" | "symbol" | "delete" | "rename"
    raw_path: Optional[str]
    line: int
    search: List[str] = field(default_factory=list)
    replace: List[str] = field(default_factory=list)
    hunks: List[Hunk] = field(default_factory=list)
    creates: bool = False
    deletes: bool = False
    error: Optional[str] = None
    # JSON changes only
    op: Optional[str] = None
    hint: Optional[int] = None          # 0-based line hint
    symbol: Optional[str] = None
    position: str = "after"
    to_path: Optional[str] = None
    base: Optional[str] = None
    why: str = ""
    must_exist: bool = False            # rewrite / delete / rename
    must_not_exist: bool = False        # create

    @property
    def label(self) -> str:
        if self.op:
            return self.op
        return {"replace": "SEARCH/REPLACE", "full": "FULL FILE", "udiff": "unified diff"}[self.kind]


@dataclass
class ParsedAnswer:
    edits: List[Edit]
    need_context: List[str]
    next_task: Optional[str]
    notes: List[str]
    # Entities like &gt; present but no raw < or > anywhere: the paste was HTML-escaped.
    escaped_hint: bool = False
    format: str = "text"                # "json" | "text"
    summary: str = ""
    plan: List[str] = field(default_factory=list)
    findings: List[dict] = field(default_factory=list)
    json_error: Optional[str] = None


def _clean_path(text: Optional[str]) -> Optional[str]:
    """Pull a file path out of a heading, fence info string, comment or label."""
    if not text:
        return None
    s = text.strip()
    s = re.sub(r"^(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s*)", "", s)
    s = re.sub(r"^(?://+|#+|--|;+|<!--|/\*+)\s*", "", s)
    s = re.sub(r"\s*(?:-->|\*/)\s*$", "", s)
    s = s.replace("**", "").replace("__", " ").strip()
    s = re.sub(r"^(?:file(?:path|name)?|path|in|update|edit|modify|create|new file)\s*[:=]?\s+",
               "", s, flags=re.I)
    s = re.sub(r"^(?:file(?:path|name)?|path)\s*[:=]\s*", "", s, flags=re.I)
    for token in reversed(re.split(r"[\s,]+|(?<=[A-Za-z])\:(?=[\w./])", s)):
        tok = token.strip("`'\"*:()[]<>")
        if not tok or "://" in tok or not _PATH_TOKEN_RE.match(tok):
            continue
        if "/" in tok or ("." in tok.strip(".") and not tok.endswith(".")) \
                or tok.lower() in _BARE_FILENAMES or re.match(r"^\.[A-Za-z0-9_][\w.\-]*$", tok):
            return tok
    return None


_INHERIT = object()


def _path_before(lines: List[str], i: int, prefix: str):
    if prefix.strip():
        cand = _clean_path(prefix)
        if cand:
            return cand
    j, seen_fence = i - 1, False
    while j >= 0 and i - j <= 6:
        s = lines[j].strip()
        if not s:
            j -= 1
            continue
        if _REPLACE_END_RE.match(s) or _FULL_END_RE.match(s):
            return _INHERIT
        fm = _FENCE_RE.match(lines[j])
        if fm:
            cand = _clean_path(fm.group(2))
            if cand:
                return cand
            if seen_fence:
                return None
            seen_fence = True
            j -= 1
            continue
        return _clean_path(s)
    return None


def _normalize_answer(answer: str) -> Tuple[str, List[str]]:
    notes = []
    text = (answer or "").replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    if _ESCAPED_MARKERS_RE.search(text):
        text = html.unescape(text)
        notes.append("The answer was HTML-escaped (copied from rendered output); it was unescaped.")
    return text, notes


def _edits_from_changeset(doc: "cs.Changeset") -> List[Edit]:
    edits = []
    for c in doc.changes:
        e = Edit(index=c.index, kind="replace", raw_path=c.path, line=0, op=c.op, error=c.error,
                 hint=(c.line - 1) if c.line else None, base=c.base, why=c.why, position=c.position)
        if c.op == "replace":
            e.search, e.replace = cs.lines_of(c.find), cs.lines_of(c.replace)
        elif c.op == "insert":
            e.kind, e.symbol = "insert", c.symbol
            e.search, e.replace = cs.lines_of(c.anchor), cs.lines_of(c.content)
        elif c.op == "replace_symbol":
            e.kind, e.symbol, e.replace = "symbol", c.symbol, cs.lines_of(c.content)
        elif c.op in ("create", "rewrite"):
            e.kind, e.replace = "full", cs.lines_of(c.content)
            e.must_not_exist, e.must_exist = c.op == "create", c.op == "rewrite"
        elif c.op == "delete":
            e.kind, e.must_exist = "delete", True
        elif c.op == "rename":
            e.kind, e.must_exist, e.to_path = "rename", True, c.to
        edits.append(e)
    return edits


def _parse_json_answer(text: str, notes: List[str], escaped_hint: bool) -> Optional[ParsedAnswer]:
    """JSON changes, or None when the answer is not meant to be JSON. A malformed
    JSON answer becomes one problem, so the repair prompt asks for valid JSON."""
    if not cs.looks_like_changeset(text):
        return None
    has_blocks = any(_SEARCH_RE.match(l) or _FULL_RE.match(l) or _HUNK_RE.match(l) for l in text.split("\n"))
    obj, extract_notes, error = cs.extract(text)
    if obj is not None and has_blocks and not any(
            isinstance(c, dict) and ("op" in c or "type" in c) for c in obj.get("changes") or []):
        obj = None  # a text answer whose edited file happens to contain a "changes" key
    if obj is None:
        if has_blocks:
            return None  # text blocks that merely mention "changes": parse those instead
        bad = Edit(index=1, kind="replace", raw_path=None, line=0, op="json",
                   error=f"The answer looks like JSON changes but is not valid JSON: {error}")
        return ParsedAnswer(edits=[bad], need_context=[], next_task=None, notes=notes,
                            escaped_hint=escaped_hint, format="json", json_error=error)
    doc = cs.validate(obj)
    return ParsedAnswer(edits=_edits_from_changeset(doc), need_context=doc.need_context,
                        next_task=doc.next_task, notes=notes + extract_notes + doc.notes,
                        escaped_hint=escaped_hint, format="json", summary=doc.summary, plan=doc.plan,
                        findings=doc.findings)


def parse_answer(answer: str) -> ParsedAnswer:
    text, notes = _normalize_answer(answer)
    escaped_hint = bool(_ENTITY_RE.search(text)) and "<" not in text and ">" not in text
    as_json = _parse_json_answer(text, notes, escaped_hint)
    if as_json is not None:
        return as_json
    lines = text.split("\n")
    edits: List[Edit] = []
    n = len(lines)
    i = 0
    last_path, last_fence_id, fence_id, open_fence = None, -1, 0, None

    def add(edit: Edit, fence: int):
        nonlocal last_path, last_fence_id
        edits.append(edit)
        if edit.raw_path:
            last_path, last_fence_id = edit.raw_path, fence

    while i < n:
        line = lines[i]
        sm, fm_full = _SEARCH_RE.match(line), _FULL_RE.match(line)
        if sm or fm_full:
            is_full = bool(fm_full) and not sm
            m = fm_full if is_full else sm
            path = _path_before(lines, i, m.group("prefix"))
            if path is _INHERIT:
                path = last_path if last_fence_id == fence_id else None
            edit = Edit(index=len(edits) + 1, kind="full" if is_full else "replace",
                        raw_path=path, line=i + 1)
            j = i + 1
            if is_full:
                body = []
                while j < n and not _FULL_END_RE.match(lines[j]):
                    body.append(lines[j])
                    j += 1
                if j >= n:
                    edit.error = "Unterminated FULL FILE block (missing '>>>>>>> END FILE')."
                edit.replace = body
            else:
                search, replace, state = [], [], "search"
                while j < n:
                    cur = lines[j]
                    if state == "search" and _DIVIDER_RE.match(cur):
                        state = "replace"
                    elif state == "replace" and _REPLACE_END_RE.match(cur):
                        break
                    elif _SEARCH_RE.match(cur):
                        edit.error = "Malformed block: a new SEARCH started before '>>>>>>> REPLACE'."
                        j -= 1
                        break
                    else:
                        (search if state == "search" else replace).append(cur)
                    j += 1
                if not edit.error and (j >= n or state != "replace"):
                    edit.error = ("Unterminated SEARCH/REPLACE block (missing '=======' or "
                                  "'>>>>>>> REPLACE').")
                edit.search, edit.replace = search, replace
            if not edit.raw_path and not edit.error:
                edit.error = "No file path found for this block (put the path on the line above SEARCH)."
            add(edit, fence_id)
            i = j + 1
            continue

        dm = _DIFF_OLD_RE.search(line)
        if dm and i + 1 < n and _DIFF_NEW_RE.match(lines[i + 1]):
            old_path = dm.group("path").split("\t")[0]
            new_path = _DIFF_NEW_RE.match(lines[i + 1]).group("path").split("\t")[0]
            edit = Edit(index=len(edits) + 1, kind="udiff", line=i + 1,
                        raw_path=None if new_path == "/dev/null" else new_path,
                        creates=old_path == "/dev/null", deletes=new_path == "/dev/null")
            if edit.deletes:
                edit.raw_path = old_path
            j, hunk = i + 2, None
            while j < n:
                cur = lines[j]
                hm = _HUNK_RE.match(cur)
                if hm:
                    hunk = Hunk(old_start=int(hm.group(1)))
                    edit.hunks.append(hunk)
                elif hunk is None:
                    break
                elif cur.startswith("diff --git") or (
                        _DIFF_OLD_RE.match(cur) and j + 1 < n and _DIFF_NEW_RE.match(lines[j + 1])):
                    break
                elif _FENCE_RE.match(cur) and cur.strip()[:3] in ("```", "~~~"):
                    break
                elif cur == "":
                    hunk.lines.append((" ", ""))
                elif cur[0] in " +-":
                    hunk.lines.append((cur[0], cur[1:]))
                elif cur.startswith("\\"):
                    pass
                else:
                    break
                j += 1
            for h in edit.hunks:
                while h.lines and h.lines[-1] == (" ", ""):
                    h.lines.pop()
            edit.hunks = [h for h in edit.hunks if h.lines]
            if edit.deletes:
                edit.error = "Deleting files is not supported; delete it yourself if intended."
            elif not edit.hunks:
                edit.error = "Unified diff header without any hunks."
            add(edit, fence_id)
            i = j
            continue

        fm = _FENCE_RE.match(line)
        if fm:
            marker = fm.group(1)
            if open_fence is None:
                open_fence = marker
                fence_id += 1
            elif marker[0] == open_fence[0] and len(marker) >= len(open_fence) and not fm.group(2):
                open_fence = None
                fence_id += 1
        i += 1

    need = []
    for m in _NEED_RE.finditer(text):
        for tok in re.findall(r"@?([\w./\-]+)", m.group(1)):
            tok = tok.strip(".")
            if tok and tok.lower() not in ("none", "n/a") and tok not in need:
                need.append(tok)
    nxt = _NEXT_RE.search(text)
    return ParsedAnswer(edits=edits, need_context=need[:20],
                        next_task=nxt.group(1).strip() if nxt else None, notes=notes,
                        escaped_hint=escaped_hint)


# ---------------------------------------------------------------- matching
class EditError(Exception):
    def __init__(self, message: str, closest: Optional[dict] = None, already_applied=False):
        super().__init__(message)
        self.closest = closest
        self.already_applied = already_applied


def _lead(s: str) -> str:
    return s[: len(s) - len(s.lstrip())]


def _nocr(s: str) -> str:
    """Lines keep their own '\\r' (mixed line endings survive edits); compare without it."""
    return s[:-1] if s.endswith("\r") else s


def _find(lines: List[str], search: List[str], key) -> List[int]:
    n = len(search)
    if n == 0 or n > len(lines):
        return []
    keyed = [key(s) for s in search]
    first = keyed[0]
    return [i for i in range(len(lines) - n + 1)
            if key(lines[i]) == first and all(key(lines[i + k]) == keyed[k] for k in range(1, n))]


def _find_indent(lines: List[str], search: List[str]) -> List[Tuple[int, str, str]]:
    """Matches where the whole block is uniformly shifted. Returns (pos, op, ws)."""
    n = len(search)
    k0 = next((k for k, s in enumerate(search) if s.strip()), None)
    if k0 is None or n > len(lines):
        return []
    out = []
    for i in range(len(lines) - n + 1):
        o, s = lines[i + k0], search[k0]
        if o.strip() != s.strip():
            continue
        wo, ws = _lead(o), _lead(s)
        if wo == ws:
            continue
        if wo.startswith(ws):
            op, delta = "add", wo[len(ws):]
            ok = all((not search[k].strip() and not lines[i + k].strip())
                     or lines[i + k].rstrip() == delta + search[k].rstrip() for k in range(n))
        elif ws.startswith(wo):
            op, delta = "remove", ws[len(wo):]
            ok = all((not search[k].strip() and not lines[i + k].strip())
                     or search[k].rstrip() == delta + lines[i + k].rstrip() for k in range(n))
        else:
            continue
        if ok:
            out.append((i, op, delta))
    return out


def _reindent(replace: List[str], op: str, delta: str) -> List[str]:
    if op == "add":
        return [delta + r if r.strip() else r for r in replace]
    return [r[len(delta):] if r.startswith(delta) else r.lstrip(" \t") if r.strip() and
            len(_lead(r)) < len(delta) else r for r in replace]


def _demangle(line: str) -> str:
    return _AUTOLINK_RE.sub(r"\1", line)


def _variants(search: List[str], replace: List[str]):
    yield "", search, replace
    html_s, html_r = [html.unescape(s) for s in search], [html.unescape(r) for r in replace]
    yield "html-entities", html_s, html_r
    ws_s = [s.replace("\u00a0", " ").replace("\u200b", "") for s in search]
    ws_r = [r.replace("\u00a0", " ").replace("\u200b", "") for r in replace]
    yield "non-breaking spaces", ws_s, ws_r
    yield "markdown autolinks", [_demangle(s) for s in search], [_demangle(r) for r in replace]

    def trim(s, r):
        s, r = list(s), list(r)
        while s and not s[0].strip():
            s.pop(0)
            if r and not r[0].strip():
                r.pop(0)
        while s and not s[-1].strip():
            s.pop()
            if r and not r[-1].strip():
                r.pop()
        return s, r
    yield "blank-line padding", *trim(search, replace)
    all_s = [_demangle(html.unescape(s)).replace("\u00a0", " ").replace("\u200b", "") for s in search]
    all_r = [_demangle(html.unescape(r)).replace("\u00a0", " ").replace("\u200b", "") for r in replace]
    yield "copy artifacts", *trim(all_s, all_r)


def _closest(lines: List[str], search: List[str]) -> Optional[dict]:
    meaningful = [(k, s.strip()) for k, s in enumerate(search) if len(s.strip()) >= 4]
    if not meaningful or not lines:
        return None
    where = defaultdict(list)
    for idx, l in enumerate(lines):
        st = l.strip()
        if st:
            where[st].append(idx)
    votes = Counter()
    for k, st in meaningful:
        for idx in where.get(st, [])[:50]:
            votes[idx - k] += 1
    starts = [s for s, _ in votes.most_common(6)]
    if not starts:
        stripped = [l.strip() for l in lines]
        for k, st in meaningful[:6]:
            for m in difflib.get_close_matches(st, stripped, n=2, cutoff=0.6):
                starts.append(stripped.index(m) - k)
    if not starts:
        return None
    n = len(search)
    target = "\n".join(search)
    best = None
    for st in starts:
        st = max(0, min(st, max(0, len(lines) - n)))
        window = lines[st:st + n]
        ratio = difflib.SequenceMatcher(None, target, "\n".join(window), autojunk=False).ratio()
        if best is None or ratio > best[0]:
            best = (ratio, st, window)
    if best is None or best[0] < 0.3:
        return None
    return {"start": best[1] + 1, "end": best[1] + len(best[2]), "similarity": round(best[0], 2),
            "text": "\n".join(_nocr(l) for l in best[2])}


def _locate(lines: List[str], search: List[str], replace: List[str], hint: Optional[int] = None):
    """Find `search` in `lines`, loosening step by step. Returns
    (start, length, replacement, warnings). Ambiguity is an error unless a
    line-number hint (unified diffs) picks the nearest occurrence."""
    for label, s, r in _variants(search, replace):
        if not s:
            continue
        if label and s == search and r == replace:
            continue
        for how, hits in (("exact", _find(lines, s, _nocr)),
                          ("trailing whitespace", _find(lines, s, str.rstrip))):
            if not hits:
                continue
            warn = [f"matched after fixing {label}"] if label else []
            if how != "exact":
                warn.append("matched ignoring trailing whitespace")
            pos = _pick(hits, hint, s, warn)
            return pos, len(s), r, warn
        ind = _find_indent(lines, s)
        if ind:
            pos = _pick([h[0] for h in ind], hint, s, [])
            op, delta = next((h[1], h[2]) for h in ind if h[0] == pos)
            warn = ([f"matched after fixing {label}"] if label else []) + ["indentation adjusted"]
            return pos, len(s), _reindent(r, op, delta), warn

    meaningful = [x.strip() for x in replace if x.strip()]
    if len(meaningful) >= 2 or sum(map(len, meaningful)) >= 30:
        for _, _, r in _variants(replace, replace):
            if r and len(_find(lines, r, str.rstrip)) == 1:
                raise EditError("Already applied: the REPLACE text is already in the file.",
                                already_applied=True)
    raise EditError("SEARCH text not found in the current file.", closest=_closest(lines, search))


def _same_block(window: List[str], block: List[str]) -> bool:
    if len(window) != len(block):
        return False
    if [_nocr(l).rstrip() for l in window] == [b.rstrip() for b in block]:
        return True
    return any(h[0] == 0 for h in _find_indent(window, block))


def _guard_reapply(working: List[str], pos: int, length: int, repl: List[str]) -> None:
    """A re-pasted insertion still matches SEARCH, but its REPLACE block already
    surrounds the match (at any indentation); applying it again would duplicate
    or re-nest lines. SEARCH may sit anywhere inside REPLACE."""
    if len(repl) <= length:
        return
    matched = [_nocr(l).strip() for l in working[pos:pos + length]]
    want = [r.strip() for r in repl]
    for k in range(len(want) - length + 1):
        if want[k:k + length] != matched or pos - k < 0:
            continue
        if _same_block(working[pos - k:pos - k + len(repl)], repl):
            raise EditError("Already applied: the inserted lines are already present.",
                            already_applied=True)


def _restore_eol(new_lines: List[str], replaced: List[str], original: set,
                 at_eof: bool = False) -> List[str]:
    """Lines carried over from the replaced region keep their own ending; new
    lines get the file's dominant one. The file's final element (text after the
    last newline) has no ending of its own, so it is never used as a source."""
    own: Dict[str, str] = {}
    for line in (replaced[:-1] if at_eof else replaced):
        own.setdefault(_nocr(line), line)
    cr = "\r" if getattr(original, "crlf", False) else ""
    return [own.get(line, line + cr) for line in new_lines]


def _pick(hits: List[int], hint: Optional[int], search: List[str], warn: List[str]) -> int:
    if len(hits) == 1:
        return hits[0]
    if hint is not None and any(s.strip() for s in search):
        warn.append(f"{len(hits)} identical matches; used the one nearest line {hint + 1}")
        return min(hits, key=lambda h: abs(h - hint))
    raise EditError(f"SEARCH text matches {len(hits)} places; add more surrounding context "
                    "so it is unique.")


def _check_new_lines(new_lines: Iterable[str], original: set) -> None:
    for ln in new_lines:
        if REDACTED in ln:
            raise EditError(f"REPLACE contains {REDACTED}; refusing to overwrite a credential.")
        if ln.strip() not in original and _PLACEHOLDER_RE.search(ln):
            raise EditError(f"REPLACE contains a placeholder instead of real code: {ln.strip()!r}")


class _Original(set):
    """Stripped lines of the file before editing, plus per-file cleanup policy."""
    unescape = False
    crlf = False


def _clean_new(lines_: List[str], original: set, notes: List[str]) -> List[str]:
    out = []
    links = entities = 0
    unescape = getattr(original, "unescape", False)
    for ln in lines_:
        if ln.strip() not in original:
            new = _demangle(ln)
            links += new != ln
            if unescape and _ENTITY_RE.search(new):
                new, entities = html.unescape(new), entities + 1
            ln = new
        out.append(ln)
    if links:
        notes.append(f"removed {links} chat-UI autolink artifact(s) like [url](url)")
    if entities:
        notes.append(f"decoded HTML entities on {entities} line(s) (the paste was HTML-escaped)")
    return out


# --------------------------------------------------------------- planning
@dataclass
class FilePlan:
    path: str
    status: str = "ok"  # ok | error | unchanged
    exists: bool = True
    before: Optional[str] = None
    after: Optional[str] = None
    edits: List[dict] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None
    renamed_from: Optional[str] = None
    renamed_to: Optional[str] = None
    moved_text: Optional[str] = None  # text handed to the rename target

    @property
    def base_hash(self) -> Optional[str]:
        return sha256(self.before) if self.before is not None else None

    @property
    def after_hash(self) -> Optional[str]:
        return sha256(self.after) if self.after is not None else None

    @property
    def deleted(self) -> bool:
        return self.status == "ok" and self.exists and self.after is None


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_path_resolver(known_paths: Iterable[str],
                       guard: Optional[Callable[[str], Optional[str]]] = None):
    """Map a path written by the model onto a repo path: exact, then unique
    suffix match. Unsafe paths are rejected before anything else."""
    known = set(known_paths)

    def resolve(raw: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
        if not raw:
            return None, "No file path."
        p = raw.strip().strip("`'\"").replace("\\", "/")
        if "\x00" in p:
            return None, "Invalid path."
        for pre in ("a/", "b/", "./"):
            if p.startswith(pre) and p[len(pre):] and (p not in known):
                p = p[len(pre):]
        if p.startswith("/") or re.match(r"^[A-Za-z]:", p):
            return None, f"Absolute paths are not allowed: {raw}"
        norm = posixpath.normpath(p)
        if norm in (".", "") or norm.startswith("../") or norm == ".." or "/../" in f"/{norm}/":
            return None, f"Path escapes the repository: {raw}"
        if guard:
            err = guard(norm)
            if err:
                return None, err
        if norm in known:
            return norm, None
        suffix = [k for k in known if k.endswith("/" + norm)]
        if len(suffix) == 1:
            return suffix[0], None
        if len(suffix) > 1:
            return None, f"Ambiguous path '{raw}': matches {', '.join(sorted(suffix)[:5])}"
        return norm, None
    return resolve


def plan_answer(parsed: ParsedAnswer, read_file: Callable[[str], Optional[str]],
                resolve_path: Callable[[Optional[str]], Tuple[Optional[str], Optional[str]]]) -> dict:
    """Dry-run every edit against current file contents. Nothing is written."""
    problems: List[dict] = []
    grouped: "OrderedDict[str, List[Edit]]" = OrderedDict()
    renames: Dict[str, str] = {}
    for e in parsed.edits:
        if e.error:
            problems.append(_problem(e, e.error))
            continue
        path, err = resolve_path(e.raw_path)
        if err:
            problems.append(_problem(e, err))
            continue
        if e.kind == "rename":
            target, err = resolve_path(e.to_path)
            if not err and target == path:
                err = "rename: \"to\" is the same file."
            elif not err and (path in renames or target in renames or target in renames.values()
                              or path in renames.values()):
                err = "Chained or repeated renames are not supported; rename each file once."
            if err:
                problems.append(_problem(e, err))
                continue
            renames[path] = target
        grouped.setdefault(path, []).append(e)

    targets = set(renames.values())
    files: List[FilePlan] = []
    for path, edits in grouped.items():
        if path in targets:
            continue  # planned right after its rename source
        fp = _plan_file(path, edits, read_file, parsed.escaped_hint)
        files.append(fp)
        if path in renames:
            files.append(_plan_rename_target(renames[path], fp, grouped.get(renames[path], []),
                                             read_file, parsed.escaped_hint))
    return {"files": files, "problems": problems, "need_context": parsed.need_context,
            "next_task": parsed.next_task, "notes": parsed.notes,
            "edit_count": len(parsed.edits), "format": parsed.format, "summary": parsed.summary,
            "plan": parsed.plan, "findings": parsed.findings}


def _problem(e: Edit, msg: str) -> dict:
    return {"index": e.index, "kind": e.label, "line": e.line, "path": e.raw_path, "error": msg,
            "search": "\n".join(e.search) if e.kind in ("replace", "insert") else ""}


def _edit_failure(e: Edit, exc: "EditError") -> dict:
    rec = {"status": "error", "error": str(exc)}
    if exc.closest:
        rec["closest"] = exc.closest
    if e.kind in ("replace", "insert") and e.search:
        rec["search"] = "\n".join(e.search)
    elif e.kind == "udiff":
        rec["search"] = "\n\n".join("\n".join(h.old) for h in e.hunks)
    elif e.kind in ("symbol", "insert") and e.symbol:
        rec["search"] = f"symbol: {e.symbol}"
    return rec


def _plan_file(path: str, edits: List[Edit], read_file, escaped_hint: bool = False) -> FilePlan:
    plan = FilePlan(path=path)
    try:
        raw = read_file(path)
    except Exception as exc:  # sandbox refusals, decode errors, ...
        plan.status, plan.error = "error", str(exc)
        plan.edits = [{"index": e.index, "kind": e.label, "line": e.line, "status": "error",
                       "error": str(exc)} for e in edits]
        return plan
    plan.before, plan.exists = raw, raw is not None
    # Split on "\n" only: CRLF lines keep their "\r", so untouched lines (and mixed
    # line endings) are written back byte-for-byte.
    working: Optional[List[str]] = raw.split("\n") if raw is not None else None
    _check_drift(plan, edits)
    return _run_edits(plan, edits, working, raw, escaped_hint)


def _plan_rename_target(target: str, source: FilePlan, edits: List[Edit], read_file,
                        escaped_hint: bool) -> FilePlan:
    plan = FilePlan(path=target, exists=False, renamed_from=source.path)
    try:
        existing = read_file(target)
    except Exception as exc:
        existing, plan.status, plan.error = None, "error", str(exc)
    if existing is not None:
        plan.status, plan.error = "error", f"Cannot rename {source.path} to {target}: it already exists."
    elif source.status == "error" or source.moved_text is None:
        plan.status = "error"
        plan.error = plan.error or f"Not created: the rename source {source.path} has errors."
    if plan.status == "error":
        plan.edits = [{"index": e.index, "kind": e.label, "line": e.line, "status": "error",
                       "error": plan.error} for e in edits]
        return plan
    return _run_edits(plan, edits, source.moved_text.split("\n"), source.moved_text, escaped_hint)


def _check_drift(plan: FilePlan, edits: List[Edit]) -> None:
    if plan.before is None:
        return
    now = cs.content_tag(plan.before)
    seen = {e.base for e in edits if e.base}
    stale = sorted(b for b in seen if not now.startswith(b) and not b.startswith(now))
    if stale:
        plan.warnings.append(f"file changed since the prompt was exported (sha {stale[0]}, now {now}); "
                             "edits were matched against the current text — review carefully")


def _run_edits(plan: FilePlan, edits: List[Edit], working: Optional[List[str]], raw: Optional[str],
               escaped_hint: bool) -> FilePlan:
    path = plan.path
    original = _Original(l.strip() for l in (working or []))
    original.crlf = raw is not None and raw.count("\r\n") > 0 and raw.count("\r\n") >= raw.count("\n") / 2
    original.unescape = (escaped_hint and not _ENTITY_RE.search(raw or "")
                         and posixpath.splitext(path)[1].lower() not in _MARKUP_EXTS)
    failed = False
    renamed = False

    for e in edits:
        rec = {"index": e.index, "kind": e.label, "line": e.line, "status": "ok", "warnings": []}
        if e.why:
            rec["why"] = e.why
        try:
            if renamed:
                raise EditError(f"{path} was renamed by an earlier change; target the new path instead.")
            if e.kind == "rename":
                if working is None:
                    raise EditError("Cannot rename a file that does not exist.")
                renamed = True
                plan.renamed_to = e.to_path
            else:
                working = _apply_edit(e, working, original, rec["warnings"], path)
        except EditError as exc:
            if exc.already_applied:
                rec["status"] = "already-applied"
                rec["warnings"].append(str(exc))
            else:
                rec.update(_edit_failure(e, exc))
                failed = True
        plan.edits.append(rec)

    if failed:
        plan.status = "error"
        plan.error = "At least one edit did not apply; nothing will be written to this file."
        return plan
    if working is not None and working[-1].endswith("\r") and not (raw or "").endswith("\r"):
        working[-1] = working[-1][:-1]  # no newline at EOF: don't leave a stray "\r"
    text = "\n".join(working) if working is not None else None
    if renamed:
        plan.moved_text, plan.after = text, None
        return plan
    plan.after = text
    if plan.renamed_from is None and plan.after == plan.before:
        plan.status = "unchanged"
    return plan


def _symbol(path: str, working: List[str], name: str, hint: Optional[int]) -> "symbols.Symbol":
    """Locate a function/class/section in the working text (see symbols.py)."""
    try:
        return symbols.locate(path, "\n".join(_nocr(l) for l in working), name, hint)
    except symbols.SymbolError as exc:
        raise EditError(str(exc)) from None


def _shift(block: List[str], indent: str) -> List[str]:
    """Re-indent a block so its first non-blank line starts with `indent`."""
    first = next((l for l in block if l.strip()), None)
    if first is None:
        return block
    cur = _lead(first)
    if cur == indent:
        return block
    out = []
    for l in block:
        if not l.strip():
            out.append(l)
        elif l.startswith(cur):
            out.append(indent + l[len(cur):])
        else:
            out.append(indent + l.lstrip(" \t"))
    return out


def _trim_blank(block: List[str]) -> List[str]:
    block = list(block)
    while block and not block[0].strip():
        block.pop(0)
    while block and not block[-1].strip():
        block.pop()
    return block


def _apply_symbol(e: Edit, working: List[str], original: set, warnings: List[str], path: str):
    sym = _symbol(path, working, e.symbol, e.hint)
    new = _trim_blank(_clean_new(list(e.replace), original, warnings))
    # The doc comment above is replaced too only when the new content brings its own.
    s = (sym.doc_start if sym.doc_start and symbols.looks_like_comment(new, path) else sym.start) - 1
    t = sym.end
    old = working[s:t]
    new = _shift(new, _lead(_nocr(working[sym.decl - 1])))
    _check_new_lines(new, original)
    if [_nocr(x).rstrip() for x in old] == [x.rstrip() for x in new]:
        raise EditError(f"Already applied: `{e.symbol}` already has this content.", already_applied=True)
    kept = {x.strip() for x in new}
    dropped = [_nocr(x).strip() for x in working[sym.start - 1:sym.decl - 1]
               if _nocr(x).strip() and _nocr(x).strip() not in kept]
    if dropped:
        warnings.append(f"replace_symbol drops decorator(s)/attribute(s) {', '.join(dropped[:3])} — "
                        "review carefully")
    if not new:
        warnings.append(f"`{e.symbol}` deleted")
        if 0 < s and t < len(working) and not working[s - 1].strip() and not working[t].strip():
            t += 1  # don't leave a double gap where the symbol was
        return working[:s] + working[t:]
    new = _restore_eol(new, old, original, at_eof=t == len(working))
    return working[:s] + new + working[t:]


def _gap_above(working: List[str], s: int) -> int:
    n, i = 0, s - 1
    while i >= 0 and not working[i].strip():
        n, i = n + 1, i - 1
    return min(2, max(1, n)) if i >= 0 else 1


def _apply_insert(e: Edit, working: List[str], original: set, warnings: List[str], path: str):
    content = _clean_new(list(e.replace), original, warnings)
    _check_new_lines(content, original)
    after = e.position != "before"
    if e.symbol:
        sym = _symbol(path, working, e.symbol, e.hint)
        s, t = (sym.doc_start or sym.start) - 1, sym.end  # never between a doc comment and its code
        block = _shift(_trim_blank(content), _lead(_nocr(working[sym.decl - 1])))
        if _find(working, block, lambda x: _nocr(x).rstrip()):
            raise EditError("Already applied: the inserted lines are already present.", already_applied=True)
        gap = [""] * _gap_above(working, s)
        prev = _nocr(working[s - 1]).strip() if s > 0 else ""
        nxt = _nocr(working[t]).strip() if t < len(working) else ""
        opens = prev.endswith(("{", "(", "[", ":")) or re.search(r"\b(?:do|then)$", prev) is not None
        closes = nxt.startswith(("}", ")", "]")) or re.match(r"end\b", nxt) is not None
        if after:
            pos = t
            block = gap + block + (gap if nxt and not closes else [])
        else:
            pos = s
            block = (gap if prev and not opens else []) + block + gap
        return working[:pos] + _restore_eol(block, [], original) + working[pos:]
    anchor = list(e.search)
    combined = anchor + content if after else content + anchor
    pos, length, repl, warn = _locate(working, anchor, combined, hint=e.hint)
    _guard_reapply(working, pos, length, repl)
    warnings.extend(warn)
    repl = _restore_eol(repl, working[pos:pos + length], original, at_eof=pos + length == len(working))
    return working[:pos] + repl + working[pos + length:]


def _apply_edit(e: Edit, working: Optional[List[str]], original: set, warnings: List[str],
                path: str = ""):
    if e.kind == "delete":
        if working is None:
            raise EditError("Already applied: the file does not exist.", already_applied=True)
        return None
    if e.kind in ("symbol", "insert"):
        if working is None:
            raise EditError("File does not exist. Use create for new files.")
        fn = _apply_symbol if e.kind == "symbol" else _apply_insert
        return fn(e, working, original, warnings, path)
    if e.kind == "full" and e.must_not_exist and working is not None and any(l.strip() for l in working):
        current = "\n".join(_nocr(l) for l in working).rstrip("\n")
        if current == "\n".join(e.replace).rstrip("\n"):
            raise EditError("Already applied: the file exists with this content.", already_applied=True)
        raise EditError("create: the file already exists. Use replace or rewrite to change it.")
    if e.kind == "full" and e.must_exist and working is None:
        warnings.append("rewrite: the file did not exist, so it will be created")
    if e.kind == "full":
        body = _clean_new(list(e.replace), original, warnings)
        _check_new_lines(body, original)
        if working is not None:
            old_meaningful = sum(1 for l in working if l.strip())
            new_meaningful = sum(1 for l in body if l.strip())
            if old_meaningful >= 20 and new_meaningful < 0.5 * old_meaningful:
                warnings.append(f"full-file rewrite shrinks the file from {old_meaningful} to "
                                f"{new_meaningful} non-blank lines — review carefully")
            keep_eol = not working or working[-1] == ""
            body = _restore_eol(body, working, original, at_eof=True)
        else:
            keep_eol = True
        while body and not _nocr(body[-1]):
            body.pop()
        return body + ([""] if keep_eol else [])

    if e.kind == "replace":
        search = list(e.search)
        if not any(s.strip() for s in search):
            if working is not None and any(l.strip() for l in working):
                raise EditError("Empty SEARCH on a file that already has content. To change it, "
                                "SEARCH for the exact lines to replace.")
            body = _clean_new(list(e.replace), original, warnings)
            _check_new_lines(body, original)
            while body and body[-1] == "":
                body.pop()
            return body + [""]
        if working is None:
            raise EditError("File does not exist. To create it, use an empty SEARCH section "
                            "(JSON: op \"create\").")
        pos, length, repl, warn = _locate(working, search, list(e.replace), hint=e.hint)
        _guard_reapply(working, pos, length, repl)
        warnings.extend(warn)
        repl = _clean_new(repl, original, warnings)
        _check_new_lines(repl, original)
        repl = _restore_eol(repl, working[pos:pos + length], original, at_eof=pos + length == len(working))
        return working[:pos] + repl + working[pos + length:]

    # unified diff
    if e.creates and working is not None and any(l.strip() for l in working):
        body = [l for h in e.hunks for l in h.new]
        current = "\n".join(_nocr(l) for l in working).rstrip("\n")
        if current == "\n".join(body).rstrip("\n"):
            raise EditError("Already applied: the file this diff creates already exists with this content.",
                            already_applied=True)
        raise EditError("The diff creates this file, but it already exists with different content.")
    if working is None and not e.creates and not all(not h.old for h in e.hunks):
        raise EditError("File does not exist and the diff does not create it.")
    if working is None:
        body = []
        for h in e.hunks:
            body.extend(h.new)
        body = _clean_new(body, original, warnings)
        _check_new_lines(body, original)
        return body + [""]
    offset = 0
    for h in e.hunks:
        old, new = h.old, h.new
        hint = max(0, h.old_start - 1 + offset)
        if not any(x.strip() for x in old):
            if old:
                hits = _find(working, old, str.rstrip)
                if hint < len(working) and [_nocr(l).rstrip() for l in working[hint:hint + len(old)]] \
                        == [x.rstrip() for x in old]:
                    pos = hint
                elif len(hits) == 1:
                    pos = hits[0]
                else:
                    raise EditError("Hunk context is only blank lines and does not match its line "
                                    "number; cannot place it safely.")
            else:
                pos = max(0, min(h.old_start + offset, len(working)))
                warnings.append(f"pure insertion placed after line {h.old_start} by line number")
            _guard_reapply(working, pos, len(old), new)
            repl = _clean_new(new, original, warnings)
            _check_new_lines(repl, original)
            repl = _restore_eol(repl, working[pos:pos + len(old)], original,
                                at_eof=pos + len(old) == len(working))
            working = working[:pos] + repl + working[pos + len(old):]
            offset += len(repl) - len(old)
            continue
        pos, length, repl, warn = _locate(working, old, new, hint=hint)
        _guard_reapply(working, pos, length, repl)
        warnings.extend(warn)
        repl = _clean_new(repl, original, warnings)
        _check_new_lines(repl, original)
        repl = _restore_eol(repl, working[pos:pos + length], original, at_eof=pos + length == len(working))
        working = working[:pos] + repl + working[pos + length:]
        offset += (pos - hint) + len(repl) - length
    return working


# ------------------------------------------------------------------ output
def _split_keep_nl(text: str) -> List[str]:
    # Not str.splitlines: that also splits on \f, \v, \x1c, \u2028, ... inside lines.
    return re.findall(r"[^\n]*\n|[^\n]+$", text)


def unified_diff(path: str, before: Optional[str], after: Optional[str]) -> str:
    """Diff of the exact bytes that will be written (line endings included)."""
    out = []
    for ln in difflib.unified_diff(_split_keep_nl(before or ""), _split_keep_nl(after or ""),
                                   fromfile="/dev/null" if before is None else f"a/{path}",
                                   tofile="/dev/null" if after is None else f"b/{path}", n=3):
        if ln.endswith("\n"):
            out.append(ln)
        else:
            out.append(ln + "\n\\ No newline at end of file\n")
    return "".join(out)


def diff_stats(diff: str) -> Tuple[int, int]:
    added = sum(1 for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in diff.splitlines() if l.startswith("-") and not l.startswith("---"))
    return added, removed


def build_repair_prompt(*, repo_name: str, task: str, plan: dict, output_mode: str = DEFAULT_OUTPUT_MODE,
                        max_full_lines: int = 600) -> Optional[str]:
    """Paste-back prompt that makes the model redo exactly the edits that failed,
    against the real current text of those files. Answers in JSON are repaired in
    JSON, text blocks in text blocks."""
    failed = [f for f in plan["files"] if f.status == "error"]
    problems = plan["problems"]
    if not failed and not problems:
        return None
    ready = [f.path for f in plan["files"] if f.status == "ok"]
    out = [f'<repair_request repo="{_attr(repo_name)}">', "<context>",
           "I applied your previous answer with an automatic parser. Files under <ready> are applied "
           "as-is: do not repeat their edits. Nothing was written for the files under <failed>, "
           "because at least one of their edits did not apply cleanly.",
           "</context>", ""]
    if task:
        out += ["<original_task>", task, "</original_task>", ""]
    out += ["<ready>", "\n".join(ready) or "(none)", "</ready>", "", "<failed>"]
    n = 0
    for p in problems:
        n += 1
        out += [f'<failed_edit n="{n}" kind="{_attr(p["kind"])}" path="{_attr(p.get("path") or "")}" '
                f'reason="{_attr(p["error"])}">']
        if p.get("search"):
            out += ["<your_search>", p["search"], "</your_search>"]
        out.append("</failed_edit>")
    for f in failed:
        for e in f.edits:
            if e["status"] != "error":
                continue
            n += 1
            out.append(f'<failed_edit n="{n}" kind="{_attr(e["kind"])}" path="{_attr(f.path)}" '
                       f'reason="{_attr(e.get("error", ""))}">')
            if e.get("search"):
                out += ["<your_search>", e["search"], "</your_search>"]
            c = e.get("closest")
            if c:
                out += [f'<closest_current_text lines="{c["start"]}-{c["end"]}" '
                        f'similarity="{c["similarity"]}">', c["text"], "</closest_current_text>"]
            out.append("</failed_edit>")
    out += ["</failed>", ""]

    shown = [f for f in failed if f.before is not None]
    if shown:
        out.append("<current_files>")
        for f in shown:
            text = f.before.replace("\r\n", "\n")
            lines = text.split("\n")
            if len(lines) <= max_full_lines:
                out += [f'<file path="{_attr(f.path)}" fidelity="full">', text.rstrip(), "</file>"]
                continue
            windows = []
            for e in f.edits:
                c = e.get("closest")
                if c:
                    windows.append((max(1, c["start"] - 40), min(len(lines), c["end"] + 40)))
            for s, t in _merge_ranges(windows) or [(1, min(len(lines), 120))]:
                out += [f'<file path="{_attr(f.path)}" fidelity="snippet" lines="{s}-{t}">',
                        "\n".join(lines[s - 1:t]), "</file>"]
        out += ["</current_files>", ""]

    if plan.get("format") == "json" or mode_format(output_mode) == "json":
        mode = "json_changes"
        redo = ("Re-emit ALL changes for every file under <failed> — including changes that were fine — "
                "written against the current file text shown above, as one valid JSON object. Use exact "
                "paths. Prefer replace_symbol or small replace ops over long find text.")
    else:
        mode = "full_files" if output_mode == "full_files" else "cursor_edits"
        redo = ("Re-emit ALL edit blocks for every file under <failed> — including blocks that were fine — "
                "written against the current file text shown above. Use exact paths.")
    out += [f'<output_contract mode="{mode}">', OUTPUT_MODES[mode]["contract"], "", redo,
            "</output_contract>", "</repair_request>"]
    return redact_secrets("\n".join(out) + "\n")[0]


def _merge_ranges(ranges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    merged: List[List[int]] = []
    for s, e in sorted(ranges):
        if merged and s <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def plan_to_changeset(plan: dict) -> dict:
    """The verified result of any answer (JSON, SEARCH/REPLACE, full files or diffs)
    as a minimal, portable `xplorer.changes/1` document: re-appliable by code-xplorer
    or any other tool that speaks the format."""
    triples = [(f.path, f.before, f.after) for f in plan["files"] if f.status == "ok"]
    return cs.to_document(triples, summary=plan.get("summary") or "", plan=plan.get("plan") or [])


def plan_to_json(plan: dict) -> dict:
    """Serializable view of a plan (no file contents)."""
    files = []
    for f in plan["files"]:
        diff = unified_diff(f.path, f.before, f.after) if f.status == "ok" else ""
        added, removed = diff_stats(diff)
        files.append({"path": f.path, "status": f.status, "created": not f.exists,
                      "deleted": f.deleted, "renamedFrom": f.renamed_from, "renamedTo": f.renamed_to,
                      "baseHash": f.base_hash, "diff": diff, "added": added, "removed": removed,
                      "edits": f.edits, "error": f.error,
                      "warnings": sorted(set(f.warnings + [w for e in f.edits
                                                           for w in e.get("warnings", [])]))})
    return {"files": files, "problems": plan["problems"], "needContext": plan["need_context"],
            "nextTask": plan["next_task"], "notes": plan["notes"], "editCount": plan["edit_count"],
            "format": plan.get("format", "text"), "summary": plan.get("summary", ""),
            "plan": plan.get("plan", []), "findings": plan.get("findings", []),
            "changeset": plan_to_changeset(plan)}
