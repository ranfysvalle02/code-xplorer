"""Find functions, classes and sections by name in source text, without parsers.

Used by symbol-addressed edits (`replace_symbol`, `insert` next to a symbol):
`locate(path, text, "Store.get")` returns the exact line span of that symbol,
including its attributes/decorators, plus where its doc comment starts.

How it stays correct without a real parser per language:
* A per-language lexer blanks every string and comment (escapes, raw strings,
  Go backticks, Rust lifetimes vs char literals, C# verbatim, C++ raw strings,
  triple quotes, template literals, heredocs, JS regex literals, nested block
  comments), so braces and keywords inside them never count.
* Brace languages: a declaration is found on the blanked text, its body is the
  first `{` at bracket depth 0 (or it ends at `;` / at the end of an expression
  body), and the body ends at the matching `}`. Only top-level declarations and
  members of type-like containers are symbols, never code inside function bodies.
* `end` languages (Ruby, Elixir, Lua, Julia): the `end` at the declaration's
  indentation. Markdown: a heading through the line before the next heading of
  the same or higher level. Python: the standard library AST.
* Ambiguity is never guessed: the caller gets every candidate, or a line hint
  picks the nearest one.
"""
from __future__ import annotations

import ast
import bisect
import difflib
import posixpath
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


class SymbolError(Exception):
    pass


@dataclass
class Symbol:
    parts: Tuple[str, ...]
    kind: str
    start: int                 # 1-based first line, attributes/decorators included
    decl: int                  # 1-based declaration line
    end: int                   # 1-based last line
    has_body: bool = True
    doc_start: Optional[int] = None   # 1-based first line of the doc comment directly above
    container: bool = False
    sep: str = "."

    @property
    def name(self) -> str:
        return self.parts[-1]

    @property
    def qualname(self) -> str:
        return self.sep.join(self.parts)


# --------------------------------------------------------------- languages
_LANG_BY_EXT = {
    ".py": "python", ".pyi": "python",
    ".c": "c", ".h": "cpp", ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp",
    ".hxx": "cpp", ".ipp": "cpp", ".m": "c", ".mm": "cpp",
    ".cs": "csharp", ".java": "java", ".kt": "kotlin", ".kts": "kotlin", ".scala": "scala", ".sc": "scala",
    ".groovy": "groovy", ".gradle": "groovy", ".go": "go", ".rs": "rust", ".swift": "swift",
    ".php": "php", ".dart": "dart",
    ".js": "js", ".jsx": "js", ".mjs": "js", ".cjs": "js", ".ts": "js", ".tsx": "js", ".mts": "js",
    ".cts": "js",
    ".rb": "ruby", ".rake": "ruby", ".gemspec": "ruby", ".ex": "elixir", ".exs": "elixir",
    ".lua": "lua", ".jl": "julia",
    ".md": "markdown", ".markdown": "markdown", ".mdx": "markdown",
}
_LANG_BY_NAME = {"rakefile": "ruby", "gemfile": "ruby", "guardfile": "ruby", "podfile": "ruby"}

BRACE_LANGS = {"c", "cpp", "csharp", "java", "kotlin", "scala", "groovy", "go", "rust", "swift", "php",
               "dart", "js"}
END_LANGS = {"ruby", "elixir", "lua", "julia"}
SUPPORTED = sorted(BRACE_LANGS | END_LANGS | {"python", "markdown"})

_LANG_LABELS = ("Python, JS/TS, Java, Kotlin, Scala, Groovy, C, C++, C#, Go, Rust, Swift, PHP, Dart, "
                "Ruby, Elixir, Lua, Julia and Markdown")


def language(path: str) -> Optional[str]:
    base = posixpath.basename(path).lower()
    return _LANG_BY_NAME.get(base) or _LANG_BY_EXT.get(posixpath.splitext(base)[1])


# -------------------------------------------------------------------- lexer
_C_LINE = ("//",)
_LEX: Dict[str, dict] = {
    "c": dict(line=_C_LINE, block=True, chars=True, raw_cpp=False, preproc=True),
    "cpp": dict(line=_C_LINE, block=True, chars=True, raw_cpp=True, preproc=True),
    "csharp": dict(line=_C_LINE, block=True, chars=True, verbatim=True, triple=('"""',), preproc=True),
    "java": dict(line=_C_LINE, block=True, chars=True, triple=('"""',)),
    "kotlin": dict(line=_C_LINE, block=True, nest=True, chars=True, triple=('"""',)),
    "scala": dict(line=_C_LINE, block=True, nest=True, chars=True, triple=('"""',)),
    "groovy": dict(line=_C_LINE, block=True, triple=('"""', "'''")),
    "go": dict(line=_C_LINE, block=True, chars=True, backtick=True),
    "rust": dict(line=_C_LINE, block=True, nest=True, chars=True, raw_rust=True),
    "swift": dict(line=_C_LINE, block=True, nest=True, triple=('"""',), no_single=True),
    "php": dict(line=("//", "#"), block=True, heredoc="php"),
    "dart": dict(line=_C_LINE, block=True, nest=True, triple=('"""', "'''")),
    "js": dict(line=_C_LINE, block=True, backtick=True, template=True, regex=True),
    "python": dict(line=("#",), triple=('"""', "'''")),
    "ruby": dict(line=("#",), heredoc="ruby", ruby_begin=True),
    "elixir": dict(line=("#",), triple=('"""', "'''"), chars=False),
    "lua": dict(line=("--",), lua=True),
    "julia": dict(line=("#",), julia_block=True, triple=('"""',), chars=True),
    "markdown": dict(),
}
_REGEX_KEYWORDS = {"return", "typeof", "case", "do", "else", "in", "of", "yield", "await", "void", "delete",
                   "instanceof", "new", "throw"}


def mask(text: str, lang: str) -> str:
    """`text` with every string and comment character replaced by a space
    (newlines kept), so offsets and line numbers are unchanged."""
    spec = _LEX.get(lang, {})
    out = list(text)
    n = len(text)

    def blank(a: int, b: int) -> None:
        for k in range(max(0, a), min(n, b)):
            if out[k] != "\n":
                out[k] = " "

    def line_end(k: int) -> int:
        e = text.find("\n", k)
        return n if e == -1 else e

    i = 0
    prev_sig, last_word = "", ""
    pending_heredocs: List[Tuple[str, bool]] = []
    at_line_start = True
    while i < n:
        c = text[i]
        if c == "\n":
            i += 1
            at_line_start = True
            while pending_heredocs and i < n:  # heredoc bodies start on the next line
                term, squiggly = pending_heredocs.pop(0)
                while i < n:
                    e = line_end(i)
                    body = text[i:e]
                    done = (body.strip() if squiggly else body) == term or (
                        spec.get("heredoc") == "php" and re.match(rf"\s*{re.escape(term)}\b", body))
                    if done:
                        i = e
                        break
                    blank(i, e)
                    i = e + 1
            continue
        if at_line_start:
            at_line_start = False
            if spec.get("preproc") and text[i:line_end(i)].lstrip().startswith("#"):
                e = line_end(i)
                while e < n and text[e - 1:e] == "\\":
                    e = line_end(e + 1)
                blank(i, e)
                i = e
                continue
            if spec.get("ruby_begin") and text.startswith("=begin", i):
                m = re.compile(r"^=end\b.*$", re.M).search(text, i)
                e = m.end() if m else n
                blank(i, e)
                i = e
                continue
        if c in " \t\r":
            i += 1
            continue
        # comments
        if spec.get("block") and text.startswith("/*", i):
            depth, k = 1, i + 2
            while k < n and depth:
                if spec.get("nest") and text.startswith("/*", k):
                    depth, k = depth + 1, k + 2
                elif text.startswith("*/", k):
                    depth, k = depth - 1, k + 2
                else:
                    k += 1
            blank(i, k)
            i = k
            continue
        if spec.get("julia_block") and text.startswith("#=", i):
            depth, k = 1, i + 2
            while k < n and depth:
                if text.startswith("#=", k):
                    depth, k = depth + 1, k + 2
                elif text.startswith("=#", k):
                    depth, k = depth - 1, k + 2
                else:
                    k += 1
            blank(i, k)
            i = k
            continue
        if spec.get("lua") and text.startswith("--", i):
            m = re.match(r"--\[(=*)\[", text[i:i + 64])
            if m:
                close = text.find("]" + m.group(1) + "]", i)
                k = n if close == -1 else close + len(m.group(1)) + 2
            else:
                k = line_end(i)
            blank(i, k)
            i = k
            continue
        line_prefixes = spec.get("line", ())
        if any(text.startswith(p, i) for p in line_prefixes) and not (
                lang == "php" and text.startswith("#[", i)):
            k = line_end(i)
            blank(i, k)
            i = k
            continue
        # strings
        k = _string_end(text, i, spec, lang, prev_sig, last_word)
        if k is not None:
            if k < 0:  # heredoc opener: the body follows on the next lines
                term, squiggly, k = _heredoc_opener(text, i, spec)
                pending_heredocs.append((term, squiggly))
                blank(i, k)
                i = k
                prev_sig = "a"
                continue
            blank(i, k)
            i = k
            prev_sig = "a"
            continue
        if c.isalnum() or c in "_$":
            m = re.match(r"[\w$]+", text[i:i + 128])
            last_word = m.group(0)
            prev_sig = "a"
            i += len(last_word)
            continue
        prev_sig, last_word = c, ""
        i += 1
    return "".join(out)


def _heredoc_opener(text: str, i: int, spec: dict) -> Tuple[str, bool, int]:
    if spec.get("heredoc") == "php":
        m = re.match(r"<<<\s*(['\"]?)([A-Za-z_]\w*)\1", text[i:])
        return m.group(2), True, i + m.end()
    m = re.match(r"<<([~-]?)(['\"`]?)([A-Za-z_]\w*)\2", text[i:])
    return m.group(3), bool(m.group(1)), i + m.end()


def _quoted(text: str, i: int, q: str, multiline: bool, escapes: bool = True) -> int:
    n, k = len(text), i + 1
    while k < n:
        ch = text[k]
        if escapes and ch == "\\":
            k += 2
            continue
        if ch == q:
            return k + 1
        if ch == "\n" and not multiline:
            return k
        k += 1
    return n


def _string_end(text: str, i: int, spec: dict, lang: str, prev_sig: str, last_word: str) -> Optional[int]:
    """End offset of a string literal starting at i, -1 for a heredoc opener, or None."""
    c = text[i]
    n = len(text)
    prev = text[i - 1] if i else ""
    if spec.get("heredoc") == "php" and text.startswith("<<<", i) and re.match(
            r"<<<\s*(['\"]?)[A-Za-z_]\w*\1\s*$", text[i:text.find("\n", i) if "\n" in text[i:] else n]):
        return -1
    if spec.get("heredoc") == "ruby" and text.startswith("<<", i) and prev_sig not in ("a", ")", "]") \
            and re.match(r"<<[~-]?(['\"`]?)[A-Z_][A-Z0-9_]*\1", text[i:i + 64]):
        return -1
    for t in spec.get("triple", ()):
        if text.startswith(t, i):
            close = text.find(t, i + 3)
            while close != -1 and text[close - 1] == "\\" and lang != "csharp":
                close = text.find(t, close + 1)
            return n if close == -1 else close + 3
    if spec.get("raw_rust") and (c in "rb") and not (prev.isalnum() or prev == "_"):
        m = re.match(r"b?r(#*)\"", text[i:i + 64])
        if m:
            close = text.find('"' + m.group(1), i + m.end())
            return n if close == -1 else close + 1 + len(m.group(1))
    if spec.get("raw_cpp") and c in "RuUL8" and not (prev.isalnum() or prev == "_"):
        m = re.match(r"(?:u8|u|U|L)?R\"([^()\\\s]{0,16})\(", text[i:i + 40])
        if m:
            close = text.find(")" + m.group(1) + '"', i + m.end())
            return n if close == -1 else close + len(m.group(1)) + 2
    if spec.get("verbatim") and c in "@$" and re.match(r"(?:\$@|@\$|@)\"", text[i:i + 3]):
        k = text.index('"', i) + 1
        while k < n:
            if text[k] == '"':
                if text[k + 1:k + 2] == '"':
                    k += 2
                    continue
                return k + 1
            k += 1
        return n
    if spec.get("lua") and c == "[" and re.match(r"\[(=*)\[", text[i:i + 64]):
        eq = re.match(r"\[(=*)\[", text[i:i + 64]).group(1)
        close = text.find("]" + eq + "]", i)
        return n if close == -1 else close + len(eq) + 2
    if c == "`" and spec.get("backtick"):
        return _quoted(text, i, "`", True, escapes=bool(spec.get("template")))
    if c == '"':
        return _quoted(text, i, '"', lang in ("php", "ruby", "elixir", "lua", "julia", "dart", "groovy",
                                             "python", "swift"))
    if c == "'":
        if spec.get("no_single"):
            return None
        if spec.get("chars"):
            # A char literal closes within a few characters; otherwise it is a
            # Rust lifetime, a Scala symbol or an apostrophe, not a string.
            if text[i + 1:i + 2] == "\\":
                close = text.find("'", i + 2, i + 14)
                return None if close == -1 else close + 1
            if i + 2 < n and text[i + 2] == "'" and text[i + 1] != "\n":
                return i + 3
            m = re.match(r"'[^'\\\n]{2,4}'", text[i:i + 6])  # multi-byte chars, e.g. '日'
            return i + m.end() if m and lang != "rust" else None
        return _quoted(text, i, "'", lang in ("php", "ruby", "lua", "dart", "groovy", "python"))
    if c == "/" and spec.get("regex") and text[i + 1:i + 2] not in ("/", "*"):
        if prev_sig in ("", "(", ",", "=", ":", "[", "!", "&", "|", "?", "{", "}", ";", "+", "-", "*", "%",
                        "<", ">", "~", "^") or (prev_sig == "a" and last_word in _REGEX_KEYWORDS):
            k, in_class = i + 1, False
            while k < n and text[k] != "\n":
                ch = text[k]
                if ch == "\\":
                    k += 2
                    continue
                if ch == "[":
                    in_class = True
                elif ch == "]":
                    in_class = False
                elif ch == "/" and not in_class:
                    m = re.match(r"[a-z]*", text[k + 1:k + 10])
                    return k + 1 + m.end()
                k += 1
            return None  # not a regex after all (division)
    return None


# ------------------------------------------------------------------ helpers
class _Text:
    def __init__(self, text: str, lang: str):
        self.text = text
        self.lang = lang
        self.code = mask(text, lang)
        self.lines = text.split("\n")
        self.code_lines = self.code.split("\n")
        self.starts = [0]
        for ln in self.lines[:-1]:
            self.starts.append(self.starts[-1] + len(ln) + 1)
        self.match: Dict[int, int] = {}
        self.back: Dict[int, int] = {}
        stacks: Dict[str, List[int]] = {"{": [], "(": [], "[": []}
        pair = {"}": "{", ")": "(", "]": "["}
        for k, ch in enumerate(self.code):
            if ch in stacks:
                stacks[ch].append(k)
            elif ch in pair and stacks[pair[ch]]:
                o = stacks[pair[ch]].pop()
                self.match[o], self.back[k] = k, o
        self.braces = sorted((o, c) for o, c in self.match.items() if self.code[o] == "{")

    def line_of(self, pos: int) -> int:
        """0-based line of an offset."""
        return bisect.bisect_right(self.starts, pos) - 1

    def indent(self, idx: int) -> int:
        ln = self.lines[idx]
        return len(ln) - len(ln.lstrip(" \t"))


def _lead(s: str) -> str:
    return s[: len(s) - len(s.lstrip(" \t"))]


# ---------------------------------------------------------- brace languages
_MODS = (r"(?:(?:public|private|protected|internal|static|final|abstract|sealed|non-sealed|open|data|inner|"
         r"value|export|default|declare|readonly|partial|unsafe|pub(?:\([^)]*\))?|case|implicit|lazy|"
         r"override|const|async|virtual|extern(?:\s+\"[^\"]*\")?|inline|mutable|fileprivate|indirect|"
         r"annotation|transient|synchronized|native|strictfp|tailrec|operator|infix|suspend|external|"
         r"actual|expect|crate|new|required|convenience|dynamic|nonisolated|mutating|nonmutating|explicit|"
         r"constexpr|consteval|friend|noexcept|template\s*<[^>]*>|enum(?=\s+(?:class|struct)\b)|"
         r"companion(?=\s+object\b))\s+)*")
_CONTAINER_KW = {
    "c": "struct|union|enum",
    "cpp": "class|struct|union|enum|namespace",
    "csharp": "class|struct|interface|enum|record|namespace",
    "java": "@interface|class|interface|enum|record",
    "kotlin": "class|interface|object",
    "scala": "class|trait|object|enum",
    "groovy": "class|interface|trait|enum",
    "go": "type",
    "rust": "struct|enum|trait|impl|mod|union",
    "swift": "class|struct|enum|protocol|extension|actor",
    "php": "class|interface|trait|enum|namespace",
    "dart": "class|mixin|extension|enum",
    "js": "class|interface|enum|namespace|module|type",
}
_NOT_CONTAINERS = {"type"}  # TS type aliases / Go named types hold no members
_CONTROL = {"if", "for", "while", "switch", "catch", "return", "new", "else", "do", "try", "synchronized",
            "using", "foreach", "lock", "when", "sizeof", "typeof", "delete", "throw", "await", "yield",
            "case", "with", "until", "unless", "elif", "fixed", "checked", "unchecked", "defer", "go",
            "select", "match", "loop", "guard", "repeat", "assert", "super", "this", "base", "print",
            "echo", "require", "include", "import", "export", "from", "function", "fun", "fn", "func",
            "def", "class", "struct", "interface", "enum", "namespace", "static_assert", "decltype",
            "alignof", "noexcept", "defined", "goto", "in", "of", "is", "as", "and", "or", "not", "then"}
# Words that make "<words> name(" a statement or a call, not a declaration.
_PREFIX_FORBIDDEN = _CONTROL - {"struct", "class", "enum", "interface", "namespace", "union", "const"}
_FUNC_RE = {
    "rust": re.compile(rf"^\s*{_MODS}fn\s+(?P<name>[A-Za-z_]\w*)"),
    "swift": re.compile(rf"^\s*{_MODS}(?:func\s+(?P<name>[^\s(<]+)|(?P<init>init[?!]?|deinit|subscript)"
                        r"(?=\s*[({<]))"),
    "kotlin": re.compile(rf"^\s*{_MODS}fun\s+(?:<[^>]*>\s*)?(?:(?P<recv>[\w.<>?, ]+?)\.)?"
                         r"(?P<name>[A-Za-z_`][\w`]*)\s*\("),
    "scala": re.compile(rf"^\s*{_MODS}def\s+(?P<name>[^\s(\[:=]+)"),
    "groovy": re.compile(rf"^\s*{_MODS}def\s+(?P<name>[A-Za-z_]\w*)\s*\("),
    "php": re.compile(rf"^\s*{_MODS}function\s+&?\s*(?P<name>[A-Za-z_]\w*)\s*\("),
    "js": re.compile(rf"^\s*{_MODS}function\s*\*?\s*(?P<name>[\w$]+)"),
    "go": re.compile(r"^func\s*(?:\(\s*(?:\w+\s+)?\*?\s*(?P<recv>\w+)(?:\[[^\]]*\])?\s*\)\s*)?"
                     r"(?P<name>\w+)\s*[\[(]"),
}
_JS_VAR_FN = re.compile(r"^\s*(?:export\s+)?(?:declare\s+)?(?:const|let|var)\s+(?P<name>[\w$]+)\s*"
                        r"(?::[^=]+)?=\s*(?:async\s+)?(?:function\b|\(|[\w$]+\s*=>|<)")
_JS_MEMBER = re.compile(r"^\s*(?:(?:static|async|get|set|public|private|protected|readonly|override|"
                        r"abstract|declare|accessor)\s+)*\*?\s*(?P<name>#?[\w$]+)\s*\??\s*(?:<[^()=;]*>)?\s*\(")
_JS_MEMBER_ARROW = re.compile(r"^\s*(?:(?:static|public|private|protected|readonly|override)\s+)*"
                              r"(?P<name>#?[\w$]+)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:\(|[\w$]+\s*=>|function\b)")
_GENERIC = re.compile(rf"^\s*{_MODS}(?P<prefix>(?:[\w$<>\[\],.?*&:~]+\s+)*?)"
                      r"(?P<name>operator\s*(?:\(\)|[^\s(]+)|~?[A-Za-z_$][\w$]*(?:\s*::\s*~?[A-Za-z_$][\w$]*)*)"
                      r"\s*(?:<[^()=;]*>)?\s*\(")
_SAME_LINE_ATTRS = re.compile(
    r"^(\s*)((?:(?:@(?!interface\b)[\w.]+(?:\s*\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\))?|#!?\[[^\]]*\]"
    r"|\[[\w.]+(?:\([^\]]*\))?(?:\s*,\s*[\w.]+(?:\([^\]]*\))?)*\]|\[\[[^\]]*\]\])\s+)+)")
_CONTINUE_END = (",", "(", "[", "=", "->", "=>", ":", "|", "&", "+", "-", "*", "/", ".", "?", "\\",
                 "extends", "implements", "throws", "where", "with")
_CONTINUE_START = ("{", ")", "]", ".", ",", ":", "->", "=>", "?", "|", "&", "+", "where", "throws",
                   "extends", "implements", "with", "requires", "override", "const", "noexcept", "=", "async")


def _continues(t: _Text, idx: int, decl_indent: int) -> bool:
    """Does the declaration/expression on line idx continue on the next non-blank line?"""
    cur = t.code_lines[idx].rstrip()
    if cur.endswith(_CONTINUE_END):
        return True
    j = idx + 1
    while j < len(t.lines) and not t.code_lines[j].strip():
        j += 1
    if j >= len(t.lines):
        return False
    nxt = t.code_lines[j].strip()
    return nxt.startswith(_CONTINUE_START) or t.indent(j) > decl_indent


def _header_end(t: _Text, pos: int, decl_idx: int, kind: str, limit: int = 40):
    """Scan a declaration header from pos. Returns (has_body, end_line_idx, body_open or None)."""
    code, lang, n = t.code, t.lang, len(t.code)
    decl_indent = t.indent(decl_idx)
    i, angle, seen_init_colon = pos, 0, False
    while i < n:
        ch = code[i]
        if t.line_of(i) - decl_idx > limit:
            break
        if ch in "([" and i in t.match:
            i = t.match[i] + 1
            continue
        if ch == "<" and i and (code[i - 1].isalnum() or code[i - 1] in "_> ") and lang != "go" \
                and code[i + 1:i + 2] not in ("=", "<"):
            angle += 1
        elif ch == ">" and angle and code[i - 1] not in "-=":
            angle -= 1
        elif not angle:
            if ch == ":" and code[i + 1:i + 2] != ":" and code[i - 1:i] != ":" and lang in ("cpp", "c") \
                    and kind == "function":
                seen_init_colon = True  # constructor member-initializer list follows
            if ch == "{" and i in t.match:
                prev = code[:i].rstrip()[-1:]
                if seen_init_colon and (prev.isalnum() or prev in "_>"):
                    i = t.match[i] + 1  # C++ member initializer `x{1}`
                    continue
                close = t.match[i]
                if lang == "js" and kind == "function":  # `f(): {a: T} { ... }`: return type literal
                    rest = code[close + 1:close + 64].lstrip()
                    after = close + 1 + (len(code[close + 1:close + 64]) - len(rest))
                    if rest.startswith("{") and after in t.match:
                        i, close = after, t.match[after]
                return True, t.line_of(close), i
            if ch == ";":
                return False, t.line_of(i), None
            if ch == "=" and code[i + 1:i + 2] != "=" and code[i - 1:i] not in ("=", "!", "<", ">", "+", "-",
                                                                                "*", "/", "%", "&", "|", "^"):
                j = i + (2 if code[i + 1:i + 2] == ">" else 1)
                while j < n and code[j] in " \t\r\n":
                    j += 1
                if lang in ("c", "cpp") and re.match(r"(?:default|delete|0)\s*;", code[j:j + 16]):
                    return False, t.line_of(code.index(";", j)), None  # `= default;`, `= 0;`
                if j < n and code[j] == "{" and j in t.match:
                    return True, t.line_of(t.match[j]), j
                return True, _expression_end(t, j, decl_indent), None
            if ch == "\n" and not _continues(t, t.line_of(i), decl_indent):
                return False, t.line_of(i), None
        i += 1
    return False, decl_idx, None


def _expression_end(t: _Text, pos: int, decl_indent: int, limit: int = 400) -> int:
    code, n = t.code, len(t.code)
    i, start_line = pos, t.line_of(pos)
    while i < n and t.line_of(i) - start_line < limit:
        ch = code[i]
        if ch in "([{" and i in t.match:
            i = t.match[i] + 1
            continue
        if ch == ";":
            return t.line_of(i)
        if ch == "\n" and not _continues(t, t.line_of(i), decl_indent):
            return t.line_of(i)
        i += 1
    return t.line_of(min(i, n - 1))


def _name_parts(raw: str) -> List[str]:
    return [p for p in re.split(r"\s*(?:::|\.)\s*", raw.strip()) if p]


def _container_name(kw: str, rest: str) -> Optional[List[str]]:
    rest = rest.strip()
    if kw == "impl":
        rest = re.sub(r"^<(?:[^<>]|<[^<>]*>)*>\s*", "", rest)
        m = re.search(r"\bfor\s+(.+)", rest)
        target = (m.group(1) if m else rest)
        target = re.sub(r"^(?:dyn|&|mut|\s)+", "", target)
        m = re.match(r"([\w:]+)", target)
        return [_name_parts(m.group(1))[-1]] if m else None
    if kw in ("namespace", "mod", "module"):
        m = re.match(r"([\w.:]+)", rest)
        if not m or rest[m.end():].lstrip().startswith(";"):
            return None  # file-scoped namespace or module declaration
        return _name_parts(m.group(1))
    if kw == "object" and not re.match(r"[A-Za-z_]", rest):
        return ["Companion"]
    if kw == "extension":
        m = re.match(r"([\w.]+)", rest)
        return [_name_parts(m.group(1))[-1]] if m else None
    m = re.match(r"([A-Za-z_$][\w$]*)", rest)
    return [m.group(1)] if m else None


def _brace_candidates(t: _Text) -> List[dict]:
    lang = t.lang
    cont_re = re.compile(rf"^\s*{_MODS}(?P<kw>{_CONTAINER_KW[lang]})\b(?!\s*[=:(.])\s*(?P<rest>.*)$")
    func_re = _FUNC_RE.get(lang)
    out = []
    for idx, raw_line in enumerate(t.code_lines):
        if not raw_line.strip():
            continue
        line, offset = raw_line, 0
        m = _SAME_LINE_ATTRS.match(line)
        if m and line[m.end():].strip():
            offset = len(m.group(2))
            line = m.group(1) + line[m.end():]
        base = t.starts[idx] + offset
        m = cont_re.match(line)
        if m and lang in ("c", "cpp") and re.match(r"[\w:]+(?:<[^()=;]*>)?[\s*&]+[\w:~]+\s*\(", m.group("rest")):
            m = None  # `struct S make(void)`: a function returning a struct
        if m:
            parts = _container_name(m.group("kw"), m.group("rest"))
            if parts:
                kw = m.group("kw").lstrip("@")
                if lang in ("c", "cpp") and not re.search(r"[{:]|^\s*\w+\s*$", m.group("rest")) \
                        and not _continues(t, idx, t.indent(idx)):
                    continue  # `struct S *p = ...;`, `class Foo;`: uses and forward declarations
                out.append(dict(idx=idx, pos=base + m.start("kw"), after=base + m.end("kw"), parts=parts,
                                kind=kw, container=kw not in _NOT_CONTAINERS, member_only=False,
                                needs_prefix=False))
                continue
        if func_re is not None:
            m = func_re.match(line)
            if m:
                name = m.groupdict().get("name") or m.groupdict().get("init")
                recv = m.groupdict().get("recv")
                parts = ([_name_parts(recv)[-1]] if recv else []) + [name.strip("`")]
                out.append(dict(idx=idx, pos=base + m.start(), after=base + m.end(), parts=parts,
                                kind="function", container=False, member_only=False, needs_prefix=False,
                                qualified=bool(recv)))
                continue
        if lang == "js":
            m = _JS_VAR_FN.match(line)
            if m:
                out.append(dict(idx=idx, pos=base + m.start(), after=base + m.end("name"), parts=[m.group("name")],
                                kind="function", container=False, member_only=False, needs_prefix=False))
                continue
            for rx in (_JS_MEMBER, _JS_MEMBER_ARROW):
                m = rx.match(line)
                if m and m.group("name") not in _CONTROL:
                    out.append(dict(idx=idx, pos=base + m.start(), after=base + m.end("name"),
                                    parts=[m.group("name")], kind="function", container=False,
                                    member_only=True, needs_prefix=False))
                    break
            continue
        if lang in ("c", "cpp", "csharp", "java", "dart", "groovy", "kotlin", "scala", "swift", "php"):
            if lang in ("kotlin", "scala", "swift", "php"):
                continue  # their functions always use a keyword
            m = _GENERIC.match(line)
            if not m:
                continue
            name = re.sub(r"\s+", "", m.group("name"))
            prefix_words = set(re.findall(r"[A-Za-z_]\w*", m.group("prefix") or ""))
            if name in _CONTROL or prefix_words & _PREFIX_FORBIDDEN or name.split("::")[-1] in _CONTROL:
                continue
            parts = name.split("::") if "::" in name and not name.startswith("operator") else [name]
            out.append(dict(idx=idx, pos=base + m.start(), after=base + m.end("name"), parts=parts,
                            kind="function", container=False, member_only=False,
                            needs_prefix=not (m.group("prefix") or "").strip() and len(parts) == 1,
                            qualified=len(parts) > 1))
    return out


def _brace_symbols(t: _Text) -> List[Symbol]:
    cands = sorted(_brace_candidates(t), key=lambda c: c["pos"])
    # Innermost `{` enclosing each candidate, in one pass over the brace list.
    enclosing: List[Optional[int]] = []
    stack: List[Tuple[int, int]] = []
    bi = 0
    for c in cands:
        while bi < len(t.braces) and t.braces[bi][0] < c["pos"]:
            o, cl = t.braces[bi]
            while stack and stack[-1][1] < o:
                stack.pop()
            stack.append((o, cl))
            bi += 1
        while stack and stack[-1][1] < c["pos"]:
            stack.pop()
        enclosing.append(stack[-1][0] if stack else None)

    bodies: Dict[int, Symbol] = {}   # body `{` offset -> accepted container
    transparent = set()
    for o, _ in t.braces:  # `extern "C" { ... }` and similar wrappers don't hide their contents
        head = t.code_lines[t.line_of(o)].strip()
        if re.match(r"^extern\b", head) or head.startswith("{") and t.line_of(o) > 0 and re.match(
                r"^extern\b", t.code_lines[t.line_of(o) - 1].strip()):
            transparent.add(o)

    out: List[Symbol] = []
    for c, enc in zip(cands, enclosing):
        while enc is not None and enc in transparent:
            enc = next((o for o, cl in reversed(t.braces) if o < enc < cl), None)
        parent = bodies.get(enc) if enc is not None else None
        if enc is not None and parent is None:
            continue  # inside a function body or an unknown block
        if c["member_only"] and parent is None:
            continue
        has_body, end_idx, body_open = _header_end(t, c["after"], c["idx"], c["kind"])
        if c["needs_prefix"] and parent is None and not (has_body and t.lang in ("dart", "groovy")):
            continue
        if not has_body and parent is None and t.lang in ("java", "csharp", "dart", "groovy", "js") \
                and not c["container"] and c["kind"] == "function":
            continue  # only declarations inside types may lack a body there
        prefix = list(parent.parts) if parent and not c.get("qualified") else []
        start, doc = _extend_up(t, c["idx"])
        sym = Symbol(parts=tuple(prefix + c["parts"]), kind=c["kind"], start=start + 1, decl=c["idx"] + 1,
                     end=end_idx + 1, has_body=has_body, doc_start=None if doc is None else doc + 1,
                     container=c["container"])
        if c["container"] and body_open is not None:
            bodies[body_open] = sym
        out.append(sym)
    return out


# ----------------------------------------------------- attributes and docs
_COMMENT_START = {
    "python": ("#",), "ruby": ("#",), "elixir": ("#",), "julia": ("#",), "lua": ("--",),
    "php": ("//", "#", "/*", "*"),
}


def comment_starters(lang: str) -> Tuple[str, ...]:
    return _COMMENT_START.get(lang, ("//", "/*", "*"))


def _is_attr(s: str, lang: str, opener: bool = False) -> bool:
    """Is s an attribute/decorator line? `opener`: the first line of a multi-line one."""
    if not s:
        return False
    if opener and lang == "csharp" and s.startswith("["):
        return True
    if lang in ("rust", "php") and s.startswith("#["):
        return True
    if lang == "csharp" and s.startswith("[") and s.endswith("]"):
        return True
    if lang == "cpp" and (s.startswith("template") or s.startswith("[[")):
        return True
    return s.startswith("@") and lang not in ("ruby", "lua", "markdown", "c", "cpp", "csharp", "go", "rust")


def _extend_up(t: _Text, idx: int) -> Tuple[int, Optional[int]]:
    """(first line incl. attributes, first doc-comment line or None), 0-based."""
    lang, start, i = t.lang, idx, idx - 1
    while i >= 0:
        raw = t.lines[i].strip()
        code = t.code_lines[i].strip()
        if code and _is_attr(code, lang):
            start, i = i, i - 1
            continue
        if code and code[-1] in ")]" and not _is_attr(code, lang):
            close = t.starts[i] + t.code_lines[i].rstrip().rfind(code[-1])
            o = t.back.get(close)
            if o is not None and t.line_of(o) < i and _is_attr(t.code_lines[t.line_of(o)].strip(), lang, True):
                start = t.line_of(o)
                i = start - 1
                continue
        if not code and raw and lang == "elixir":
            k = i
            while k >= 0 and not t.code_lines[k].strip():
                k -= 1
            if k >= 0 and t.code_lines[k].strip().startswith("@"):  # @doc """ heredoc
                start, i = k, k - 1
                continue
        break
    doc, j = None, start - 1
    while j >= 0 and t.lines[j].strip() and not t.code_lines[j].strip():
        doc, j = j, j - 1
    if doc is not None and not t.lines[doc].strip().startswith(comment_starters(lang) + ("=begin",)):
        doc = None  # the blank-masked lines above were a string, not a comment
    return start, doc


# ------------------------------------------------------------ end languages
_END_DECL = {
    "ruby": re.compile(r"^(\s*)(?:(?:private|protected|public|module_function)\s+)?(?P<kw>def|class|module)\s+"
                       r"(?P<name>(?:self\.)?[\w:.]+[?!=]?)"),
    "elixir": re.compile(r"^(\s*)(?P<kw>defmodule|defprotocol|defimpl|defmacrop?|defguardp?|defp?|"
                         r"defdelegate)\s+(?P<name>[\w.?!]+)"),
    "lua": re.compile(r"^(\s*)(?:local\s+)?(?:(?P<kw>function)\s+(?P<name>[\w.:]+)\s*\("
                      r"|(?P<name2>[\w.:]+)\s*=\s*function\s*\()"),
    "julia": re.compile(r"^(\s*)(?:(?:mutable|abstract|primitive)\s+)?(?P<kw>function|macro|struct|module|"
                        r"baremodule|type)\s+(?P<name>[\w.!]+)"),
}
_END_CONTAINERS = {"class", "module", "defmodule", "defprotocol", "defimpl", "baremodule", "struct"}


def _end_symbols(t: _Text) -> List[Symbol]:
    rx = _END_DECL[t.lang]
    found = []
    for idx, line in enumerate(t.code_lines):
        m = rx.match(line)
        if not m:
            continue
        kw = m.groupdict().get("kw") or "function"
        raw_name = m.group("name") or m.groupdict().get("name2")
        indent = len(m.group(1).expandtabs())
        rest = line[m.end():]
        kw_pos = t.starts[idx] + (m.start("kw") if m.groupdict().get("kw") else len(m.group(1)))
        end = _end_of_block(t, idx, indent, kw, rest, kw_pos)
        if end is None:
            continue
        parts = [p for p in re.split(r"::|\.|:", raw_name.replace("self.", "")) if p]
        found.append((idx, end, kw, parts))

    out: List[Symbol] = []
    containers: List[Tuple[int, int, Symbol]] = []
    for idx, end, kw, parts in found:
        while containers and containers[-1][1] < idx:
            containers.pop()
        prefix = list(containers[-1][2].parts) if containers else []
        start, doc = _extend_up(t, idx)
        sym = Symbol(parts=tuple(prefix + parts), kind=kw, start=start + 1, decl=idx + 1, end=end + 1,
                     doc_start=None if doc is None else doc + 1, container=kw in _END_CONTAINERS)
        out.append(sym)
        if sym.container and end > idx:
            containers.append((idx, end, sym))
    return out


_BLOCK_OPENERS = {
    # Julia doesn't indent module bodies and Lua/Elixir code isn't always formatted,
    # so their blocks are matched by counting openers against `end`.
    "julia": re.compile(r"\b(?:function|macro|struct|module|baremodule|begin|let|quote|if|for|while|try|do)\b"
                        r"|\b(?:abstract|primitive)\s+type\b"),
    "lua": re.compile(r"\b(?:function|if|do)\b"),
    "elixir": re.compile(r"\bdo\b(?!:)|\bfn\b"),
}
_END_WORD = re.compile(r"\bend\b")


def _end_by_keywords(t: _Text, pos: int) -> Optional[int]:
    opener = _BLOCK_OPENERS[t.lang]
    skip = []  # Julia: `x[end]`, `(x for x in y)` live inside brackets
    if t.lang == "julia":
        skip = sorted((o, c) for o, c in t.match.items() if t.code[o] in "([" and o >= pos)
    starts = [o for o, _ in skip]
    tokens = sorted([(m.start(), 1) for m in opener.finditer(t.code, pos)]
                    + [(m.start(), -1) for m in _END_WORD.finditer(t.code, pos)])
    depth = 0
    for at, delta in tokens:
        k = bisect.bisect_right(starts, at) - 1
        if k >= 0 and skip[k][0] < at < skip[k][1]:
            continue
        if at > 0 and (t.code[at - 1] in "._:@" or t.code[at - 1].isalnum()):
            continue
        depth += delta
        if depth <= 0:
            return t.line_of(at) if delta < 0 else None
    return None


def _end_of_block(t: _Text, idx: int, indent: int, kw: str, rest: str, kw_pos: int = 0) -> Optional[int]:
    lang = t.lang
    if lang == "ruby" and (re.search(r";\s*end\b", rest) or re.search(r"\bend\s*$", rest)
                           or (kw == "def" and re.match(r"[^=]*\)\s*=(?!=)|\s*=(?!=)", rest))):
        return idx
    if lang in ("lua", "julia"):
        return _end_by_keywords(t, kw_pos)
    if lang == "elixir" and not re.search(r"\bdo\s*$", rest):
        if kw in ("defmodule", "defprotocol", "defimpl") and not re.search(r"\bdo\b", rest):
            return None
        end = idx  # `def f(x), do: x` (possibly continued on deeper-indented lines)
        j = idx + 1
        while j < len(t.lines) and t.code_lines[j].strip() and t.indent(j) > indent:
            end, j = j, j + 1
        return end
    if lang == "elixir":
        return _end_by_keywords(t, kw_pos)
    for j in range(idx + 1, len(t.lines)):
        code = t.code_lines[j]
        if not code.strip():
            continue
        ind = len(_lead(code).expandtabs())
        if ind < indent:
            return None
        if ind == indent and re.match(r"\s*end\b", code):
            return j
    return None


# ---------------------------------------------------------------- markdown
def _markdown_symbols(t: _Text) -> List[Symbol]:
    heads = []
    fence = None
    for idx, line in enumerate(t.lines):
        s = line.strip()
        m = re.match(r"(`{3,}|~{3,})", s)
        if m:
            if fence is None:
                fence = m.group(1)
            elif s.startswith(fence) and not s.strip(fence[0]):
                fence = None
            continue
        if fence is not None:
            continue
        m = re.match(r"^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$", line)
        if m and m.group(2):
            heads.append((idx, len(m.group(1)), m.group(2).strip()))
    out = []
    stack: List[Tuple[int, str]] = []
    for k, (idx, level, title) in enumerate(heads):
        nxt = next((h[0] for h in heads[k + 1:] if h[1] <= level), len(t.lines))
        end = nxt - 1
        while end > idx and not t.lines[end].strip():
            end -= 1
        while stack and stack[-1][0] >= level:
            stack.pop()
        parts = tuple([s for _, s in stack] + [title])
        out.append(Symbol(parts=parts, kind=f"h{level}", start=idx + 1, decl=idx + 1, end=end + 1,
                          container=True, sep=" > "))
        stack.append((level, title))
    return out


# ------------------------------------------------------------------ python
def _python_symbols(t: _Text) -> List[Symbol]:
    try:
        tree = ast.parse(t.text)
    except SyntaxError as exc:
        raise SymbolError(f"cannot parse it ({exc.msg}, line {exc.lineno})") from None
    out: List[Symbol] = []

    def walk(body, prefix):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                parts = prefix + (node.name,)
                start = min([d.lineno for d in node.decorator_list] + [node.lineno])
                _, doc = _extend_up(t, start - 1)
                out.append(Symbol(parts=parts, kind="class" if isinstance(node, ast.ClassDef) else "function",
                                  start=start, decl=node.lineno, end=node.end_lineno,
                                  doc_start=None if doc is None else doc + 1,
                                  container=isinstance(node, ast.ClassDef)))
                walk(node.body, parts)
                continue
            for attr in ("body", "orelse", "finalbody"):
                walk(getattr(node, attr, None) or [], prefix)
            for handler in getattr(node, "handlers", None) or []:
                walk(handler.body, prefix)
            for case in getattr(node, "cases", None) or []:
                walk(case.body, prefix)
    walk(tree.body, ())
    return out


# --------------------------------------------------------------------- api
def symbols(path: str, text: str) -> List[Symbol]:
    """Every addressable symbol in a file, in source order."""
    lang = language(path)
    if lang is None:
        raise SymbolError(f"Symbol ops are not available for {path}: supported are {_LANG_LABELS}. "
                          "Use replace, or insert with an anchor.")
    t = _Text(text.replace("\r\n", "\n"), lang)
    if lang == "python":
        try:
            return _python_symbols(t)
        except SymbolError as exc:
            raise SymbolError(f"Cannot find symbols in {path}: {exc}") from None
    if lang == "markdown":
        return _markdown_symbols(t)
    if lang in END_LANGS:
        return _end_symbols(t)
    return _brace_symbols(t)


def split_name(name: str, lang: Optional[str]) -> List[str]:
    name = name.strip().strip("`")
    if lang == "markdown":
        return [p.strip().lstrip("#").strip() for p in name.split(">") if p.strip()]
    name = re.sub(r"\(\s*\)$", "", name)
    seps = r"::|\.|#|->" + (r"|(?<!:):(?!:)" if lang == "lua" else "")
    return [p for p in re.split(rf"\s*(?:{seps})\s*", name) if p]


def locate(path: str, text: str, name: str, hint: Optional[int] = None) -> Symbol:
    """The one symbol `name` refers to. `hint` is a 0-based line that picks the
    nearest of several matches. Raises SymbolError with candidates otherwise."""
    lang = language(path)
    syms = symbols(path, text)
    want = split_name(name, lang)
    if not want:
        raise SymbolError("Empty symbol name.")

    def norm(p: str) -> str:
        return p.lower() if lang == "markdown" else p

    want_n = [norm(p) for p in want]
    full = [s for s in syms if [norm(p) for p in s.parts] == want_n]
    suffix = [s for s in syms if [norm(p) for p in s.parts[-len(want):]] == want_n]
    hits = full or suffix
    if not hits:
        names = sorted({s.qualname for s in syms})
        close = difflib.get_close_matches(name.strip(), names, n=3, cutoff=0.6)
        raise SymbolError(f"Symbol `{name}` not found in {path}."
                          + (f" Did you mean: {', '.join(close)}?" if close else ""))
    if len(hits) > 1 and any(h.has_body for h in hits):
        hits = [h for h in hits if h.has_body]  # a definition beats its prototype
    if len(hits) > 1 and any(h.kind not in ("impl", "extension") for h in hits):
        hits = [h for h in hits if h.kind not in ("impl", "extension")]  # the type, not `impl Type`
    if len(hits) > 1:
        if hint is None:
            where = ", ".join(f"{h.qualname} (line {h.decl})" for h in hits[:6])
            raise SymbolError(f"Symbol `{name}` is ambiguous in {path}: {where}. Add \"line\" or qualify it.")
        hits = sorted(hits, key=lambda h: min(abs(h.decl - 1 - hint), abs(h.start - 1 - hint)))
    return hits[0]


def looks_like_comment(lines: Sequence[str], path: str) -> bool:
    first = next((l.strip() for l in lines if l.strip()), "")
    lang = language(path) or ""
    return bool(first) and first.startswith(comment_starters(lang)) and not (
        lang in ("rust", "php") and first.startswith("#["))
