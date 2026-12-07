"""Export/import round trip: prompt contract, answer parsing, safe apply/undo.
Deterministic: no LLM, no database."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["MDB_URI"] = ""  # app.py: skip MongoDB, run in stateless mode
os.environ["XPLORER_SCOUT"] = "off"  # never call a real scout from tests

import pytest  # noqa: E402

from xplorer import roundtrip as gb  # noqa: E402

STORE = '''import threading

SESSIONS = {}


class SessionStore:
    def get(self, sid):
        return SESSIONS.get(sid)

    def put(self, sid, value):
        SESSIONS[sid] = value
'''

FILES = {"pkg/store.py": STORE, "README.md": "# Demo\n\nRun it.\n"}


def plan(answer, files=None):
    files = dict(FILES if files is None else files)
    parsed = gb.parse_answer(answer)
    result = gb.plan_answer(parsed, files.get, gb.make_path_resolver(files))
    return result, {f.path: f for f in result["files"]}


def sr(path, search, replace, fence="```"):
    return f"{fence}\n{path}\n<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE\n{fence}\n"


def test_search_replace_blocks_apply_in_order_and_keep_crlf():
    crlf = STORE.replace("\n", "\r\n")
    answer = ("- plan\n" + sr("pkg/store.py", "    def get(self, sid):\n        return SESSIONS.get(sid)",
                              "    def get(self, sid, default=None):\n        return SESSIONS.get(sid, default)")
              + sr("store.py", "    def get(self, sid, default=None):", "    def get(self, sid, default=0):"))
    _, files = plan(answer, {"pkg/store.py": crlf})
    f = files["pkg/store.py"]
    assert f.status == "ok"
    assert "def get(self, sid, default=0):\r\n        return SESSIONS.get(sid, default)\r\n" in f.after
    assert "\n" not in f.after.replace("\r\n", "")


@pytest.mark.parametrize("header", ["**`pkg/store.py`**\n```python\n", "```python:pkg/store.py\n",
                                    "### File: pkg/store.py\n```\n"])
def test_path_can_live_above_or_on_the_fence(header):
    answer = (header + "<<<<<<< SEARCH\nSESSIONS = {}\n=======\nSESSIONS: dict = {}\n"
              ">>>>>>> REPLACE\n```\n")
    _, files = plan(answer)
    assert files["pkg/store.py"].status == "ok"


def test_failed_block_blocks_its_whole_file_but_not_other_files():
    answer = (sr("pkg/store.py", "SESSIONS = {}", "SESSIONS = dict()")
              + sr("pkg/store.py", "def nope():\n    pass", "def yes():\n    pass")
              + sr("README.md", "Run it.", "Run it with `python app.py`."))
    result, files = plan(answer)
    assert files["pkg/store.py"].status == "error" and files["pkg/store.py"].after is None
    assert files["README.md"].status == "ok"
    repair = gb.build_repair_prompt(repo_name="demo", task="t", plan=result)
    assert "def nope():" in repair and "README.md" in repair.split("<ready>\n")[1].split("</ready>")[0]
    assert '<file path="pkg/store.py" fidelity="full">' in repair


def test_ambiguous_search_is_rejected():
    _, files = plan(sr("pkg/dup.py", "x = 1", "x = 2"), {"pkg/dup.py": "x = 1\ny = 0\nx = 1\n"})
    assert files["pkg/dup.py"].status == "error"
    assert "matches 2 places" in files["pkg/dup.py"].edits[0]["error"]


def test_uniformly_mis_indented_search_is_reindented():
    answer = sr("pkg/store.py", "def put(self, sid, value):\n    SESSIONS[sid] = value",
                "def put(self, sid, value):\n    SESSIONS[sid] = value\n    return value")
    _, files = plan(answer)
    assert "        SESSIONS[sid] = value\n        return value\n" in files["pkg/store.py"].after


def test_html_escaped_markers_and_autolinks_are_repaired():
    answer = ("```\nREADME.md\n&lt;&lt;&lt;&lt;&lt;&lt;&lt; SEARCH\nRun it.\n=======\n"
              "Run it: `curl [http://localhost:5001/x](http://localhost:5001/x) &amp;&amp; echo ok`\n"
              "&gt;&gt;&gt;&gt;&gt;&gt;&gt; REPLACE\n```\n")
    result, files = plan(answer)
    assert result["notes"]
    assert "Run it: `curl http://localhost:5001/x && echo ok`" in files["README.md"].after


def test_glued_unified_diff_with_wrong_counts_and_escaped_paste():
    answer = ("Here is the change.Diff--- a/README.md\n+++ b/README.md\n@@ -1,3 +1,99 @@\n # Demo\n\n"
              "+&gt; Requires Python 3.10 &amp; Git.\n+\n Run it.\n")
    _, files = plan(answer)
    assert files["README.md"].after == "# Demo\n\n> Requires Python 3.10 & Git.\n\nRun it.\n"


def test_placeholders_and_redacted_secrets_are_never_written():
    lazy = sr("pkg/store.py", "SESSIONS = {}", "SESSIONS = {}\n# ... existing code ...")
    secret = sr("pkg/store.py", "SESSIONS = {}", f'KEY = "{gb.REDACTED}"')
    assert "placeholder" in plan(lazy)[1]["pkg/store.py"].edits[0]["error"]
    assert "credential" in plan(secret)[1]["pkg/store.py"].edits[0]["error"]


def test_pasting_the_same_answer_twice_is_a_no_op():
    answer = sr("README.md", "Run it.", "Run it.\nTest it.")
    first = plan(answer)[1]["README.md"]
    again = plan(answer, {"README.md": first.after})[1]["README.md"]
    assert again.status == "unchanged"
    assert again.edits[0]["status"] == "already-applied"


@pytest.mark.parametrize("answer", [
    sr("m.py", "import os", "import json\nimport os"),
    sr("m.py", "x = 1", "try:\n    x = 1\nexcept Exception:\n    pass"),
    "--- a/m.py\n+++ b/m.py\n@@ -0,0 +1 @@\n+# header\n",
    "--- /dev/null\n+++ b/n.py\n@@ -0,0 +1,2 @@\n+def f():\n+    return 1\n",
])
def test_reapplying_insertions_never_duplicates_lines(answer):
    files = {"m.py": "import os\nx = 1\n"}
    first = plan(answer, files)[1]
    path = next(iter(first))
    assert first[path].status == "ok"
    again = plan(answer, {**files, path: first[path].after})[1][path]
    assert again.status == "unchanged", again.edits


def test_diff_creating_an_existing_file_is_refused():
    answer = "--- /dev/null\n+++ b/m.py\n@@ -0,0 +1 @@\n+print('new')\n"
    f = plan(answer, {"m.py": "x = 1\n"})[1]["m.py"]
    assert f.status == "error" and "already exists" in f.edits[0]["error"]


def test_zero_context_hunks_account_for_earlier_hunks():
    lines = "".join(f"L{i}\n" for i in range(1, 11))
    answer = "--- a/f.txt\n+++ b/f.txt\n@@ -1,0 +2,2 @@\n+X\n+Y\n@@ -5,0 +8 @@\n+Z\n"
    after = plan(answer, {"f.txt": lines})[1]["f.txt"].after
    assert after.split("\n")[:9] == ["L1", "X", "Y", "L2", "L3", "L4", "L5", "Z", "L6"]


def test_mixed_line_endings_survive_untouched_and_show_in_diff():
    raw = "a\nb\r\nc\nd\ne\n"
    f = plan(sr("f.txt", "e", "E"), {"f.txt": raw})[1]["f.txt"]
    assert f.after == "a\nb\r\nc\nd\nE\n"
    crlf = "a\r\nb\r\nc\r\n"
    g = plan(sr("f.txt", "b", "B\nB2"), {"f.txt": crlf})[1]["f.txt"]
    assert g.after == "a\r\nB\r\nB2\r\nc\r\n"
    assert gb.unified_diff("f.txt", crlf, g.after).count("\r\n") == 5


@pytest.mark.parametrize("raw, answer, expected", [
    ("a\r\nb\r\n", "```\nf.txt\n<<<<<<< FULL FILE\na\n\nb\nc\n>>>>>>> END FILE\n```\n", "a\r\n\r\nb\r\nc\r\n"),
    ("a\r\nb", sr("f.txt", "b", "b\nc"), "a\r\nb\r\nc"),
    ("a\r\nb", "```\nf.txt\n<<<<<<< FULL FILE\na\nb\nc\n>>>>>>> END FILE\n```\n", "a\r\nb\r\nc"),
])
def test_crlf_files_stay_pure_crlf_at_eof(raw, answer, expected):
    assert plan(answer, {"f.txt": raw})[1]["f.txt"].after == expected


def test_reapplying_a_wrap_that_needed_indent_repair_does_not_nest():
    answer = sr("m.py", "foo()", "with lock:\n    foo()")
    first = plan(answer, {"m.py": "def f():\n    foo()\n    bar()\n"})[1]["m.py"]
    assert first.after == "def f():\n    with lock:\n        foo()\n    bar()\n"
    assert plan(answer, {"m.py": first.after})[1]["m.py"].status == "unchanged"


def test_unsafe_paths_never_reach_the_reader():
    seen = []

    def reader(path):
        seen.append(path)
        return None
    answer = "".join(sr(p, "", "x") for p in ("../escape.py", "/etc/passwd", ".env", "a/../../x.py"))
    parsed = gb.parse_answer(answer)
    result = gb.plan_answer(parsed, reader, gb.make_path_resolver(
        FILES, guard=lambda p: "sensitive" if p == ".env" else None))
    assert not seen and len(result["problems"]) == 4


def test_new_files_require_empty_search_and_never_clobber():
    created = plan(sr("pkg/new.py", "", "VALUE = 1"))[1]["pkg/new.py"]
    assert created.status == "ok" and not created.exists and created.after == "VALUE = 1\n"
    clobber = plan(sr("README.md", "", "# Replaced"))[1]["README.md"]
    assert clobber.status == "error"


def test_full_file_blocks_and_follow_up_markers():
    answer = ("note\n```\nREADME.md\n<<<<<<< FULL FILE\n# Demo\n\nRun it twice.\n>>>>>>> END FILE\n```\n"
              "NEED_CONTEXT: @pkg/store.py @SessionStore\nNEXT_TASK: Add TTLs to @SessionStore")
    result, files = plan(answer)
    assert files["README.md"].after == "# Demo\n\nRun it twice.\n"
    assert result["need_context"] == ["pkg/store.py", "SessionStore"]
    assert result["next_task"] == "Add TTLs to @SessionStore"


def test_prompt_contract_ends_with_task_and_redacts_secrets():
    key = "AKIA" + "ABCDEFGHIJKLMNOP"
    prompt, tokens, redacted = gb.build_prompt(
        repo_name="demo", task="Add TTLs", output_mode="cursor_edits",
        explicit_blocks=[{"path": "cfg.py", "kind": "file", "fidelity": "full", "content": f"K='{key}'"}])
    assert key not in prompt and redacted == 1
    assert "<<<<<<< SEARCH" in prompt and "NEED_CONTEXT" in prompt
    assert prompt.rstrip().endswith("</context_pack>")
    assert prompt.index("<output_contract") < prompt.rindex("<task>\nAdd TTLs\n</task>")


# ------------------------------------------------------- JSON changes (v1)
import json  # noqa: E402

from xplorer import changeset as cs  # noqa: E402

DECORATED = '''import functools


class Api:
    @functools.cache
    def get(self, key):
        return key

    def put(self, key, value):
        return value


def helper():
    return 1
'''


def changes(*ops, **extra):
    return json.dumps({"schema": cs.SCHEMA_ID, "summary": "s", "changes": list(ops), **extra})


def test_json_answer_survives_chat_wrapping_and_applies_small_ops():
    body = changes(
        {"op": "replace", "path": "pkg/store.py", "find": "SESSIONS = {}", "replace": "SESSIONS: dict[str, object] = {}"},
        {"op": "insert", "path": "pkg/store.py", "anchor": "import threading", "position": "after",
         "content": "import time"},
        {"op": "create", "path": "pkg/ttl.py", "content": "TTL = 60\n"},
        need_context=["@pkg/cache.py"], next_task="wire TTL")
    # prose around it, a fence, a trailing comma and a raw newline inside a string
    answer = "Here you go:\n```json\n" + body[:-1] + ',}\n```\nDone.'
    answer = answer.replace('"summary": "s"', '"summary": "two\nlines"')
    result, files = plan(answer)
    assert result["format"] == "json" and not result["problems"], result["problems"]
    store = files["pkg/store.py"]
    assert store.status == "ok" and "import threading\nimport time\n" in store.after
    assert "SESSIONS: dict[str, object] = {}" in store.after
    assert files["pkg/ttl.py"].after == "TTL = 60\n" and not files["pkg/ttl.py"].exists
    assert result["need_context"] == ["pkg/cache.py"] and result["next_task"] == "wire TTL"
    again, files2 = plan(answer, {"pkg/store.py": store.after, "pkg/ttl.py": "TTL = 60\n"})
    assert {f.status for f in files2.values()} == {"unchanged"}


def test_replace_symbol_reindents_warns_on_dropped_decorator_and_insert_keeps_spacing():
    answer = changes(
        {"op": "replace_symbol", "path": "api.py", "symbol": "Api.get",
         "content": "def get(self, key, default=None):\n    return key or default\n"},
        {"op": "insert", "path": "api.py", "symbol": "helper", "position": "after",
         "content": "def helper2():\n    return 2"})
    _, files = plan(answer, {"api.py": DECORATED})
    f = files["api.py"]
    assert f.status == "ok", f.edits
    assert "    def get(self, key, default=None):\n        return key or default\n\n    def put" in f.after
    assert "@functools.cache" not in f.after
    assert any("drops decorator" in w for e in f.edits for w in e["warnings"])
    assert f.after.endswith("def helper():\n    return 1\n\n\ndef helper2():\n    return 2\n")
    _, again = plan(answer, {"api.py": f.after})
    assert [e["status"] for e in again["api.py"].edits] == ["already-applied", "already-applied"]


def test_line_hint_disambiguates_and_unknown_symbol_suggests():
    dup = "x = 1\ny = 0\nx = 1\n"
    _, files = plan(changes({"op": "replace", "path": "d.py", "find": "x = 1", "replace": "x = 2", "line": 3}),
                    {"d.py": dup})
    assert files["d.py"].after == "x = 1\ny = 0\nx = 2\n"
    _, files = plan(changes({"op": "replace_symbol", "path": "api.py", "symbol": "Api.gte", "content": "x"}),
                    {"api.py": DECORATED})
    assert "Did you mean: Api.get" in files["api.py"].edits[0]["error"]


def test_drift_warning_and_rename_delete_plan():
    tag = cs.content_tag(STORE)
    answer = changes({"op": "replace", "path": "pkg/store.py", "base": "deadbeef",
                      "find": "SESSIONS = {}", "replace": "SESSIONS = dict()"},
                     {"op": "rename", "path": "pkg/store.py", "to": "pkg/sessions.py"},
                     {"op": "replace", "path": "pkg/sessions.py", "find": "class SessionStore:",
                      "replace": "class Sessions:", "base": tag},
                     {"op": "delete", "path": "README.md"})
    result, files = plan(answer)
    src, dst, readme = files["pkg/store.py"], files["pkg/sessions.py"], files["README.md"]
    assert any("changed since the prompt was exported" in w for w in src.warnings)
    assert src.deleted and src.renamed_to == "pkg/sessions.py"
    assert dst.renamed_from == "pkg/store.py" and dst.before is None
    assert "SESSIONS = dict()" in dst.after and "class Sessions:" in dst.after
    assert readme.deleted
    doc = gb.plan_to_json(result)
    assert {c["op"] for c in doc["changeset"]["changes"]} == {"create", "delete"}


def test_malformed_json_becomes_one_problem_and_a_json_repair_prompt():
    answer = '{"changes": [{"op": "replace", "path": "pkg/store.py", "find": "a" "replace": "b"}]}'
    result, _ = plan(answer)
    assert result["format"] == "json" and len(result["problems"]) == 1
    assert "not valid JSON" in result["problems"][0]["error"]
    repair = gb.build_repair_prompt(repo_name="demo", task="t", plan=result)
    assert cs.SCHEMA_ID in repair and "<<<<<<< SEARCH" not in repair


@pytest.mark.parametrize("before,after", [
    (STORE, STORE.replace("SESSIONS = {}", "SESSIONS = {}\nLOCK = threading.Lock()")
     .replace("return SESSIONS.get(sid)", "return SESSIONS.get(sid, None)")),
    ("a\nb\na\nb\nc\n", "a\nb\na\nB\nc\n"),  # repeated context needs widening or a line hint
    ("x\r\ny\r\nz\r\n", "x\r\nY\r\nz\r\nw\r\n"),
])
def test_minimal_changes_replay_to_the_exact_result(before, after):
    doc = cs.to_document([("f.py", before, after)])
    assert all(c["op"] == "replace" for c in doc["changes"])
    _, files = plan(json.dumps(doc), {"f.py": before})
    assert files["f.py"].after == after


def test_text_answers_still_parse_when_they_mention_changes():
    answer = 'Summary of "changes": see below.\n' + sr("README.md", "Run it.", "Run it now.")
    result, files = plan(answer)
    assert result["format"] == "text" and files["README.md"].status == "ok"


# One tricky case per language: braces/keywords inside strings, raw strings,
# lifetimes, regex literals, prototypes, overloads, unindented `end` blocks.
GO = '''package mux

const tmpl = `func fake() { {{ }`

// ServeHTTP dispatches.
func (r *Router) ServeHTTP(w http.ResponseWriter, req *http.Request) {
	if req.Method == "{" {
		r.handle('}')
	}
}

func Map[T any](xs []T) []T {
	return xs
}
'''
JAVA = '''public class Api {
    public int add(int a) { return a; }

    public int add(int a, int b) {
        return a + b;
    }
}
'''
RUST = '''pub struct Store<'a> {
    name: &'a str,
}

impl<'a> Store<'a> {
    pub fn get(&self, k: char) -> Option<&'a str> {
        let s = r#"fn evil() { "#;
        if k == '{' { return None; }
        Some(self.name)
    }
}
'''
TS = '''const RE = /[{]/g;

@Component({
  selector: "app",
})
export class Api<T> {
  async get(key: string): Promise<T> {
    return fetch(`/x/${key}}`);
  }

  static create(): Api<any> { return new Api(); }
}
'''
CPP = '''namespace ns {
class Foo : public Bar {
public:
    Foo(int x) : x_{x} {}
    int get() const;
};

int Foo::get() const {
    auto s = R"raw(}{)raw";
    return x_;
}
}  // namespace ns
'''
RUBY = '''module Shop
  class Cart
    def add(item)
      @items.each do |i|
        puts "end"
      end
    end

    def total = @items.sum
  end
end
'''
JULIA = '''module Geo

function norm(xs)
    return xs[end]
end

end
'''
MARKDOWN = '''# Title

## Install

```bash
# not a heading
```

## Usage

Use it.
'''


@pytest.mark.parametrize("path,source,symbol,content,line,must,kept", [
    ("mux.go", GO, "Router.ServeHTTP",
     "func (r *Router) ServeHTTP(w http.ResponseWriter, req *http.Request) {\n\tr.serve(w, req)\n}",
     None, "\tr.serve(w, req)\n}\n\nfunc Map", ["const tmpl = `func fake() { {{ }`", "// ServeHTTP dispatches."]),
    ("Api.java", JAVA, "Api.add", "public int add(int a, int b) {\n    return Math.addExact(a, b);\n}",
     4, "    public int add(int a, int b) {\n        return Math.addExact(a, b);\n    }\n}",
     ["public int add(int a) { return a; }"]),
    ("store.rs", RUST, "Store.get", "pub fn get(&self) -> &'a str {\n    self.name\n}",
     None, "    pub fn get(&self) -> &'a str {\n        self.name\n    }\n}\n", ["pub struct Store<'a> {"]),
    ("api.ts", TS, "Api.get", "async get(key: string): Promise<T> {\n  return this.cache[key];\n}",
     None, "  async get(key: string): Promise<T> {\n    return this.cache[key];\n  }\n\n  static create()",
     ["const RE = /[{]/g;", '@Component({\n  selector: "app",\n})']),
    ("foo.cpp", CPP, "Foo::get", "int Foo::get() const {\n    return x_ + 1;\n}",
     None, "int Foo::get() const {\n    return x_ + 1;\n}\n}  // namespace ns", ["    int get() const;"]),
    ("cart.rb", RUBY, "Cart.add", "def add(item)\n  @items << item\nend",
     None, "    def add(item)\n      @items << item\n    end\n\n    def total", ["  end\nend\n"]),
    ("geo.jl", JULIA, "norm", "function norm(xs)\n    return first(xs)\nend",
     None, "    return first(xs)\nend\n\nend\n", ["module Geo"]),
    ("README.md", MARKDOWN, "Title > Install", "## Install\n\nRun `make`.",
     None, "## Install\n\nRun `make`.\n\n## Usage", ["# Title", "Use it."]),
])
def test_replace_symbol_across_languages(path, source, symbol, content, line, must, kept):
    op = {"op": "replace_symbol", "path": path, "symbol": symbol, "content": content}
    if line:
        op["line"] = line
    _, files = plan(changes(op), {path: source})
    f = files[path]
    assert f.status == "ok", f.edits
    assert must in f.after
    for k in kept:
        assert k in f.after


def test_symbol_doc_comments_attributes_insert_and_unsupported_files():
    cs_src = ('namespace App {\n    public class Store {\n        /// <summary>Old.</summary>\n'
              '        [HttpGet("{id}")]\n        public string Get(int id) {\n            return "}";\n'
              '        }\n    }\n}\n')
    answer = changes(
        {"op": "replace_symbol", "path": "Store.cs", "symbol": "Store.Get",
         "content": "/// <summary>New.</summary>\npublic string Get(int id) => id.ToString();"},
        {"op": "insert", "path": "Store.cs", "symbol": "Store.Get", "position": "before",
         "content": "public int Count() => 0;"})
    _, files = plan(answer, {"Store.cs": cs_src})
    f = files["Store.cs"]
    assert f.status == "ok", f.edits
    assert "Old." not in f.after and '[HttpGet("{id}")]' not in f.after
    assert "    public class Store {\n        public int Count() => 0;\n\n        /// <summary>New.</summary>\n" \
           "        public string Get(int id) => id.ToString();\n    }" in f.after
    assert any("drops decorator(s)/attribute(s)" in w for e in f.edits for w in e["warnings"])

    _, files = plan(changes({"op": "replace_symbol", "path": "cfg.yaml", "symbol": "x", "content": "x: 1"}),
                    {"cfg.yaml": "x: 0\n"})
    assert "use replace" in files["cfg.yaml"].edits[0]["error"].lower()


# ------------------------------------------------------------ Flask routes
@pytest.fixture(scope="module")
def app_module():
    import app as app_module
    return app_module


@pytest.fixture
def repo(tmp_path, app_module):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "store.py").write_text(STORE)
    (tmp_path / "README.md").write_text(FILES["README.md"])
    sid, session = app_module.sessions.create()
    session.update({"local_path": str(tmp_path), "display_name": "demo", "codebase_id": "test"})
    app_module.scan_directory(str(tmp_path), sid)
    return app_module.app.test_client(), sid, tmp_path


def test_compile_includes_auto_context_without_duplicating_pinned_files(repo):
    client, sid, _ = repo
    res = client.post("/export/compile", json={
        "sessionId": sid, "task": "Add TTLs to SessionStore in @README.md", "useIndex": "false",
        "budget": 20000})
    data = res.get_json()
    assert res.status_code == 200, data
    prompt = data["prompt"]
    assert prompt.count('path="README.md"') == 1
    assert '<file path="pkg/store.py"' in prompt
    assert "result" not in data["engineerMeta"] and data["engineerMeta"]["selections"]
    bad = client.post("/export/compile", json={"sessionId": sid, "task": "x", "outputMode": "yolo"})
    assert bad.status_code == 400


def test_preview_apply_undo_round_trip(repo, app_module):
    client, sid, root = repo
    answer = sr("README.md", "Run it.", "Run it with `python app.py`.") + sr("pkg/new.py", "", "X = 1")
    preview = client.post("/import/preview", json={"sessionId": sid, "answer": answer}).get_json()
    assert preview["canApply"] and not preview["repairPrompt"]
    hashes = {f["path"]: f["baseHash"] for f in preview["files"]}

    assert client.post("/import/apply", data="{}", content_type="text/plain").status_code == 415
    cross = client.post("/import/apply", headers={"Origin": "http://evil.test"},
                        json={"sessionId": sid, "answer": answer, "paths": list(hashes),
                              "baseHashes": hashes})
    assert cross.status_code == 403

    res = client.post("/import/apply", json={
        "sessionId": sid, "answer": answer, "paths": list(hashes), "baseHashes": hashes})
    assert res.status_code == 200, res.get_json()
    assert (root / "README.md").read_text().endswith("Run it with `python app.py`.\n")
    assert (root / "pkg" / "new.py").read_text() == "X = 1\n"
    scanned = app_module.sessions.get(sid)["scanned_files_data"]
    assert "pkg/new.py" in scanned and "python app.py" in scanned["README.md"]["content"]

    stale = client.post("/import/apply", json={
        "sessionId": sid, "answer": answer, "paths": ["README.md"], "baseHashes": hashes})
    assert stale.status_code == 409

    undo = client.post("/import/undo", json={"sessionId": sid})
    assert undo.status_code == 200, undo.get_json()
    assert (root / "README.md").read_text() == FILES["README.md"]
    assert not (root / "pkg" / "new.py").exists()


def test_json_rename_and_delete_apply_together_and_undo(repo):
    client, sid, root = repo
    answer = changes({"op": "rename", "path": "pkg/store.py", "to": "pkg/sessions.py"},
                     {"op": "delete", "path": "README.md"})
    preview = client.post("/import/preview", json={"sessionId": sid, "answer": answer}).get_json()
    assert preview["format"] == "json" and preview["changeset"]["schema"] == cs.SCHEMA_ID
    hashes = {f["path"]: f["baseHash"] for f in preview["files"]}
    half = client.post("/import/apply", json={"sessionId": sid, "answer": answer,
                                              "paths": ["pkg/store.py"], "baseHashes": hashes})
    assert half.status_code == 400 and "rename" in half.get_json()["error"]

    res = client.post("/import/apply", json={"sessionId": sid, "answer": answer, "paths": list(hashes),
                                             "baseHashes": hashes})
    assert res.status_code == 200, res.get_json()
    assert not (root / "pkg" / "store.py").exists() and not (root / "README.md").exists()
    assert (root / "pkg" / "sessions.py").read_text() == STORE
    assert {a["path"] for a in res.get_json()["applied"] if a["deleted"]} == {"pkg/store.py", "README.md"}

    undo = client.post("/import/undo", json={"sessionId": sid})
    assert undo.status_code == 200, undo.get_json()
    assert (root / "pkg" / "store.py").read_text() == STORE
    assert (root / "README.md").read_text() == FILES["README.md"]
    assert not (root / "pkg" / "sessions.py").exists()


def test_legacy_routes_and_schema_endpoint(repo):
    client, sid, _ = repo
    legacy = client.post("/gemini/compile", json={"sessionId": sid, "task": "x", "useIndex": "false",
                                                  "autoExpand": "false"}).get_json()
    assert legacy["geminiPrompt"] == legacy["prompt"] and legacy["responseFormat"] == "json"
    assert cs.SCHEMA_ID in legacy["prompt"]
    preview = client.post("/gemini/answer/preview", json={"sessionId": sid, "answer": sr(
        "README.md", "Run it.", "Run it now.")})
    assert preview.status_code == 200
    schema = client.get("/changes/schema").get_json()
    assert schema["jsonSchema"]["properties"]["changes"]["items"]["properties"]["op"]["enum"] == list(cs.OPS)
    assert schema["modes"]["json_changes"]["format"] == "json"


def test_undo_refuses_when_file_changed_after_apply(repo):
    client, sid, root = repo
    answer = sr("README.md", "Run it.", "Run it now.")
    preview = client.post("/import/preview", json={"sessionId": sid, "answer": answer}).get_json()
    client.post("/import/apply", json={"sessionId": sid, "answer": answer, "paths": ["README.md"],
                                              "baseHashes": {"README.md": preview["files"][0]["baseHash"]}})
    (root / "README.md").write_text("hand edited\n")
    assert client.post("/import/undo", json={"sessionId": sid}).status_code == 409
    assert (root / "README.md").read_text() == "hand edited\n"


def test_apply_reports_incomplete_rollback(repo, app_module, monkeypatch):
    client, sid, root = repo
    answer = sr("README.md", "Run it.", "Run it now.") + sr("pkg/new.py", "", "X = 1")
    preview = client.post("/import/preview", json={"sessionId": sid, "answer": answer}).get_json()
    hashes = {f["path"]: f["baseHash"] for f in preview["files"]}
    original_write = app_module._atomic_write
    calls = []

    def failing_write(target, text):
        calls.append(target)
        if len(calls) > 1:
            raise OSError("disk failure")
        original_write(target, text)

    monkeypatch.setattr(app_module, "_atomic_write", failing_write)
    res = client.post("/import/apply", json={
        "sessionId": sid, "answer": answer, "paths": ["README.md", "pkg/new.py"],
        "baseHashes": hashes,
    })
    assert res.status_code == 500
    assert res.get_json()["rollbackFailed"] == ["README.md"]
    assert "rescan" in res.get_json()["error"].lower()
    assert (root / "README.md").read_text().endswith("Run it now.\n")


def test_undo_failure_restores_applied_state_and_can_be_retried(repo, app_module, monkeypatch):
    client, sid, root = repo
    answer = sr("README.md", "Run it.", "Run it now.") + sr("pkg/new.py", "", "X = 1")
    preview = client.post("/import/preview", json={"sessionId": sid, "answer": answer}).get_json()
    hashes = {f["path"]: f["baseHash"] for f in preview["files"]}
    applied = client.post("/import/apply", json={
        "sessionId": sid, "answer": answer, "paths": ["pkg/new.py", "README.md"], "baseHashes": hashes,
    })
    assert applied.status_code == 200
    original_write = app_module._atomic_write
    calls = []

    def fail_once(target, text):
        calls.append(target)
        if len(calls) == 1:
            raise OSError("disk failure")
        original_write(target, text)

    monkeypatch.setattr(app_module, "_atomic_write", fail_once)
    failed = client.post("/import/undo", json={"sessionId": sid})
    assert failed.status_code == 500
    assert (root / "pkg" / "new.py").read_text() == "X = 1\n"
    assert (root / "README.md").read_text().endswith("Run it now.\n")
    assert client.post("/import/undo", json={"sessionId": sid}).status_code == 200
    assert not (root / "pkg" / "new.py").exists()
    assert (root / "README.md").read_text() == FILES["README.md"]


def test_undo_reports_incomplete_restoration(repo, app_module, monkeypatch):
    client, sid, root = repo
    answer = sr("README.md", "Run it.", "Run it now.") + sr("pkg/new.py", "", "X = 1")
    preview = client.post("/import/preview", json={"sessionId": sid, "answer": answer}).get_json()
    hashes = {f["path"]: f["baseHash"] for f in preview["files"]}
    applied = client.post("/import/apply", json={
        "sessionId": sid, "answer": answer, "paths": ["pkg/new.py", "README.md"], "baseHashes": hashes,
    })
    assert applied.status_code == 200

    def fail_write(target, text):
        raise OSError("disk failure")

    monkeypatch.setattr(app_module, "_atomic_write", fail_write)
    failed = client.post("/import/undo", json={"sessionId": sid})
    assert failed.status_code == 500
    assert failed.get_json()["rollbackFailed"] == ["pkg/new.py"]
    assert "rescan" in failed.get_json()["error"].lower()
    assert not (root / "pkg" / "new.py").exists()


def test_raised_index_worker_is_retried_and_not_marked_clean(repo, app_module, monkeypatch):
    from types import SimpleNamespace

    _, sid, _ = repo
    em = SimpleNamespace(provider="other", label="test", id="test")
    monkeypatch.setattr(app_module, "code_collection", object())
    monkeypatch.setattr(app_module.registry, "active_embedding", lambda: em)
    monkeypatch.setattr(app_module.registry, "embedding_available", lambda _: True)
    monkeypatch.setattr(app_module, "ensure_active_vector_index", lambda _: None)
    monkeypatch.setattr(app_module, "_collect_snippets", lambda *args: [{"item_name": "test"}])

    def fail_worker(_):
        raise RuntimeError("unexpected worker failure")

    monkeypatch.setattr(app_module, "_index_one_snippet", fail_worker)
    assert not app_module.process_and_index_snippets({"a.py": {}}, sid, "test")
    status = app_module.sessions.get(sid)["indexing_status"]
    assert status["running"] is False
    assert "Error during indexing" in status["message"]


def test_symlinked_directory_cannot_escape_the_repo(repo, tmp_path_factory):
    client, sid, root = repo
    outside = tmp_path_factory.mktemp("outside")
    (root / "link").symlink_to(outside, target_is_directory=True)
    answer = sr("link/pwned.py", "", "X = 1")
    preview = client.post("/import/preview", json={"sessionId": sid, "answer": answer}).get_json()
    assert preview["files"][0]["status"] == "error"
    assert "outside the repository" in preview["files"][0]["error"]
    assert not (outside / "pwned.py").exists()


@pytest.mark.parametrize("path", [".GIT/config", "Node_Modules/x.js", "node_moduleſ/x.js", "docs/config"])
def test_git_and_tooling_dirs_are_protected_regardless_of_case_or_symlinks(repo, path):
    client, sid, root = repo
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]\n")
    (root / "docs").symlink_to(root / ".git", target_is_directory=True)
    answer = sr(path, "[core]", "[core]\n\tfsmonitor = touch /tmp/pwned")
    preview = client.post("/import/preview", json={"sessionId": sid, "answer": answer}).get_json()
    assert not any(f["status"] == "ok" for f in preview["files"]), preview
    assert (root / ".git" / "config").read_text() == "[core]\n"
