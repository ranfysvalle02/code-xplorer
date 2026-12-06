"""Focused tests for the context engineer: skeletons, import resolution,
tiered packing under a budget, and the compiled outputs. Deterministic: no LLM,
no database."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from xplorer import parsing  # noqa: E402
from xplorer.context_engineer import ContextEngineer, RepoIndex, detect_intent, est_tokens  # noqa: E402

STORE = '''"""Session store."""
import threading

SESSIONS = {}
_lock = threading.Lock()


class SessionStore:
    """Holds active sessions."""
    max_size: int = 10

    def __init__(self, max_size=10):
        self.max_size = max_size

    def get(self, sid):
        return SESSIONS.get(sid)


def evict_oldest():
    oldest = next(iter(SESSIONS))
    del SESSIONS[oldest]
'''

ROUTES = '''from flask import Flask
from .store import SESSIONS, evict_oldest

app = Flask(__name__)


@app.route("/chat/stream", methods=["POST"])
def chat_stream():
    if len(SESSIONS) > 10:
        evict_oldest()
    return {"error": "Invalid or expired session."}
''' + "\n".join(f"\n\ndef helper_{i}(x):\n    total = 0\n    for n in range(x):\n        total += n * {i}\n"
                f"    return total\n" for i in range(60))

REPO = {
    "pkg/__init__.py": "",
    "pkg/store.py": STORE,
    "pkg/routes.py": ROUTES,
    "tests/test_routes.py": "from pkg.routes import chat_stream\n\n\ndef test_chat_stream():\n    assert chat_stream()\n",
    "README.md": "# Demo\n\nA chat app with sessions.\n",
}


def _engineer():
    return ContextEngineer(RepoIndex(REPO), repo_name="demo")


def test_python_skeleton_keeps_contracts_and_drops_bodies():
    sk = parsing.extract_skeleton("pkg/store.py", STORE)
    assert "class SessionStore:" in sk
    assert "max_size: int = 10" in sk
    assert "def __init__(self, max_size=10):" in sk
    assert "def evict_oldest():" in sk
    assert "del SESSIONS[oldest]" not in sk
    assert "..." in sk


def test_relative_imports_resolve_to_repo_files():
    index = RepoIndex(REPO)
    assert "pkg/store.py" in index.files["pkg/routes.py"].imports
    assert "pkg/routes.py" in index.files["pkg/store.py"].imported_by
    assert "pkg/routes.py" in index.files["tests/test_routes.py"].imports


def test_intent_detection():
    assert detect_intent("Why do I get 'Invalid or expired session'?") == "debug"
    assert detect_intent("Refactor the store into a class") == "refactor"
    assert detect_intent("Add rate limiting to chat") == "implement"
    assert detect_intent("How does eviction work?") == "explain"


def test_mentioned_route_and_symbol_become_primary_with_dependency_and_test():
    result, _ = _engineer().compile("Add rate limiting to /chat/stream in chat_stream",
                                    budget_tokens=24000, use_llm=False)
    by_path = {s["path"]: s for s in result["selections"]}
    routes = by_path["pkg/routes.py"]
    assert routes["role"] == "primary"
    assert any("/chat/stream" in r or "chat_stream" in r for r in routes["reasons"])
    assert by_path["pkg/store.py"]["tier"] in ("full", "snippets", "skeleton")
    assert "tests/test_routes.py" in by_path
    assert result["used_tokens"] <= result["budget"]


def test_tight_budget_demotes_instead_of_dropping_and_stays_in_budget():
    big = _engineer().compile("change chat_stream", budget_tokens=24000, use_llm=False)[0]
    small = _engineer().compile("change chat_stream", budget_tokens=1200, use_llm=False)[0]
    tier = {s["path"]: s["tier"] for s in big["selections"]}
    tier_small = {s["path"]: s["tier"] for s in small["selections"]}
    assert tier["pkg/routes.py"] == "full"
    assert tier_small["pkg/routes.py"] in ("snippets", "skeleton")
    assert small["used_tokens"] <= small["budget"]
    # The focused snippet keeps the decorator and the shared module state.
    assert '@app.route("/chat/stream"' in small["prompt_txt"]
    assert "app = Flask(__name__)" in small["prompt_txt"]


def test_debug_pulls_in_code_that_mutates_state_read_by_hot_code():
    result, _ = _engineer().compile("Why do users get 'Invalid or expired session.'?",
                                    budget_tokens=8000, use_llm=False)
    assert result["intent"] == "debug"
    assert "del SESSIONS[oldest]" in result["prompt_txt"]


def test_pinned_files_are_always_included_in_full():
    result, _ = _engineer().compile("Explain chat_stream", budget_tokens=2000, use_llm=False,
                                    pinned={"README.md": ["__all__"]})
    readme = next(s for s in result["selections"] if s["path"] == "README.md")
    assert readme["tier"] == "full" and readme["role"] == "pinned"


def test_prompt_structure():
    result, _ = _engineer().compile("Add rate limiting to chat_stream", budget_tokens=8000,
                                    use_llm=False)
    prompt = result["prompt_txt"]
    for tag in ("<task", "<repo_map>", "<files>", "<task_reminder", "<instructions>"):
        assert tag in prompt
    # Task appears at the top and again right before the instructions.
    assert prompt.index("<task ") < prompt.index("<files>") < prompt.index("<task_reminder")
    assert result["used_tokens"] == est_tokens(prompt)
    assert "## Why each piece is here" in result["context_md"]


def test_secrets_never_reach_the_pack():
    fake_key = "AKIA" + "ABCDEFGHIJKLMNOP"
    repo = dict(REPO)
    repo[".env"] = "OPENAI_API_KEY=sk-should-never-leak-0123456789\n"
    repo["pkg/config.py"] = f'AWS_KEY = "{fake_key}"\n\n\ndef chat_stream_limit():\n    return 5\n'
    result, _ = ContextEngineer(RepoIndex(repo), repo_name="demo").compile(
        "Configure chat_stream_limit and the .env keys", budget_tokens=8000, use_llm=False)
    assert ".env" not in {s["path"] for s in result["selections"]}
    assert "should-never-leak" not in result["prompt_txt"]
    assert fake_key not in result["prompt_txt"] and fake_key not in result["context_md"]
    assert result["stats"]["secrets_redacted"] >= 1


class _StubLLM:
    """Plays a weak model: wrong intent, a hallucinated gap file."""
    active_fast_llm = "stub"

    def chat(self, messages, model=None, schema=None, think=False):
        import json
        if schema.__name__ == "ContextPlan":
            return json.dumps({"intent": "explain", "keywords": ["session"], "symbols": [],
                               "paths": [], "sub_queries": []})
        return json.dumps({"missing_paths": ["unrelated/notes.py", "pkg/store.py"],
                           "missing_symbols": [], "reason": "needs it"})


def test_llm_cannot_override_explicit_intent_or_add_ungrounded_files():
    repo = dict(REPO)
    repo["unrelated/notes.py"] = "def unrelated_thing():\n    return 42\n"
    eng = ContextEngineer(RepoIndex(repo), registry=_StubLLM(), repo_name="demo")
    result, steps = eng.compile("Fix the bug in chat_stream", budget_tokens=8000, use_llm=True,
                                use_index=False)
    assert result["intent"] == "debug"
    gap = next(s for s in steps if s["stage"] == "gap_check")
    added = {a["path"] for a in gap["detail"]["added"]}
    assert "unrelated/notes.py" not in added  # no score, no import relation: rejected


def test_ts_skeleton_keeps_class_shape():
    ts = ("export class UserService {\n  constructor(private db: Db) {\n    this.x = 1;\n  }\n"
          "  async getUser(id: string): Promise<User> {\n    return this.db.find(id);\n  }\n}\n")
    sk = parsing.extract_skeleton("svc.ts", ts)
    assert "export class UserService {" in sk
    assert "async getUser(id: string): Promise<User> { ... }" in sk
    assert "this.db.find" not in sk


def test_one_line_js_declarations_do_not_swallow_the_next_function():
    js = ('const db = require("./db");\nconst LIMIT = 3;\n\nfunction handleLogin(req) {\n'
          '  return db.find(req.user);\n}\n')
    index = RepoIndex({"server.js": js, "db.js": "module.exports = {};\n"})
    spans = {u.name: (u.start, u.end) for u in index.files["server.js"].units}
    assert spans["db"] == (1, 1) and spans["LIMIT"] == (2, 2)
    assert spans["handleLogin"] == (4, 6)
