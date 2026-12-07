"""Scout (Wayfinder) bridge: config gating, result parsing, key hygiene, repo
policy, and how chat / context engineering consume scout ranges.
Deterministic: no scout binary, no network, no LLM."""
import io
import json
import os
import subprocess
import sys
import urllib.error

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest  # noqa: E402

from xplorer import scout_bridge as sb  # noqa: E402
from xplorer.agent import ChatAgent  # noqa: E402
from xplorer.context_engineer import ContextEngineer, RepoIndex  # noqa: E402

KEY = "sk-scout-" + "x" * 24

# Synthetic partial response: unverified candidates must still be usable.
SAMPLE = {
    "schema_version": "1.0",
    "results": [
        {"path": "mux.go", "start_line": 3, "end_line": 6, "why": "index match for the brief (report fusion)",
         "source": "semantic", "stale": False, "score": 2.38, "verified": False},
        {"path": "mux.go", "start_line": 3, "end_line": 6, "why": "duplicate", "source": "semantic"},
        {"path": "../etc/passwd", "start_line": 1, "end_line": 2, "why": "unsafe", "source": "grep"},
        {"path": "route.go", "start_line": 1, "end_line": 2, "why": "405 handler", "source": "read",
         "verified": True},
    ],
    "summary": "The explorer did not finish; these are the best candidates found so far.",
    "gaps": ["budget exhausted (seconds) before the explorer reported"],
    "index": {"state": "ready", "coverage": 1.0},
    "usage": {"turns": 1, "tool_calls": {"glob": 1}, "model_tokens": {"in": 1000, "out": 100},
              "wall_ms": 120000, "cost_usd": None},
    "budget_exhausted": True,
}

FILES = {
    "mux.go": {"content": "package mux\n\nfunc (r *Router) ServeHTTP() {\n\t// 405\n\treturn\n}\n"},
    "route.go": {"content": "package mux\nvar ErrMethodMismatch = 1\n"},
}


def config(tmp_path, **env):
    fake = tmp_path / "scout"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    base = {"SCOUT_KEY": KEY, "SCOUT_GATEWAY_URL": "https://gateway.invalid", "SCOUT_BIN": str(fake)}
    base.update(env)
    return sb.load_scout_config({k: v for k, v in base.items() if v is not None})


def test_config_is_off_until_key_gateway_and_binary_exist(tmp_path):
    assert config(tmp_path).enabled
    assert "SCOUT_KEY" in config(tmp_path, SCOUT_KEY=None).disabled_reason
    assert "SCOUT_GATEWAY_URL" in config(tmp_path, SCOUT_GATEWAY_URL=None).disabled_reason
    assert "binary" in config(tmp_path, SCOUT_BIN=str(tmp_path / "missing")).disabled_reason
    assert "XPLORER_SCOUT" in config(tmp_path, XPLORER_SCOUT="off").disabled_reason
    assert KEY not in repr(config(tmp_path))


def test_parse_explore_keeps_partial_results_and_drops_unsafe_or_duplicate_ranges():
    res = sb.parse_explore(SAMPLE)
    assert [(h.path, h.start, h.end, h.verified) for h in res.hits] == [
        ("mux.go", 3, 6, False), ("route.go", 1, 2, True)]
    assert res.budget_exhausted and res.wall_ms == 120000 and res.index_state == "ready"
    chat = sb.hits_to_chat(res.hits, FILES)
    assert chat[0]["item_name"] == "L3-6" and "ServeHTTP" in chat[0]["code"]
    assert chat[0]["llm_analysis"]["summary"].endswith("(unverified)")


def test_client_passes_key_only_via_minimal_env_and_scrubs_it_from_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("VOYAGE_API_KEY", "voyage-secret")
    calls = []

    def runner(argv, **kw):
        calls.append((argv, kw))
        body = {"schema_version": "1.0", "error": {"code": "UNAUTHENTICATED", "retryable": False,
                                                    "message": f"bad key {KEY}"}}
        return subprocess.CompletedProcess(argv, 3, stdout=json.dumps(body) + "\n", stderr="")

    client = sb.ScoutClient(config(tmp_path), runner=runner)
    with pytest.raises(sb.ScoutError) as exc:
        client.status(str(tmp_path))
    assert exc.value.code == "UNAUTHENTICATED" and KEY not in str(exc.value)
    argv, kw = calls[0]
    assert KEY not in " ".join(argv)
    assert kw["env"]["SCOUT_KEY"] == KEY and "VOYAGE_API_KEY" not in kw["env"]
    assert kw["env"]["SCOUT_REPORT_FUSION"] == "rrf" and kw["env"]["SCOUT_REPORT_RERANK"] == "band"


def test_session_scout_maps_checkout_paths_to_the_scanned_subfolder(tmp_path):
    def runner(argv, **kw):
        doc = {"results": [{"path": "web/src/api.ts", "start_line": 1, "end_line": 1},
                           {"path": "cmd/main.go", "start_line": 1, "end_line": 1}]}
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(doc), stderr="")

    scout = sb.SessionScout(sb.ScoutClient(config(tmp_path), runner=runner), str(tmp_path),
                            {"src/api.ts": {"content": "export const x = 1\n"}}, prefix="web")
    res = scout.explore("where is x")
    assert [h.path for h in res.hits] == ["src/api.ts"]


def test_policy_allows_only_verified_public_github_checkouts(tmp_path):
    (tmp_path / ".git").mkdir()
    cfg = config(tmp_path)
    sb._public_cache.clear()

    def public(req, timeout):
        return io.BytesIO(json.dumps({"private": False, "visibility": "public"}).encode())

    def private(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    assert sb.check_policy(cfg, str(tmp_path), "https://github.com/gorilla/mux.git", opener=public)[0]
    allowed, why = sb.check_policy(cfg, str(tmp_path), "git@github.com:acme/secret.git", opener=private)
    assert not allowed and "private" in why
    allowed, why = sb.check_policy(cfg, str(tmp_path), "https://gitlab.com/a/b", opener=public)
    assert not allowed and "SCOUT_REPO_POLICY=any" in why
    assert sb.check_policy(config(tmp_path, SCOUT_REPO_POLICY="any"), str(tmp_path))[0]
    assert not sb.check_policy(cfg, str(tmp_path / "nope"))[0]


def test_adopt_checkout_stages_move_before_replacing_cached_checkout(tmp_path, monkeypatch):
    cache = tmp_path / "cache"

    def clone(text):
        d = tmp_path / f"clone-{text}"
        (d / ".git").mkdir(parents=True)
        (d / "README.md").write_text(text)
        return str(d)

    target = sb.adopt_checkout(clone("v1"), str(cache), "gorilla/mux")
    assert target == str(cache / "gorilla__mux") and (cache / "gorilla__mux" / "README.md").read_text() == "v1"

    real_move = sb.shutil.move

    def slow_move(src, dst):  # the slow copy must happen while the old checkout is still live
        assert (cache / "gorilla__mux" / "README.md").read_text() == "v1"
        return real_move(src, dst)

    monkeypatch.setattr(sb.shutil, "move", slow_move)
    src = clone("v2")
    assert sb.adopt_checkout(src, str(cache), "gorilla/mux") == target
    assert (cache / "gorilla__mux" / "README.md").read_text() == "v2"
    assert not os.path.exists(src) and sorted(os.listdir(cache)) == ["gorilla__mux"]


class FakeScout:
    def __init__(self, result=None, error=None):
        self.result, self.error, self.briefs = result, error, []

    def explore(self, brief, max_results=None):
        self.briefs.append(brief)
        if self.error:
            raise self.error
        return self.result

    def chat_hits(self, result):
        return sb.hits_to_chat(result.hits, FILES)


class FakeRegistry:
    active_llm = active_fast_llm = "fake"

    def __init__(self):
        self.searched = 0

    def active_embedding(self):
        return object()

    def embed(self, texts, em, kind):
        self.searched += 1
        raise RuntimeError("no embeddings in tests")

    def chat(self, messages, **kw):
        if "## CODEBASE CONTEXT" in messages[0]["content"]:
            assert "ServeHTTP" in messages[0]["content"]
            return "See `mux.go`."
        return "not json"

    def rerank(self, *a, **kw):
        return None


class Cfg:
    agent_max_iterations = 2
    num_ctx_cap = 4096


def test_chat_uses_scout_ranges_and_skips_the_hybrid_loop():
    reg = FakeRegistry()
    scout = FakeScout(sb.parse_explore(SAMPLE))
    answer, trace = ChatAgent(reg, None, Cfg(), scout=scout).answer("c", "where is the 405 produced?")
    assert answer == "See `mux.go`." and trace["retriever"] == "scout"
    assert reg.searched == 0 and "405" in scout.briefs[0]
    assert not any(s["stage"] == "retrieve" for s in trace["steps"])


def test_chat_falls_back_to_hybrid_search_when_scout_fails():
    reg = FakeRegistry()
    _, trace = ChatAgent(reg, None, Cfg(), scout=FakeScout(error=sb.ScoutError("TIMEOUT", "cold"))).answer(
        "c", "where?")
    stages = [s["stage"] for s in trace["steps"]]
    assert "retrieve" in stages and trace["retriever"] == "hybrid" and reg.searched > 0


def test_context_engineer_ranks_scouted_units_first():
    files = {"mux.go": FILES["mux.go"]["content"],
             "other.go": "package mux\n\nfunc Unrelated() {\n\treturn\n}\n"}
    res = sb.ExploreResult(hits=[sb.ScoutHit("mux.go", 3, 6, why="405 lives here")])
    engineer = ContextEngineer(RepoIndex(files), scout=FakeScout(res))
    result, steps = engineer.compile("customize the method mismatch response", budget_tokens=4000,
                                     use_llm=False, use_index=False)
    assert any(s["stage"] == "scout" and s["detail"].get("status") == "done" for s in steps)
    top = result["selections"][0]
    assert top["path"] == "mux.go" and any("scout #1" in r for r in top["reasons"])
