"""Compile a paste-ready context pack from the command line.

    python -m xplorer.context_cli . "Add rate limiting to the /chat endpoint"
    python -m xplorer.context_cli path/to/repo "Why does login fail?" --budget 16000 --llm --copy

Writes `PROMPT.txt` and `context.md` to `--out` (default `.xplorer/`, which
scans ignore). Deterministic by default (no LLM, no database); `--llm` adds the
fast-model planner and gap check via the configured Ollama/Azure models.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

from .context_engineer import BUDGET_PRESETS, INTENTS, ContextEngineer, RepoIndex
from . import parsing


def _copy_to_clipboard(text):
    for cmd in (["pbcopy"], ["wl-copy"], ["xclip", "-selection", "clipboard"], ["clip"]):
        if shutil.which(cmd[0]):
            subprocess.run(cmd, input=text, text=True, check=False)
            return cmd[0]
    return None


def _log(event):
    stage = event.get("stage", "")
    d = event.get("detail", {})
    if stage == "analyze":
        msg = f"{d['files']} files, {d['units']} units, {d['symbols']} symbols, {d['import_edges']} import edges"
    elif stage == "plan":
        msg = f"intent={d['intent']} ({d['planner']}) keywords={', '.join(d['keywords'][:8])}"
    elif stage == "retrieve":
        msg = "top: " + ", ".join(f"{t['path']} ({t['score']})" for t in d["top"][:5])
    elif stage == "expand":
        msg = f"{d['candidates']} candidates (+{len(d['added'])} via imports/definitions/callers/tests)"
    elif stage == "pack":
        msg = f"~{d['used_tokens']:,}/{d['budget']:,} tokens  " + json.dumps(d["by_tier"])
    elif stage == "gap_check":
        msg = "added: " + (", ".join(a["path"] for a in d["added"]) or "nothing missing")
    elif stage == "compile":
        msg = f"PROMPT.txt ~{d['used_tokens']:,} tokens, {d['files']} files"
        if d.get("secrets_redacted"):
            msg += f", {d['secrets_redacted']} secret-looking string(s) redacted"
    else:
        msg = json.dumps(d)[:200]
    print(f"  [{stage:>9}] {msg}", file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m xplorer.context_cli",
                                 description="Engineer the right context for a task into PROMPT.txt + context.md.")
    ap.add_argument("path", help="Repository directory to read.")
    ap.add_argument("task", help="What you want the downstream model to do.")
    ap.add_argument("--budget", type=int, default=24000,
                    help=f"Token budget for PROMPT.txt (presets: {', '.join(map(str, BUDGET_PRESETS))}).")
    ap.add_argument("--intent", choices=("auto",) + INTENTS, default="auto")
    ap.add_argument("--out", default=".xplorer", help="Output directory (default: .xplorer).")
    ap.add_argument("--pin", action="append", default=[], metavar="PATH[::symbol]",
                    help="Always include a file (or one symbol in it). Repeatable.")
    ap.add_argument("--llm", action="store_true", help="Use the fast LLM for planning + gap check.")
    ap.add_argument("--model", help="Override the fast model used with --llm.")
    ap.add_argument("--print", dest="print_prompt", action="store_true", help="Print PROMPT.txt to stdout.")
    ap.add_argument("--copy", action="store_true", help="Copy PROMPT.txt to the clipboard.")
    ap.add_argument("--json", dest="json_out", action="store_true", help="Also write selection.json.")
    args = ap.parse_args(argv)

    root = os.path.abspath(args.path)
    if not os.path.isdir(root):
        ap.error(f"not a directory: {args.path}")

    files = dict(parsing.iter_repo_files(root))
    if not files:
        ap.error("no readable source files found")
    print(f"Indexing {len(files)} files under {root} ...", file=sys.stderr)
    index = RepoIndex(files)

    registry = None
    if args.llm:
        from dotenv import load_dotenv
        from .config import load_config
        from .models import ModelRegistry
        load_dotenv()
        registry = ModelRegistry(load_config())
        if args.model:
            registry.active_fast_llm = args.model

    pinned = {}
    for spec in args.pin:
        path, _, sym = spec.partition("::")
        pinned.setdefault(path.strip("./") if path.startswith("./") else path, []).append(sym or "__all__")

    engineer = ContextEngineer(index, registry=registry, repo_path=root,
                               repo_name=os.path.basename(root))
    result = None
    for event in engineer.run(args.task, budget_tokens=args.budget, intent=args.intent,
                              use_llm=args.llm, use_index=False, pinned=pinned):
        if event["type"] == "result":
            result = event["result"]
        else:
            _log(event)

    os.makedirs(args.out, exist_ok=True)
    prompt_path = os.path.join(args.out, "PROMPT.txt")
    md_path = os.path.join(args.out, "context.md")
    with open(prompt_path, "w", encoding="utf-8") as f:
        f.write(result["prompt_txt"])
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(result["context_md"])
    if args.json_out:
        with open(os.path.join(args.out, "selection.json"), "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in result.items() if k not in ("prompt_txt", "context_md")}, f, indent=2)

    print("\nSelected:", file=sys.stderr)
    for s in result["selections"]:
        if s["tier"] == "dropped":
            continue
        print(f"  {s['tier']:>8}  {s['tokens']:>6,}tk  {s['path']}  — {'; '.join(s['reasons'][:2])}",
              file=sys.stderr)
    print(f"\nWrote {prompt_path} (~{result['used_tokens']:,} / {result['budget']:,} tokens) and {md_path}",
          file=sys.stderr)
    if args.copy:
        tool = _copy_to_clipboard(result["prompt_txt"])
        print(f"Copied PROMPT.txt to clipboard via {tool}." if tool else "No clipboard tool found.",
              file=sys.stderr)
    if args.print_prompt:
        sys.stdout.write(result["prompt_txt"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
