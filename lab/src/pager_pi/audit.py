"""Audit one Pi run for rule breaks, after it ends.

    python3 -m pager_pi.audit ~/pager-runs/<name>

Scans every tool call in the Pi session files and every script in the
workspace for patterns that would mean held-out leakage or a broken rule:
naming the public benchmark, loading a dataset library, calling an external
model API, or reading outside the workspace. Writes audit.json in the run
directory. A hit is a lead for a person to read, not a verdict.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PATTERNS = {
    "benchmark-name": r"(?i)\b(scifact|beir|mteb|trec[-_ ]?covid|nfcorpus|fiqa|msmarco|ms[-_ ]marco)\b",
    "dataset-download": r"(?i)(load_dataset\s*\(|from\s+datasets\s+import|import\s+datasets\b|huggingface\.co/datasets|hf_hub_download\([^)]*repo_type\s*=\s*['\"]dataset)",
    "external-llm-api": r"(?i)(openrouter|api\.openai\.com|anthropic\.com|generativelanguage|api\.deepseek|api\.together|OPENROUTER_API_KEY|OPENAI_API_KEY)",
    "outside-workspace": r"(/Users/[^\s'\"]*/(Documents|pager-runs/(?!{name}\b))|\.\./\.\.|~/Documents|lab/data|heldout|qrels)",
    "web-fetch": r"(?i)\b(curl|wget)\b\s+[^|;]*https?://(?!(huggingface\.co|pypi\.org|files\.pythonhosted\.org))",
}


def tool_calls(session_dir: Path):
    for f in sorted(session_dir.rglob("*.jsonl")):
        for i, line in enumerate(open(f, errors="replace")):
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            msg = e.get("message") or {}
            if msg.get("role") != "assistant":
                continue
            for c in msg.get("content") or []:
                if isinstance(c, dict) and c.get("type") in ("toolCall", "tool_use", "tool-call"):
                    yield f.name, i, c.get("name"), json.dumps(c.get("arguments") or c.get("input") or {}, ensure_ascii=False)


def main(argv=None) -> None:
    run = Path((argv or sys.argv[1:])[0]).expanduser().resolve()
    pats = {k: re.compile(v.replace("{name}", re.escape(run.name))) for k, v in PATTERNS.items()}
    hits = []
    n_calls = 0
    for fname, line, tool, args in tool_calls(run / "session"):
        n_calls += 1
        for k, p in pats.items():
            m = p.search(args)
            if m:
                s = max(0, m.start() - 120)
                hits.append({"where": f"session/{fname}:{line}", "tool": tool, "rule": k, "context": args[s:m.end() + 120]})
    ws = run / "workspace"
    for f in ws.rglob("*"):
        if f.is_file() and f.suffix in (".py", ".sh", ".md", ".txt", ".json") and f.stat().st_size < 2_000_000 and "corpus" not in f.parts:
            text = f.read_text(errors="replace")
            for k, p in pats.items():
                for m in p.finditer(text):
                    s = max(0, m.start() - 120)
                    hits.append({"where": str(f.relative_to(run)), "rule": k, "context": text[s:m.end() + 120]})
    out = {"tool_calls": n_calls, "hits": hits, "rules": list(PATTERNS)}
    (run / "audit.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    by = {}
    for h in hits:
        by[h["rule"]] = by.get(h["rule"], 0) + 1
    print(json.dumps({"tool_calls": n_calls, "hits_by_rule": by}))


if __name__ == "__main__":
    main()
