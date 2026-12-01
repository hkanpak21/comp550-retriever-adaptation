"""After a run ends: score its submission, audit it, and copy its record into the repo.

    python3 -m pager_pi.collect <name>

Copies everything small from ~/pager-runs/<name>/ into
lab/results/pi-<dataset>/<name>/: the task, run.json, budget.json, the Pi session,
LOG.md, the submission's NOTES.md and config.json, every script the agent wrote,
and the gpu logs. Model weights and the corpus stay out of the repo.
Writes summary.json with the held-out metrics, GPU use, tokens and cost.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from . import audit, score
from .colab import scrub

HERE = Path(__file__).resolve().parent
RESULTS_ROOT = HERE.parents[1] / "results"
RUNS = Path.home() / "pager-runs"


def usage(session_dir: Path) -> dict:
    tot = {"turns": 0, "tool_calls": 0, "input": 0, "output": 0, "cache_read": 0, "cost": 0.0, "errors": 0}
    for f in session_dir.rglob("*.jsonl"):
        for line in open(f, errors="replace"):
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            m = e.get("message") or {}
            if m.get("role") != "assistant":
                continue
            tot["turns"] += 1
            tot["tool_calls"] += sum(1 for c in m.get("content") or [] if isinstance(c, dict) and c.get("type") == "toolCall")
            u = m.get("usage") or {}
            tot["input"] += u.get("input", 0)
            tot["output"] += u.get("output", 0)
            tot["cache_read"] += u.get("cacheRead", 0)
            c = u.get("cost") or {}
            tot["cost"] += c.get("total", 0) if isinstance(c, dict) else 0
            tot["errors"] += m.get("stopReason") == "error"
    tot["cost"] = round(tot["cost"], 4)
    return tot


def main(argv=None) -> None:
    name = (argv or sys.argv[1:])[0]
    run = RUNS / name
    dataset = json.loads((run / "run.json").read_text()).get("dataset", "scifact")
    dst = RESULTS_ROOT / f"pi-{dataset}" / name
    dst.mkdir(parents=True, exist_ok=True)
    if not (dst / "heldout" / "metrics.json").exists():
        score.main(["submission", str(dst / "heldout"), "--workspace", str(run / "workspace"), "--dataset", dataset])
    audit.main([str(run)])
    for f in ["TASK.md", "run.json", "budget.json", "audit.json", "pi.stderr"]:
        if (run / f).exists():
            shutil.copy(run / f, dst / f)
    if (run / "session").exists():
        shutil.copytree(run / "session", dst / "session", dirs_exist_ok=True)
    ws = run / "workspace"
    keep = dst / "workspace"
    for f in ws.rglob("*"):
        rel = f.relative_to(ws)
        if not f.is_file() or rel.parts[0] in ("corpus",) or "model" in rel.parts:
            continue
        if f.suffix in (".py", ".sh", ".md", ".json", ".txt", ".log", ".yaml", ".yml", ".csv") and f.stat().st_size < 5_000_000:
            (keep / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, keep / rel)
    # Colab runtime proxy tokens appear in failed request URLs, in gpu logs and
    # in whatever the agent tee'd or saw. None of them reaches the repo.
    for f in dst.rglob("*"):
        if f.is_file() and f.suffix in (".log", ".jsonl", ".json", ".txt", ".md", ".stderr"):
            scrub(f)
    if not (dst / "heldout" / "metrics.json").exists():
        sys.exit(f"scoring failed, see {dst / 'heldout' / 'score.log'}")
    m = json.loads((dst / "heldout" / "metrics.json").read_text())
    b = json.loads((run / "budget.json").read_text())
    r = json.loads((run / "run.json").read_text())
    s = {
        "name": name, "model": r["model"], "reason": r.get("reason"), "wall_s": r.get("wall_s"),
        "heldout": {k: m[k] for k in ["hit1", "hit10", "mrr", "ci95", "n", "scored_as"]},
        "gpu_hours": round(b["used_s"] / 3600, 3), "gpu_jobs": len(b["jobs"]),
        "usage": usage(run / "session"),
        "audit_hits": len(json.loads((run / "audit.json").read_text())["hits"]),
    }
    (dst / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s))


if __name__ == "__main__":
    main()
