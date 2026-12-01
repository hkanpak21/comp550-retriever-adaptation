"""Launch one Pi agent run on the prepared collection.

    python3 -m pager_pi.launch --name deepseek-v4.1-flash-01 --model deepseek/deepseek-v4.1-flash

The workspace sits outside the repository, under ~/pager-runs/<name>/, so the
agent's directory holds nothing but the task, the corpus and the `gpu` command.
Pi runs with context-file, skill, extension and prompt-template discovery off,
so no AGENTS.md or CLAUDE.md from a parent directory reaches the agent, and
with its own agent directory, so the user's Pi settings do not either.

The OpenRouter key is read from project/.env (OR_KEY) into the Pi process
environment and never written anywhere.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import signal
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
DATA_ROOT = PROJECT / "lab" / "data"
DOC_KIND = {"scifact": "scientific abstracts", "fiqa": "financial forum posts and answers"}
RUNS = Path.home() / "pager-runs"

EXTRA_MODELS = {
    # Not yet in Pi's generated catalog on 2026-11-29. Figures from OpenRouter's model list.
    "minimax/minimax-m3.1-flash": {
        "id": "minimax/minimax-m3.1-flash",
        "name": "MiniMax M3.1 Flash",
        "reasoning": True,
        "input": ["text"],
        "contextWindow": 1048576,
        "maxTokens": 131072,
        "cost": {"input": 0.15, "output": 0.6, "cacheRead": 0, "cacheWrite": 0},
    }
}


def read_key() -> str:
    for line in (PROJECT / ".env").read_text().splitlines():
        if line.startswith("OR_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("OR_KEY not found in project/.env")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True, help="OpenRouter model id")
    ap.add_argument("--gpu-hours", type=float, default=1.5)
    ap.add_argument("--wall-hours", type=float, default=3.0)
    ap.add_argument("--thinking", default="medium")
    ap.add_argument("--dataset", default="scifact")
    a = ap.parse_args(argv)

    DATA = DATA_ROOT / a.dataset / "agent"
    run = RUNS / a.name
    if run.exists():
        raise SystemExit(f"{run} exists; each run gets a fresh name")
    ws = run / "workspace"
    (ws / "corpus").mkdir(parents=True)
    (ws / "bin").mkdir()
    (ws / "submission").mkdir()
    shutil.copy(DATA / "corpus.jsonl", ws / "corpus" / "corpus.jsonl")
    n_docs = sum(1 for _ in open(ws / "corpus" / "corpus.jsonl"))
    gpu_shim = ws / "bin" / "gpu"
    gpu_shim.write_text(f'#!/bin/sh\nexec python3 "{HERE / "gpu.py"}" "$@"\n')
    gpu_shim.chmod(0o755)
    task = (HERE / "TASK.md").read_text().format(
        n_docs=f"{n_docs:,}",
        doc_kind=DOC_KIND[a.dataset],
        py_version="Python " + platform.python_version(),
        gpu_hours=a.gpu_hours,
        wall_hours=a.wall_hours,
    )
    (ws / "LOG.md").write_text("# Log\n")
    (run / "TASK.md").write_text(task)
    budget = run / "budget.json"
    budget.write_text(json.dumps({"limit_s": a.gpu_hours * 3600, "used_s": 0.0, "jobs": []}, indent=1))

    agent_dir = run / "pi-agent"
    agent_dir.mkdir()
    (agent_dir / "settings.json").write_text(json.dumps({"defaultProvider": "openrouter", "quietStartup": True}))
    models = {"providers": {}}
    if a.model in EXTRA_MODELS:
        models["providers"]["openrouter"] = {
            "baseUrl": "https://openrouter.ai/api/v1",
            "apiKey": "$OPENROUTER_API_KEY",
            "api": "openai-completions",
            "models": [EXTRA_MODELS[a.model]],
        }
    (agent_dir / "models.json").write_text(json.dumps(models, indent=1))

    env = dict(os.environ)
    env.update({
        "OPENROUTER_API_KEY": read_key(),
        "PI_CODING_AGENT_DIR": str(agent_dir),
        "PATH": f"{ws / 'bin'}:{env['PATH']}",
        "PAGER_BUDGET": str(budget),
        "PAGER_RUN": a.name,
        "PAGER_GPUS": "A100",
        "PI_OFFLINE": "1",
    })
    cmd = [
        "pi", "-p", "--mode", "json",
        "--provider", "openrouter", "--model", a.model, "--thinking", a.thinking,
        "--session-dir", str(run / "session"),
        "--no-context-files", "--no-skills", "--no-extensions", "--no-prompt-templates", "--no-themes", "--no-approve",
        task,
    ]
    meta = {"name": a.name, "dataset": a.dataset, "model": a.model, "thinking": a.thinking, "gpu_hours": a.gpu_hours,
            "wall_hours": a.wall_hours, "started": time.strftime("%F %T"), "pi_version": subprocess.run(
                ["pi", "--version"], capture_output=True, text=True).stdout.strip()}
    (run / "run.json").write_text(json.dumps(meta, indent=1))
    t0 = time.time()
    with open(run / "events.jsonl", "w") as out, open(run / "pi.stderr", "w") as err:
        p = subprocess.Popen(cmd, cwd=ws, env=env, stdout=out, stderr=err, start_new_session=True)
        try:
            rc = p.wait(timeout=a.wall_hours * 3600)
            reason = "agent stopped"
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)
            time.sleep(10)
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            rc = p.wait()
            reason = "wall clock exhausted"
    meta.update({"ended": time.strftime("%F %T"), "wall_s": round(time.time() - t0), "rc": rc, "reason": reason})
    (run / "run.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
