"""Resume a Pi run that stopped because of an infrastructure failure.

    python3 -m pager_pi.resume NAME "message to the agent"

Continues the same Pi session file in the same workspace, with the same model,
budget ledger and environment as the launcher set up, and records the resume
in run.json under "resumes". Used on 2026-11-29 when four consecutive provider
calls for the MiniMax run failed with "Connection error" within 14 seconds.
The wall-clock limit is then enforced by pager_pi.watchdog.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

from .launch import HERE, RUNS, read_key


def main(argv=None) -> None:
    name, message = (argv or sys.argv[1:])[:2]
    run = RUNS / name
    ws = run / "workspace"
    meta = json.loads((run / "run.json").read_text())
    session = sorted((run / "session").rglob("*.jsonl"))[0]
    env = dict(os.environ)
    env.update({
        "OPENROUTER_API_KEY": read_key(),
        "PI_CODING_AGENT_DIR": str(run / "pi-agent"),
        "PATH": f"{ws / 'bin'}:{env['PATH']}",
        "PAGER_BUDGET": str(run / "budget.json"),
        "PAGER_RUN": name,
        "PAGER_GPUS": "A100",
        "PI_OFFLINE": "1",
    })
    cmd = [
        "pi", "-p", "--mode", "json",
        "--provider", "openrouter", "--model", meta["model"], "--thinking", meta["thinking"],
        "--session", str(session),
        "--no-context-files", "--no-skills", "--no-extensions", "--no-prompt-templates", "--no-themes", "--no-approve",
        message,
    ]
    meta.setdefault("resumes", []).append({"at": time.strftime("%F %T"), "after": meta.get("reason"), "message": message})
    for k in ("reason", "ended", "wall_s", "rc", "effective_s", "alloc_wait_s"):
        meta.pop(k, None)
    (run / "run.json").write_text(json.dumps(meta, indent=1))
    out = open(run / "events.jsonl", "a")
    err = open(run / "pi.stderr", "a")
    p = subprocess.Popen(cmd, cwd=ws, env=env, stdout=out, stderr=err, start_new_session=True)
    print(f"resumed {name} as pid {p.pid}")


if __name__ == "__main__":
    main()
