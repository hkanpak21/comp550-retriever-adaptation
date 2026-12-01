"""Stop each Pi run after its wall-clock limit, not counting time spent waiting for a VM.

    python3 -m pager_pi.watchdog NAME [NAME...]

Replaced the launcher's fixed timeout on 2026-11-29, when Colab refused A100,
G4 and L4 allocations for long stretches and the agents spent much of their
wall clock waiting for a VM. The effective time of a run is its elapsed time
minus the union of its allocation-wait intervals and the outages listed
in its pauses.json, (from a job's first `new`
line to its `allocated` or `allocation failed` line, or to now while still
waiting). When the effective time passes the run's wall_hours, Pi is sent
SIGTERM and then SIGKILL, and run.json is completed as the launcher would have.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

RUNS = Path.home() / "pager-runs"
TS = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] (new|allocated|allocation failed)")


def t(s: str) -> float:
    return time.mktime(time.strptime(s, "%Y-%m-%d %H:%M:%S"))


def wait_intervals(run: Path):
    out = []
    for log in (run / "workspace" / "gpu_logs").glob("*.log"):
        start = end = None
        for line in log.read_text(errors="replace").splitlines():
            m = TS.match(line)
            if not m:
                continue
            if m.group(2) == "new" and start is None:
                start = t(m.group(1))
            elif m.group(2) in ("allocated", "allocation failed") and start is not None and end is None:
                end = t(m.group(1))
        if start is not None:
            if end is None:
                # A live waiting client rewrites its log every 30 s. A log quiet for
                # longer belongs to a client killed while waiting, whose wait ended at
                # the last write. Fixed on 2026-11-29: before, such a wait ran to now
                # and froze the run's effective clock.
                mtime = log.stat().st_mtime
                end = time.time() if time.time() - mtime < 120 else mtime
            out.append((start, end))
    # Operator-recorded outages (the Mac asleep, the provider down), from pauses.json.
    pf = run / "pauses.json"
    if pf.exists():
        for a, b in json.loads(pf.read_text()):
            out.append((t(a), t(b)))
    out.sort()
    merged = []
    for a, b in out:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return sum(b - a for a, b in merged)


def pi_pid(run: Path):
    pids = subprocess.run(["pgrep", "-x", "pi"], capture_output=True, text=True).stdout.split()
    for pid in pids:
        cwd = subprocess.run(["lsof", "-a", "-d", "cwd", "-p", pid, "-Fn"], capture_output=True, text=True).stdout
        if f"n{run / 'workspace'}" in cwd:
            return int(pid)
    return None


def main(names):
    runs = {n: RUNS / n for n in names}
    done = set()
    while len(done) < len(runs):
        for n, run in runs.items():
            if n in done:
                continue
            meta = json.loads((run / "run.json").read_text())
            started = t(meta["started"])
            waited = wait_intervals(run)
            effective = time.time() - started - waited
            pid = pi_pid(run)
            if pid is None:
                meta.update({"ended": time.strftime("%F %T"), "wall_s": round(time.time() - started),
                             "alloc_wait_s": round(waited), "effective_s": round(effective),
                             "reason": meta.get("reason") or "agent stopped"})
                (run / "run.json").write_text(json.dumps(meta, indent=1))
                print(f"{time.strftime('%T')} {n} ended on its own, effective {effective / 3600:.2f} h, waited {waited / 3600:.2f} h", flush=True)
                done.add(n)
                continue
            if effective > meta["wall_hours"] * 3600:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
                time.sleep(10)
                try:
                    os.killpg(os.getpgid(pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                meta.update({"ended": time.strftime("%F %T"), "wall_s": round(time.time() - started),
                             "alloc_wait_s": round(waited), "effective_s": round(effective),
                             "reason": "wall clock exhausted (allocation waits excluded)"})
                (run / "run.json").write_text(json.dumps(meta, indent=1))
                print(f"{time.strftime('%T')} {n} stopped at effective {effective / 3600:.2f} h, waited {waited / 3600:.2f} h", flush=True)
                done.add(n)
        time.sleep(60)


if __name__ == "__main__":
    main(sys.argv[1:])
