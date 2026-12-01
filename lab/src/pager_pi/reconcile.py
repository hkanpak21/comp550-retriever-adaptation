"""Charge and release GPU VMs whose `gpu` client died.

    python3 -m pager_pi.reconcile            # loop every 60 s
    python3 -m pager_pi.reconcile --once

An agent's shell timeout can kill the `gpu` client with SIGKILL, which leaves the
VM running and uncharged. Every minute this lists the Colab sessions named
<run>-jobNNN. A session counts as orphaned when no live `gpu.py` process is
running from that run's workspace and the job's ledger entry is missing. It is
charged from its `allocated` log line to now, stopped, and recorded with a
note. Added on 2026-11-29, after the DeepSeek run recovered outputs from such
a VM with the colab CLI.
"""

from __future__ import annotations

import fcntl
import json
import re
import subprocess
import sys
import time
from pathlib import Path

RUNS = Path.home() / "pager-runs"


def sessions():
    out = subprocess.run(["colab", "--auth=adc", "sessions"], capture_output=True, text=True, timeout=120).stdout
    return re.findall(r"^\[([^\]]+)\].*Hardware: (\S+)", out, re.M)


def live_runs():
    """Names of runs that have a live gpu.py client, found by its working directory."""
    pids = subprocess.run(["pgrep", "-f", "pager_pi/gpu.py run"], capture_output=True, text=True).stdout.split()
    names = set()
    for pid in pids:
        out = subprocess.run(["lsof", "-a", "-d", "cwd", "-p", pid, "-Fn"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            if line.startswith("n") and str(RUNS) in line:
                names.add(Path(line[1:]).relative_to(RUNS).parts[0])
    return names


def once():
    alive = live_runs()
    for name, hw in sessions():
        m = re.match(r"(.+)-job(\d{3})$", name)
        if not m:
            continue
        run = RUNS / m.group(1)
        if not run.exists():
            continue
        budget = run / "budget.json"
        d = json.loads(budget.read_text())
        if any(j["job"] == name for j in d["jobs"]):
            continue
        # A live gpu client for this run may own the session; leave it alone.
        if m.group(1) in alive:
            continue
        log = run / "workspace" / "gpu_logs" / f"{name}.log"
        t_alloc = None
        if log.exists():
            for line in log.read_text(errors="replace").splitlines():
                mm = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] allocated", line)
                if mm:
                    t_alloc = time.mktime(time.strptime(mm.group(1), "%Y-%m-%d %H:%M:%S"))
        subprocess.run(["colab", "--auth=adc", "stop", "-s", name], capture_output=True, timeout=120)
        if t_alloc is None:
            print(f"{time.strftime('%T')} stopped {name}, no allocation line, not charged", flush=True)
            continue
        s = round(time.time() - t_alloc, 1)
        with open(budget, "r+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            d = json.load(f)
            if not any(j["job"] == name for j in d["jobs"]):
                d["used_s"] += s
                d["jobs"].append({"job": name, "script": "?", "inputs": [], "outputs": [], "rc": -9, "gpu_s": s,
                                  "gpu": hw, "timed_out": False, "ended": time.strftime("%F %T"),
                                  "note": "charged and released by the reconciler: the gpu client was gone"})
            f.seek(0)
            f.truncate()
            json.dump(d, f, indent=1)
        print(f"{time.strftime('%T')} charged {name} {s:.0f}s on {hw} and stopped it", flush=True)


if __name__ == "__main__":
    if "--once" in sys.argv:
        once()
    else:
        while True:
            try:
                once()
            except Exception as e:  # keep the loop alive through CLI hiccups
                print(f"{time.strftime('%T')} reconcile error: {e}", flush=True)
            time.sleep(60)
