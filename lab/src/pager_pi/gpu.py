"""The agent's only door to a GPU.

    gpu run SCRIPT.py [--in PATH]... [--out PATH]... [--timeout SECONDS]
    gpu status

SCRIPT and every --in path are relative to the current directory. They are
copied to a fresh GPU VM under /content/work, keeping their relative paths,
and SCRIPT runs there with /content/work as its working directory. After it
ends, every --out path (relative to /content/work) is copied back into the
current directory. The VM is released after every job, so anything not listed
with --out is lost.

The GPU budget is charged for the time a VM is held, from allocation to
release, for every job, including failed and timed-out ones. Waiting for a
free VM is not charged. The ledger lives outside the workspace, at the path in
$PAGER_BUDGET.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pager_pi.colab import run_job  # noqa: E402

MAX_LOG_TAIL = 4000


def _ledger_path() -> Path:
    p = os.environ.get("PAGER_BUDGET")
    if not p:
        sys.exit("PAGER_BUDGET is not set")
    return Path(p)


def _update(fn):
    path = _ledger_path()
    with open(path, "r+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        data = json.load(f)
        out = fn(data)
        f.seek(0)
        f.truncate()
        json.dump(data, f, indent=1)
        fcntl.flock(f, fcntl.LOCK_UN)
    return out


def status() -> None:
    d = json.loads(_ledger_path().read_text())
    used, limit = d["used_s"], d["limit_s"]
    print(f"GPU budget: used {used / 3600:.3f} of {limit / 3600:.2f} GPU hours, {max(0, limit - used) / 3600:.3f} left")
    print(f"jobs run: {len(d['jobs'])}")
    for j in d["jobs"][-10:]:
        print(f"  {j['job']}: {j['script']} rc={j['rc']} gpu_min={j['gpu_s'] / 60:.1f}{' TIMED OUT' if j['timed_out'] else ''}")


def run(a) -> int:
    script = Path(a.script)
    if script.is_absolute() or not script.exists():
        sys.exit("SCRIPT must be an existing path relative to the current directory")
    for p in a.inputs:
        if Path(p).is_absolute() or ".." in Path(p).parts or not Path(p).exists():
            sys.exit(f"--in {p}: must be an existing path inside the current directory")

    def reserve(d):
        left = d["limit_s"] - d["used_s"]
        if left <= 0:
            return None
        d["counter"] = d.get("counter", 0) + 1
        return left, d["counter"]

    r = _update(reserve)
    if r is None:
        print("GPU budget exhausted. No more GPU jobs can run.")
        return 2
    left, n = r
    timeout = min(float(a.timeout), left)
    job = f"{os.environ.get('PAGER_RUN', 'run')}-job{n:03d}"
    log = Path("gpu_logs") / f"{job}.log"
    print(f"{job}: waiting for a GPU VM, then running {script} with a limit of {timeout / 60:.1f} min", flush=True)
    # A gpus.txt beside the ledger overrides the launch-time list. It was added on
    # 2026-11-29 when Colab refused A100s for 30 minutes at a time.
    override = _ledger_path().with_name("gpus.txt")
    gpus = (override.read_text().strip() if override.exists() else os.environ.get("PAGER_GPUS", "A100")).split(",")
    res = run_job(job, script, Path("."), a.inputs, a.outputs, timeout, log, gpus=gpus)

    def charge(d):
        d["used_s"] += res.gpu_seconds
        d["jobs"].append({
            "job": job, "script": str(script), "inputs": a.inputs, "outputs": a.outputs,
            "rc": res.rc, "gpu_s": round(res.gpu_seconds, 1), "gpu": res.gpu,
            "timed_out": res.timed_out, "ended": time.strftime("%F %T"),
        })
        return d["limit_s"] - d["used_s"]

    left_after = _update(charge)
    text = log.read_text(errors="replace")
    tail = text[-MAX_LOG_TAIL:]
    print(tail)
    print(f"--- {job}: rc={res.rc}, charged {res.gpu_seconds / 60:.1f} GPU min, "
          f"{max(0, left_after) / 3600:.3f} GPU hours left. Full log: {log}")
    return res.rc


def main() -> None:
    ap = argparse.ArgumentParser(prog="gpu", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("script")
    r.add_argument("--in", dest="inputs", action="append", default=[])
    r.add_argument("--out", dest="outputs", action="append", default=[])
    r.add_argument("--timeout", type=float, default=1800)
    sub.add_parser("status")
    a = ap.parse_args()
    if a.cmd == "status":
        status()
    else:
        sys.exit(run(a))


if __name__ == "__main__":
    main()
