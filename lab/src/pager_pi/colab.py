"""Run one Python script on a Colab GPU VM and bring its outputs back.

The script runs inside the Colab kernel with /content/work as its working
directory. Local inputs (files or directories) are packed into one tarball and
unpacked under /content/work with their relative paths. Requested outputs are
packed after the script ends, even when it raised, and unpacked into the local
directory. The VM is released on every exit path.

Follows the pilot's jobs/colab_job.sh: authentication through application
default credentials, allocation retried while Colab refuses, and the client
killed at a wall-clock limit because `colab exec --timeout` does not bound
wall time.
"""

from __future__ import annotations

import io
import os
import re
import signal
import subprocess
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

COLAB = ["colab", "--auth=adc"]
CHUNK = 64 * 1024 * 1024

PREAMBLE = r'''
import os as _os, tarfile as _tf, traceback as _tb, time as _time
_os.makedirs("/content/work", exist_ok=True)
_os.chdir("/content/work")
import glob as _glob
_parts = sorted(_glob.glob("/content/pager_in.part*"))
if _parts:
    with open("/content/pager_in.tgz", "wb") as _o:
        for _q in _parts:
            with open(_q, "rb") as _i:
                _o.write(_i.read())
            _os.remove(_q)
if _os.path.exists("/content/pager_in.tgz"):
    with _tf.open("/content/pager_in.tgz") as _t:
        _t.extractall("/content/work")
_PAGER_OUTS = {outs!r}
_pager_rc = 0
_pager_t0 = _time.time()
try:
    _src = open("/content/work/{script}").read()
    exec(compile(_src, "{script}", "exec"), {{"__name__": "__main__", "__file__": "/content/work/{script}"}})
except SystemExit as _e:
    _pager_rc = 0 if _e.code in (None, 0) else 1
    if _pager_rc:
        print("PAGER: script exited with", _e.code)
except BaseException:
    _tb.print_exc()
    _pager_rc = 1
finally:
    _os.chdir("/content/work")
    with _tf.open("/content/pager_out.tgz", "w:gz") as _t:
        for _p in _PAGER_OUTS:
            if _os.path.exists(_p):
                _t.add(_p)
            else:
                print("PAGER: output not found:", _p)
    print("PAGER_RC", _pager_rc, "script_s", round(_time.time() - _pager_t0, 1))
'''


@dataclass
class JobResult:
    rc: int
    gpu_seconds: float  # from successful allocation to release
    wall_seconds: float
    gpu: str
    log: Path
    timed_out: bool


def _log(log: Path, msg: str) -> None:
    with open(log, "a") as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")


TOKEN = re.compile(r"(colab-runtime-proxy-token=)[^&\s]+")


def scrub(log: Path) -> None:
    """Redact Colab runtime proxy tokens, which the CLI prints in failed request URLs."""
    if log.exists():
        text = log.read_text(errors="replace")
        clean = TOKEN.sub(r"\1REDACTED", text)
        if clean != text:
            log.write_text(clean)


def _run(cmd: List[str], log: Path, timeout: Optional[float] = None) -> int:
    with open(log, "a") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            return 142


def run_job(
    name: str,
    script: Path,
    workdir: Path,
    inputs: List[str],
    outputs: List[str],
    timeout: float,
    log: Path,
    gpus: List[str] = ("G4",),
    alloc_wait: float = 1800,
    envs: Optional[List[str]] = None,
) -> JobResult:
    """``script`` and ``inputs`` are paths relative to ``workdir``; ``outputs``
    are paths relative to /content/work, unpacked back into ``workdir``."""
    workdir = Path(workdir)
    log.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="pager-"))
    script_rel = str(Path(script))
    wrapper = tmp / "pager_main.py"
    wrapper.write_text(PREAMBLE.format(outs=list(outputs), script=script_rel))
    tin = tmp / "pager_in.tgz"
    with tarfile.open(tin, "w:gz") as t:
        for p in [script_rel] + list(inputs):
            t.add(workdir / p, arcname=p)

    # Allocation is not charged: retry until a VM of an allowed type is free.
    got = ""
    deadline = time.time() + alloc_wait
    while not got and time.time() < deadline:
        for g in gpus:
            _log(log, f"new {name} gpu={g}")
            if _run(COLAB + ["new", "-s", name, "--gpu", g], log, timeout=300) == 0:
                got = g
                break
        if not got:
            time.sleep(30)
    if not got:
        _log(log, "allocation failed")
        scrub(log)
        return JobResult(3, 0.0, time.time() - t_start, "", log, False)

    t_alloc = time.time()
    rc, timed_out = 1, False
    try:
        _log(log, f"allocated gpu={got}")
        # The Colab contents API answers HTTP 500 to a single upload of about
        # 550 MB (2026-11-29), so the input archive goes up in 64 MB parts that
        # the preamble joins on the VM.
        parts = []
        with open(tin, "rb") as src:
            i = 0
            while chunk := src.read(CHUNK):
                part = tmp / f"pager_in.part{i:03d}"
                part.write_bytes(chunk)
                parts.append((part, f"/content/pager_in.part{i:03d}"))
                i += 1
        for local, remote in parts + [(wrapper, "/content/pager_main.py")]:
            for attempt in range(3):
                if _run(COLAB + ["upload", "-s", name, str(local), remote], log, timeout=600) == 0:
                    break
                _log(log, f"upload retry {attempt + 1}")
                time.sleep(5)
            else:
                raise RuntimeError("upload failed")
        remaining = max(60.0, timeout - (time.time() - t_alloc))
        env_args = sum([["--env", e] for e in (envs or [])], [])
        _log(log, f"exec timeout={remaining:.0f}s")
        # The kernel connection sometimes drops before the script starts. The
        # wrapper prints PAGER_RC only after running, so an early drop without it
        # is safe to retry.
        for attempt in range(4):
            mark = log.stat().st_size
            t_exec = time.time()
            rc = _run(
                COLAB + ["exec", "-s", name, "-f", str(wrapper), "--timeout", str(int(remaining))] + env_args,
                log,
                timeout=remaining,
            )
            seg = log.read_text(errors="replace")[mark:]
            if rc in (0, 142) or "PAGER_RC" in seg or "PAGER:" in seg or time.time() - t_exec > 120:
                break
            _log(log, f"exec failed before the script ran, retry {attempt + 1}")
            time.sleep(15)
            remaining = max(60.0, timeout - (time.time() - t_alloc))
        timed_out = rc == 142
        if timed_out:
            _log(log, f"killed at wall-clock limit {timeout:.0f}s")
        else:
            tout = tmp / "pager_out.tgz"
            if _run(COLAB + ["download", "-s", name, "/content/pager_out.tgz", str(tout)], log, timeout=1800) == 0:
                with tarfile.open(tout) as t:
                    t.extractall(workdir)
            else:
                _log(log, "download of outputs failed")
        text = log.read_text(errors="replace")
        if "PAGER_RC 1" in text.split("exec timeout=")[-1]:
            rc = 1
        elif "PAGER_RC 0" in text.split("exec timeout=")[-1] and rc != 142:
            rc = 0
    except Exception as e:  # upload failure and the like
        _log(log, f"error: {e}")
        rc = 1
    finally:
        _run(COLAB + ["stop", "-s", name], log, timeout=300)
        _log(log, f"released {name}")
    gpu_s = time.time() - t_alloc
    _log(log, f"rc={rc} gpu_s={gpu_s:.0f}")
    scrub(log)
    return JobResult(rc, gpu_s, time.time() - t_start, got, log, timed_out)
