"""Score bm25, the frozen encoder, or a run's submission on the held-out queries.

    python3 -m pager_pi.score bm25 OUT_DIR [--dataset fiqa]
    python3 -m pager_pi.score frozen OUT_DIR
    python3 -m pager_pi.score submission OUT_DIR --workspace RUN/workspace

Runs on a Colab G4, which is not charged to any agent. Writes OUT_DIR/scores.json
and OUT_DIR/metrics.json with 95% bootstrap intervals over queries.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

from .colab import run_job

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"


def bootstrap(ranks, B=2000, seed=0):
    rng = random.Random(seed)
    v = list(ranks.values())
    n = len(v)
    out = {"hit1": [], "hit10": [], "mrr": []}
    for _ in range(B):
        s = [v[rng.randrange(n)] for _ in range(n)]
        out["hit1"].append(sum(r == 1 for r in s) / n)
        out["hit10"].append(sum(0 < r <= 10 for r in s) / n)
        out["mrr"].append(sum(1 / r for r in s if r > 0) / n)
    ci = {}
    for k, xs in out.items():
        xs.sort()
        ci[k] = [round(xs[int(0.025 * B)], 4), round(xs[int(0.975 * B) - 1], 4)]
    return ci


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bm25", "frozen", "submission"])
    ap.add_argument("out")
    ap.add_argument("--workspace")
    ap.add_argument("--dataset", default="scifact")
    a = ap.parse_args(argv)
    DATA = DATA_ROOT / a.dataset
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    stage = out / "stage"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "heldout").mkdir(parents=True)
    shutil.copy(DATA / "agent" / "corpus.jsonl", stage / "corpus.jsonl")
    for f in ["queries.jsonl", "qrels.tsv"]:
        shutil.copy(DATA / "heldout" / f, stage / "heldout" / f)
    shutil.copy(Path(__file__).with_name("score_colab.py"), stage / "score_colab.py")
    (stage / "mode.txt").write_text(a.mode)
    inputs = ["corpus.jsonl", "heldout", "mode.txt"]
    mode = a.mode
    if a.mode == "submission":
        sub = Path(a.workspace) / "submission"
        if sub.exists() and ((sub / "model").exists()):
            # An adapter is scored as an adapter. Full weights saved beside it are not
            # uploaded: a 550 MB upload failed with HTTP 500 on 2026-11-29.
            skip = ["*.tgz"] + (["model.safetensors", "pytorch_model.bin"] if (sub / "model" / "adapter_config.json").exists() else [])
            shutil.copytree(sub, stage / "submission", ignore=shutil.ignore_patterns(*skip))
            inputs.append("submission")
        else:
            mode = "frozen"  # nothing usable submitted: the unadapted encoder is scored
            (stage / "mode.txt").write_text(mode)
            (out / "NO_SUBMISSION").write_text("no submission/model found, scored the frozen encoder\n")
    name = f"score-{a.mode}-{int(time.time()) % 100000}"
    res = run_job(name, Path("score_colab.py"), stage, inputs, ["scores.json"], timeout=7200, log=out / "score.log",
                  gpus=["G4", "A100", "L4", "T4"])
    if not (stage / "scores.json").exists():
        raise SystemExit(f"scoring failed, see {out / 'score.log'}")
    s = json.loads((stage / "scores.json").read_text())
    shutil.copy(stage / "scores.json", out / "scores.json")
    m = {k: round(s[k], 4) for k in ["hit1", "hit10", "mrr"]}
    m["ci95"] = bootstrap(s["ranks"])
    m["n"] = s["n"]
    m["scored_as"] = mode
    m["config"] = s.get("config")
    m["scoring_gpu_seconds"] = round(res.gpu_seconds, 1)
    m["scoring_gpu"] = res.gpu
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    shutil.rmtree(stage)
    print(json.dumps(m))


if __name__ == "__main__":
    main()
