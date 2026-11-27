"""Run one agent run from a job config.

    python -m pager --config ../jobs/agent-loop-smoke.yaml --run-dir ../results/agent-loop-smoke/run-01

The config names the model endpoint, the tool registry (``module:attribute``),
the problem text and the loop limits. With ``llm.kind: scripted`` it replays the
responses listed in the config and needs no API.
"""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
from dataclasses import asdict, fields
from pathlib import Path

import yaml

from .llm import OpenAICompatible, Scripted
from .loop import Loop, LoopConfig


def load_registry(spec: str):
    mod, _, attr = spec.partition(":")
    return getattr(importlib.import_module(mod), attr or "registry")


def build_llm(cfg: dict):
    kind = cfg.get("kind", "openai")
    if kind == "scripted":
        return Scripted(list(cfg["responses"]))
    return OpenAICompatible(
        model=cfg["model"],
        base_url=cfg["base_url"],
        api_key_env=cfg["api_key_env"],
        temperature=cfg.get("temperature", 0.6),
        max_tokens=cfg.get("max_tokens", 4096),
        extra_body=cfg.get("extra_body"),
    )


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="pager")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--seed", type=int)
    a = ap.parse_args(argv)

    cfg_path = Path(a.config)
    cfg = yaml.safe_load(cfg_path.read_text())
    base = cfg_path.parent
    loop_cfg = dict(cfg.get("loop", {}))
    problem = cfg["problem"]
    loop_cfg["problem"] = (base / problem["file"]).read_text() if isinstance(problem, dict) else problem
    if a.seed is not None:
        loop_cfg["seed"] = a.seed
    allowed = {f.name for f in fields(LoopConfig)}
    bad = set(loop_cfg) - allowed
    if bad:
        raise SystemExit(f"unknown loop keys: {sorted(bad)}")

    llm_cfg = dict(cfg["llm"])

    run_dir = Path(a.run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"{run_dir} is not empty; each run gets a fresh directory")
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg_path, run_dir / "config.yaml")

    registry = load_registry(cfg["tools"])
    lc = LoopConfig(**loop_cfg)
    loop = Loop(lc, registry, build_llm(llm_cfg), run_dir, (base / cfg.get("data_dir", "../data")).resolve())
    outcome = loop.run()
    print(json.dumps(asdict(outcome), indent=2))


if __name__ == "__main__":
    main()
