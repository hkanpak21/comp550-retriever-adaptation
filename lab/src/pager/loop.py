"""The agent loop: MLAgentBench's research agent with a deterministic ledger.

One turn is one model call and at most one tool call. The prompt at each turn
is the system prompt, the last ``steps_in_context`` steps (responses and
observations), and a status block with the remaining budget and the ledger.

Differences from MLAgentBench, each for a reason recorded in the README:
  1. The LLM-written research log (``--retrieval``) is replaced by a ledger the
     loop writes itself from tool results. No second model runs.
  2. Long observations are truncated head and tail, not summarized by a model.
  3. The budget is GPU seconds reported by the tools, plus a turn cap and a
     wall-clock cap.
  4. Free-text arguments are capped in length, which enforces the rule that the
     agent does not write data itself.
  5. ``<think>`` blocks and provider reasoning fields are kept in the trace and
     never fed back into the prompt.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import prompts
from .llm import LLM
from .parse import ENTRIES, FormatError, parse_action_input, parse_entries, split_think
from .tools import Registry, ToolContext, ToolError, ToolResult

SUBMIT = "Submit"
BASE = "base"


@dataclass
class LoopConfig:
    problem: str
    gpu_hours: float = 4.0
    max_turns: int = 50
    max_wall_seconds: float = 12 * 3600
    show_turn_cap: bool = True
    steps_in_context: int = 3
    observation_steps_in_context: int = 3
    max_observation_chars: int = 5000
    max_arg_chars: int = 500
    max_format_retries: int = 5
    ledger_rows_in_context: int = 40
    final_submit_turn: bool = True
    seed: int = 0
    entries: List[str] = field(default_factory=lambda: list(ENTRIES))


@dataclass
class Outcome:
    submitted: str
    reason: str
    turns: int
    gpu_seconds: float
    format_errors: int
    prompt_tokens: int
    completion_tokens: int
    wall_seconds: float
    submit_note: str = ""


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    cut = len(text) - 2 * half
    return f"{text[:half]}\n[... {cut} characters cut by the sandbox ...]\n{text[-half:]}"


class Loop:
    def __init__(self, cfg: LoopConfig, registry: Registry, llm: LLM, run_dir: Path, data_dir: Path):
        if SUBMIT in registry.names():
            raise ValueError(f"{SUBMIT} is reserved for the loop")
        self.cfg = cfg
        self.registry = registry
        self.llm = llm
        self.run_dir = Path(run_dir)
        self.data_dir = Path(data_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "artifacts").mkdir(exist_ok=True)
        (self.run_dir / "prompts").mkdir(exist_ok=True)
        self.state: Dict[str, Any] = {}
        self.history: List[Dict[str, str]] = []  # {"response": ..., "observation": ...}
        self.ledger: List[Dict[str, Any]] = []
        self.checkpoints = {BASE}
        self.gpu_used = 0.0
        self.format_errors = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        random.seed(cfg.seed)
        self.system = self._system_prompt()

    # ------------------------------------------------------------------ prompt

    def _system_prompt(self) -> str:
        blocks = [s.prompt_block() for s in self.registry.specs()]
        blocks.append(
            f"- {SUBMIT}: {prompts.SUBMIT_DESCRIPTION}\n"
            f"  Usage:\n  ```\n  Action: {SUBMIT}\n  Action Input: {{\n"
            f'    "checkpoint": [str, a checkpoint id from an earlier observation, or "base"],\n'
            f'    "note": [str, one sentence on why this checkpoint]\n  }}\n'
            f"  Observation: [none, the run ends]\n  ```"
        )
        turn_line = (
            f"- Turn budget: {self.cfg.max_turns} turns. One turn is one response from you.\n"
            if self.cfg.show_turn_cap
            else ""
        )
        return prompts.SYSTEM.format(
            tools="\n\n".join(blocks),
            problem=self.cfg.problem.strip(),
            gpu_hours=self.cfg.gpu_hours,
            turn_line=turn_line,
            max_arg_chars=self.cfg.max_arg_chars,
            format=prompts.render_format(self.cfg.entries),
        )

    def _status(self, turn: int) -> str:
        left = self.cfg.gpu_hours * 3600 - self.gpu_used
        lines = [f"Status before turn {turn + 1}:"]
        lines.append(f"- GPU budget left: {left / 3600:.3f} of {self.cfg.gpu_hours:.2f} GPU hours")
        if self.cfg.show_turn_cap:
            lines.append(f"- Turns left: {self.cfg.max_turns - turn}")
        lines.append(f"- Checkpoints available: {', '.join(sorted(self.checkpoints))}")
        rows = self.ledger[-self.cfg.ledger_rows_in_context:]
        lines.append("Ledger (every tool call so far, newest last):")
        if not rows:
            lines.append("  (empty)")
        else:
            hidden = len(self.ledger) - len(rows)
            if hidden:
                lines.append(f"  ({hidden} older rows not shown)")
            lines.append("  turn | tool | args | gpu_min | metrics | artifacts | status")
            for r in rows:
                args = json.dumps(r["args"], ensure_ascii=False)
                args = args if len(args) <= 120 else args[:117] + "..."
                metrics = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in r["metrics"].items())
                arts = ", ".join(f"{k}={v}" for k, v in r["artifacts"].items())
                lines.append(
                    f"  {r['turn']} | {r['tool']} | {args} | {r['gpu_seconds'] / 60:.1f} | "
                    f"{metrics or '-'} | {arts or '-'} | {r['status']}"
                )
        return "\n".join(lines)

    def _messages(self, turn: int) -> List[Dict[str, str]]:
        msgs = [{"role": "system", "content": self.system}]
        k = self.cfg.steps_in_context
        start = max(0, len(self.history) - k)
        first = prompts.FIRST_USER
        if start > 0:
            first += "\n" + prompts.WINDOW_NOTE.format(last_hidden=start)
        if not self.history:
            msgs.append({"role": "user", "content": first + "\n\n" + self._status(turn)})
            return msgs
        msgs.append({"role": "user", "content": first})
        for i in range(start, len(self.history)):
            step = self.history[i]
            msgs.append({"role": "assistant", "content": step["response"]})
            if len(self.history) - i > self.cfg.observation_steps_in_context:
                obs = "Observation: <Done>"
            else:
                obs = f"Observation:\n```\n{step['observation']}\n```"
            if i == len(self.history) - 1:
                obs += "\n\n" + self._status(turn)
            msgs.append({"role": "user", "content": obs})
        return msgs

    # ------------------------------------------------------------------ action

    def _check_args(self, name: str, args: Dict[str, Any]) -> Optional[str]:
        if name == SUBMIT:
            ck = args.get("checkpoint")
            if not isinstance(ck, str) or ck not in self.checkpoints:
                return f"checkpoint must be one of: {', '.join(sorted(self.checkpoints))}"
            return None
        spec = self.registry.get(name)
        unknown = sorted(set(args) - set(spec.usage))
        if unknown:
            return f"unknown arguments {unknown}; {name} takes {sorted(spec.usage)}"
        missing = sorted(set(spec.usage) - set(args) - set(spec.optional))
        if missing:
            return f"missing arguments {missing}"
        for k, v in args.items():
            if isinstance(v, str) and len(v) > self.cfg.max_arg_chars:
                return (
                    f"argument {k!r} has {len(v)} characters, the limit is {self.cfg.max_arg_chars}. "
                    "You may not write data yourself."
                )
            if isinstance(v, list) and sum(len(str(x)) for x in v) > self.cfg.max_arg_chars:
                return f"argument {k!r} is longer than {self.cfg.max_arg_chars} characters in total."
        return None

    def _run_tool(self, turn: int, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        spec = self.registry.get(name)
        ctx = ToolContext(
            run_dir=self.run_dir,
            data_dir=self.data_dir,
            gpu_seconds_left=self.cfg.gpu_hours * 3600 - self.gpu_used,
            seed=self.cfg.seed,
            state=self.state,
        )
        t0 = time.time()
        try:
            res = spec.fn(ctx, **args)
            if not isinstance(res, ToolResult):
                raise TypeError(f"tool {name} returned {type(res).__name__}, not ToolResult")
            status = "ok"
        except ToolError as e:
            res = ToolResult(observation=f"ToolError: {e.message}", gpu_seconds=e.gpu_seconds)
            status = "error"
        except Exception as e:  # a bug in the tool, shown to the agent and logged
            res = ToolResult(observation=f"ToolCrash: {type(e).__name__}: {e}")
            status = "crash"
        self.gpu_used += max(0.0, float(res.gpu_seconds))
        for k, v in res.artifacts.items():
            if k == "checkpoint" or k.startswith("checkpoint"):
                self.checkpoints.add(v)
        row = {
            "turn": turn + 1,
            "tool": name,
            "args": args,
            "gpu_seconds": float(res.gpu_seconds),
            "metrics": dict(res.metrics),
            "artifacts": dict(res.artifacts),
            "status": status,
            "tool_wall_seconds": round(time.time() - t0, 3),
        }
        self.ledger.append(row)
        with open(self.run_dir / "ledger.jsonl", "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return {"observation": truncate(res.observation, self.cfg.max_observation_chars), "row": row}

    # ------------------------------------------------------------------ run

    def run(self) -> Outcome:
        t_start = time.time()
        (self.run_dir / "system_prompt.txt").write_text(self.system)
        tools = set(self.registry.names()) | {SUBMIT}
        submitted, note, reason = BASE, "", "turns exhausted"
        turns_run = 0
        stop: Optional[str] = None
        while True:
            if stop is None:
                if turns_run >= self.cfg.max_turns:
                    stop = "turns exhausted"
                elif time.time() - t_start > self.cfg.max_wall_seconds:
                    stop = "wall clock exhausted"
                elif self.gpu_used >= self.cfg.gpu_hours * 3600:
                    stop = "gpu budget exhausted"
                if stop is not None:
                    reason = stop
                    if not self.cfg.final_submit_turn:
                        break
            # The final turn accepts only Submit, and every path out of it breaks.
            final = stop is not None
            valid = {SUBMIT} if final else tools
            msgs = self._messages(turns_run)
            if final:
                msgs[-1] = dict(msgs[-1])
                msgs[-1]["content"] += "\n\n" + prompts.FINAL_TURN.format(reason=stop)
            entries, text, attempts, msgs = self._ask(msgs, valid)
            turns_run += 1
            (self.run_dir / "prompts" / f"turn_{turns_run:03d}.json").write_text(
                json.dumps(msgs, ensure_ascii=False, indent=1)
            )
            record: Dict[str, Any] = {"turn": turns_run, "final_turn": final, "attempts": attempts}
            if entries is None:
                reason = stop or "no valid response after retries"
                self._trace(record)
                break
            record["entries"] = entries
            action = entries["Action"]
            try:
                args = parse_action_input(entries["Action Input"])
                err = self._check_args(action, args)
            except FormatError as e:
                args, err = {}, str(e)
            record["action"], record["args"] = action, args
            if err:
                observation = f"ActionInputError: {err}"
                record["observation"] = observation
                self.history.append({"response": text, "observation": observation})
                self._trace(record)
                if final:
                    break
                continue
            if action == SUBMIT:
                submitted, note = args["checkpoint"], str(args.get("note", ""))
                reason = "submitted" if not final else f"submitted after {stop}"
                record["observation"] = "<run ended>"
                self._trace(record)
                break
            out = self._run_tool(turns_run - 1, action, args)
            record["observation"], record["ledger_row"] = out["observation"], out["row"]
            # the clean response, without reasoning, goes back into context
            self.history.append({"response": text, "observation": out["observation"]})
            self._trace(record)
        outcome = Outcome(
            submitted=submitted,
            reason=reason,
            turns=turns_run,
            gpu_seconds=round(self.gpu_used, 1),
            format_errors=self.format_errors,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            wall_seconds=round(time.time() - t_start, 1),
            submit_note=note,
        )
        (self.run_dir / "outcome.json").write_text(json.dumps(asdict(outcome), indent=2))
        return outcome

    def _ask(self, msgs, valid):
        """Call the model until it returns a parseable response naming a valid
        action, at most ``max_format_retries`` times, as MLAgentBench does."""
        attempts: List[Dict[str, Any]] = []
        text = ""
        for _ in range(self.cfg.max_format_retries):
            comp = self.llm.complete(msgs)
            self.prompt_tokens += comp.prompt_tokens
            self.completion_tokens += comp.completion_tokens
            text, think = split_think(comp.text)
            attempts.append({"text": comp.text, "reasoning": (comp.reasoning + "\n" + think).strip()})
            try:
                entries = parse_entries(text, self.cfg.entries)
                action = entries["Action"].strip().strip("`*").strip()
                if action not in valid:
                    raise FormatError(f"unknown action {action!r}")
                entries["Action"] = action
                return entries, text, attempts, msgs
            except FormatError as e:
                self.format_errors += 1
                msgs = msgs + [
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": prompts.FORMAT_RETRY.format(
                            error=e, entries=", ".join(self.cfg.entries), tools=", ".join(sorted(valid))
                        ),
                    },
                ]
        return None, text, attempts, msgs

    def _trace(self, record: Dict[str, Any]) -> None:
        with open(self.run_dir / "trace.jsonl", "a") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
