"""The contract between the loop and the sandbox tools.

A sandbox tool is a plain Python function decorated with ``@tool``. The loop
renders every registered tool into the agent's prompt from the decorator's
fields, parses the agent's JSON argument object, checks it against ``usage``,
calls the function, and charges the GPU seconds the function reports.

The tool author owns what happens inside the function. The loop owns the
prompt, the budget, the ledger and the trace.
"""

from __future__ import annotations

import dataclasses
import inspect
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


class ToolError(Exception):
    """Raised by a tool for a bad argument or a recoverable failure.

    The message is shown to the agent as the observation. Set ``gpu_seconds``
    when the tool had already spent GPU time before it failed, because a failed
    run is charged like a successful one.
    """

    def __init__(self, message: str, gpu_seconds: float = 0.0):
        super().__init__(message)
        self.message = message
        self.gpu_seconds = gpu_seconds


@dataclass
class ToolResult:
    """What a tool hands back to the loop.

    observation   text the agent reads next turn. Keep it short and factual,
                  a few hundred words at most. The loop truncates anything
                  longer than ``max_observation_chars`` (head and tail kept).
    gpu_seconds   GPU wall-clock seconds this call consumed. Charged against
                  the run's budget whether or not the result was good.
    metrics       numbers worth putting in the ledger, for example
                  {"val_mrr": 0.41}. Flat dict of str to float or int.
    artifacts     ids of things the call produced, for example
                  {"checkpoint": "ckpt-003"} or {"pairs": "pairs-002"}.
                  The agent refers to these ids in later calls.
    """

    observation: str
    gpu_seconds: float = 0.0
    metrics: Dict[str, float] = field(default_factory=dict)
    artifacts: Dict[str, str] = field(default_factory=dict)


@dataclass
class ToolContext:
    """What the loop hands to every tool call.

    run_dir           this run's directory. Write artifacts under
                      ``run_dir / "artifacts"``.
    data_dir          the read-only input data for this run.
    gpu_seconds_left  remaining budget at call time. A tool that can estimate
                      its cost should refuse with ToolError when the estimate
                      exceeds this, and should stop early rather than overrun.
    seed              the run's seed, for reproducible sampling and training.
    state             a dict shared by all tools across the run, for handles
                      such as the current index or the registry of checkpoints.
    """

    run_dir: Path
    data_dir: Path
    gpu_seconds_left: float
    seed: int
    state: Dict[str, Any]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    usage: Dict[str, str]
    returns: str
    fn: Callable[..., ToolResult]
    optional: tuple = ()

    def prompt_block(self) -> str:
        """Render the tool the way MLAgentBench renders its actions."""
        args = ",\n    ".join(f'"{k}": [{v}]' for k, v in self.usage.items())
        body = f"{{\n    {args}\n  }}" if args else "{}"
        return (
            f"- {self.name}: {self.description}\n"
            f"  Usage:\n"
            f"  ```\n"
            f"  Action: {self.name}\n"
            f"  Action Input: {body}\n"
            f"  Observation: [{self.returns}]\n"
            f"  ```"
        )


class Registry:
    """An ordered set of tools. One registry per experimental condition."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}

    def tool(
        self,
        name: str,
        description: str,
        usage: Dict[str, str],
        returns: str,
    ) -> Callable[[Callable[..., ToolResult]], Callable[..., ToolResult]]:
        """Decorator. ``usage`` maps each argument name to a one-line
        description that includes its type and range, for example
        ``{"lr": "float, learning rate, 1e-6 to 1e-3"}``. Arguments that have a
        default in the function signature are optional for the agent."""

        def wrap(fn: Callable[..., ToolResult]) -> Callable[..., ToolResult]:
            if name in self._tools:
                raise ValueError(f"tool {name!r} registered twice")
            params = list(inspect.signature(fn).parameters.values())
            if not params or params[0].name != "ctx":
                raise TypeError(f"tool {name!r}: first parameter must be ctx")
            sig_args = {p.name for p in params[1:]}
            if set(usage) != sig_args:
                raise TypeError(
                    f"tool {name!r}: usage keys {sorted(usage)} do not match "
                    f"function arguments {sorted(sig_args)}"
                )
            optional = tuple(
                p.name for p in params[1:] if p.default is not inspect.Parameter.empty
            )
            self._tools[name] = ToolSpec(name, description, usage, returns, fn, optional)
            return fn

        return wrap

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    def names(self) -> List[str]:
        return list(self._tools)

    def specs(self) -> List[ToolSpec]:
        return list(self._tools.values())

    def without(self, *names: str) -> "Registry":
        """A copy with some tools removed, for ablation conditions."""
        r = Registry()
        r._tools = {k: v for k, v in self._tools.items() if k not in names}
        return r


def result_to_dict(r: ToolResult) -> Dict[str, Any]:
    return dataclasses.asdict(r)
