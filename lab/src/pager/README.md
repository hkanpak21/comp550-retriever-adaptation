# Pager, first stage: the agent loop

This package is the loop for the small-model suite agreed on 2026-11-12. An
agent of about 30B parameters chooses among a fixed set of sandbox tools, sets
their arguments, reads what they return and decides again, until it submits an
encoder checkpoint or runs out of budget. The agent writes no code. Every
intervention it can make is a tool, and the tools cover inspecting the data,
enriching it with a fixed decoder, tuning the encoder and scoring checkpoints.

## Where the loop comes from

The loop is the research agent of MLAgentBench (Huang, Vora, Liang and
Leskovec, ICML 2024), read from `MLAgentBench/agents/agent_research.py` in
`snap-stanford/MLAgentBench`. Three parts carry over unchanged in substance.
The response format has six entries (Reflection, Research Plan and Status,
Fact Check, Thought, Action, Action Input), and the Research Plan and Status
entry is the agent's own memory, rewritten every turn. The prompt shows only
the last three steps, which is the MLAgentBench default for both
`max_steps_in_context` and `max_observation_steps_in_context`. An invalid
response is retried up to five times with the format error appended.

MLAgentBench is a published, defended design that gives a comparator for the
paper, and its text format works with any chat endpoint, including providers
whose function calling is unreliable for open models.

## What changed, and why

1. A ledger replaces the research log. MLAgentBench's `--retrieval` option
   has a second model summarize every step into a log the agent can search.
   Here the loop writes one row per tool call from what the tool returned
   (arguments, GPU minutes, metrics, artifact ids, status) and shows the
   newest 40 rows in every prompt. No second model runs, so nothing in a run
   is hidden from analysis, which is the reason subagents were ruled out.
2. Long observations are cut, head and tail kept, at 5,000 characters, which
   is the threshold at which MLAgentBench summarizes with a model instead.
3. The budget is GPU time. Each tool reports the GPU seconds it used and the
   loop charges them, for failed calls and regressions as well. The agent's
   own tokens are not charged but are logged. A turn cap (50 by default) and
   a wall-clock cap stop runaway runs, and the paper need not discuss them.
   Whether the agent sees the turn cap is a config flag, `show_turn_cap`.
4. When the GPU budget, the turns or the clock run out, the agent gets one
   last turn in which Submit is the only valid action. Without it, a run that
   overspends by one call would lose every checkpoint it trained. If that turn
   fails too, the frozen encoder (`base`) is submitted.
5. String and list arguments longer than 500 characters are refused. This
   enforces the rule that the agent does not write queries, labels or
   documents itself, while still allowing a one-sentence query style for the
   decoder.
6. A reasoning trace from a thinking model (`<think>` blocks or the
   provider's reasoning field) is stored in the trace and never fed back into
   the prompt.
7. Submit is a loop action, and it accepts only `base` or a checkpoint id that
   some tool returned. The agent never sees the held-out score.

## Files

| File | Role |
| --- | --- |
| `tools.py` | The contract: `Registry`, `@registry.tool`, `ToolContext`, `ToolResult`, `ToolError` |
| `loop.py` | The loop, the ledger, the budget and the trace |
| `prompts.py` | Every word of the prompt, so that a commit fixes the prompt |
| `parse.py` | Parsing of the six entries and of the JSON argument object |
| `llm.py` | A chat-completions client with only the standard library, and a scripted client for tests |
| `stub_tools.py` | Fake tools with the proposed first-stage names. Every number in them is fake |
| `__main__.py` | `python -m pager --config <job>.yaml --run-dir <dir>` |

## The tool contract

A tool is a function whose first parameter is `ctx` and whose other
parameters are the arguments the agent sets. The decorator gives the name the
agent types, a one-line description, a `usage` line per argument with its type
and range, and a description of the observation. The loop rejects a
registration whose `usage` keys differ from the function's parameters, and an
argument with a default is optional for the agent.

```python
from pager.tools import Registry, ToolContext, ToolError, ToolResult

registry = Registry()

@registry.tool(
    name="Train Encoder",
    description="Contrastive tuning of the encoder on a pair set. Uses the GPU.",
    usage={"pairs": "str, a pair set id", "epochs": "int, 1 to 10"},
    returns="checkpoint id and a summary of the loss curve",
)
def train_encoder(ctx: ToolContext, pairs: str, epochs: int) -> ToolResult:
    if pairs not in ctx.state.get("pair_sets", {}):
        raise ToolError(f"unknown pair set {pairs}")
    ...  # train, write under ctx.run_dir / "artifacts"
    return ToolResult(
        observation="ckpt-004 trained, loss 1.92 to 0.61 over 3 epochs",
        gpu_seconds=1840.0,
        metrics={"final_loss": 0.61},
        artifacts={"checkpoint": "ckpt-004"},
    )
```

The loop guarantees five things to a tool. Arguments arrive already checked
for unknown and missing keys and for length. `ctx.gpu_seconds_left` is the
budget at call time. `ctx.state` is one dict shared by all tools for the whole
run. `ctx.seed` is the run's seed, and Python's `random` is seeded with it
before the first turn. An exception other than `ToolError` is caught, shown to
the agent as a crash and logged with status `crash`, so the run continues.

A tool owes the loop four things. It reports the GPU seconds it used,
including the time spent before a failure (`ToolError(msg, gpu_seconds=...)`).
It refuses a call whose estimated cost exceeds the budget left. It returns an
observation of a few hundred words at most. It names every checkpoint it
creates under an artifact key that starts with `checkpoint`, because that is
how the loop learns which ids Submit may accept.

## Running

From `lab/src`, with Python 3.9 or later and PyYAML:

```bash
python3 -m unittest discover tests
```

```bash
../jobs/agent-loop-smoke.sh
```

The smoke job replays seven scripted responses against the stub tools and
writes a run directory to `lab/results/agent-loop-smoke/`. A real run uses a
config like `lab/jobs/agent-loop-example-qwen.yaml`, which reads the API key
from the environment variable it names.

A run directory holds `config.yaml`, `system_prompt.txt`, one file per turn
under `prompts/` with the exact messages sent, `trace.jsonl` with every
response, reasoning trace, parsed action and observation, `ledger.jsonl`,
`outcome.json` and the tools' `artifacts/`.

## Open

- The model list for the suite, and the provider for each model.
- The real tools, their argument ranges, and the GPU cost of each.
- Whether the agent sees the turn cap. The default is that it does.
- The data conditions (raw corpus only, corpus with example queries, corpus
  with a few labelled pairs). Each is a problem text under `lab/jobs/problems/`
  and possibly a different registry. The loop does not change.
- The loop has run only against the scripted client. No real model has been
  called through `OpenAICompatible` yet.
