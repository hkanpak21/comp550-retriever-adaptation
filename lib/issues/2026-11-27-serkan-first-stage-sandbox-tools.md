---
slug: 2026-11-27-serkan-first-stage-sandbox-tools
opened: 2026-11-27
assignee: serkan
status: open
raised_by: halil
closed_by:
source: lib/meetings/2026-11-12-kanpak-gugul.md
---

# First-stage sandbox tools behind the agent loop

## What this is

The meeting of 2026-11-12 split the small-model suite in two. Halil lays down
the agent loop, and Serkan writes the sandbox tools, the data conditions and
the choice of decoder. The loop is now in `lab/src/pager/`, and its design and
its contract with the tools are in `lab/src/pager/README.md`. It follows the
research agent of MLAgentBench (Huang et al., ICML 2024) with seven changes
listed there. The most important is that the loop writes a ledger of every
tool call itself instead of having a second model summarize the steps.

The loop runs end to end against stub tools in `lab/src/pager/stub_tools.py`
and against a scripted model. Every number the stubs return is fake. The nine
tests in `lab/src/tests/test_loop.py` pass, and `lab/jobs/agent-loop-smoke.sh`
runs a seven-turn scripted run. No real model has been called yet.

A tool is a Python function registered with `@registry.tool(name, description,
usage, returns)`. It receives a `ToolContext` with the run directory, the data
directory, the GPU seconds left, the seed and a state dict shared by all
tools. It returns a `ToolResult` with the observation text, the GPU seconds it
used, metrics for the ledger and artifact ids. It raises `ToolError` for a bad
argument or a recoverable failure. A tool reports GPU time for failed calls
too, refuses a call it estimates would overrun the budget, keeps its
observation to a few hundred words, and names every checkpoint it makes under
an artifact key starting with `checkpoint`, because the loop accepts only
those ids at Submit.

The stubs propose six tools: Inspect Corpus, Sample Documents, Build
Validation Set, Synthesize Pairs, Train Encoder and Evaluate. Their names and
arguments are a starting point. Serkan decides the real set, as long as it
covers inspecting the data, enriching it, training the encoder and scoring
checkpoints, which is the coverage the meeting asked for.

Work for Serkan, in the order the loop needs it:

1. Replace the stub bodies with real ones in a new registry module, for
   example `lab/src/pager/track1_tools.py`, and point the job's `tools:` key
   at it. The loop needs no change for this.
2. Fix the decoder for Build Validation Set and Synthesize Pairs, and measure
   the GPU cost per call on the H100 so the budget in the job config is
   realistic.
3. Write the problem text for each data condition (raw corpus only, corpus
   with example queries, corpus with some labelled pairs) under
   `lab/jobs/problems/`. `track1-raw.md` is a draft.
4. Decide with Halil the first models and their providers, then run one real
   model on the smoke config with the real tools. The loop's open-model
   handling (`<think>` blocks, markdown around entry names) was tested only on
   scripted text.

A change to the loop itself (prompt wording, context window, ledger columns)
goes through Halil, so that every run's prompt stays fixed by a commit.

## What closes it

A real run of one model with the real Track 1 tools, from the first turn to
Submit, whose run directory is under `lab/results/` and whose submitted
checkpoint has been scored once on the held-out set.

## Where it touches

lab/src/pager/
lab/jobs/agent-loop-smoke.yaml
lab/jobs/agent-loop-example-qwen.yaml
lab/jobs/problems/track1-raw.md
