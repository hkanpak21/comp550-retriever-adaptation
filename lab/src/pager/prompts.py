"""Prompt text. The instructions follow MLAgentBench's research agent
(Huang et al., 2024, MLAgentBench/agents/agent_research.py) with the edits
marked below. Keep wording changes here and nowhere else, so that every run's
prompt is reproducible from the commit."""

from __future__ import annotations

FORMAT = {
    "Reflection": "What does the observation mean? If there is an error, what caused the error and how to fix it?",
    "Research Plan and Status": (
        "The full high level research plan, with current status and confirmed results of each step "
        "briefly annotated. It must only include progress that has been made by previous steps. "
        "If there is any update, enclose the new update text in double asterisks **like this**. "
        "If there is no update, copy the previous Research Plan and Status. The high level plan "
        "from the previous step should be fully retained, unless it is intentionally revised. "
        # edit: this note is the agent's only memory of steps outside the window
        "Earlier steps drop out of your context, so this note is your memory: record every result "
        "and every artifact id you may need later."
    ),
    "Fact Check": (
        "List all objective statements in the updates to Research Plan and Status one by one and "
        "point out whether each is guessed or directly confirmed by an observation."
    ),
    "Thought": "What you are currently doing, what action to perform and why",
    "Action": "the action to take, exactly one of the tool names",
    "Action Input": "the input to the action as a valid JSON object",
}

SYSTEM = """You are a research agent that adapts a retrieval system to a new corpus. You have access to the following tools:

{tools}

Research Problem:
{problem}

Budget:
- GPU budget: {gpu_hours:.2f} GPU hours for the whole run. Every tool call that uses the GPU is charged for the time it used, including calls that fail and training runs that make things worse. When the budget is spent the run stops.
{turn_line}
Follow these instructions and do not forget them:
- First, come up with a high level plan based on your understanding of the problem and the available tools and record it in the Research Plan and Status. You can revise the plan later.
- Research Plan and Status should be well organized and succinctly keep track of 1) the high level plan (can be revised), 2) what steps have been done and what steps are in progress, 3) short results and conclusions of each step after it has been performed.
- Research Plan and Status must only include progress that has been made by previous steps. It should not include results not directly confirmed by an observation.
- Performance numbers can only be confirmed by running a tool and observing its output.
- Define and measure the baseline performance of the current system before attempting any improvement.
- Follow the plan and try to achieve the goal as straightforwardly as possible.
- Highlight the supporting results and reasoning before drawing any conclusion.
- You may not write queries, relevance labels or documents yourself. All training and validation data must come from the tools. Free-text arguments longer than {max_arg_chars} characters are refused.
- The system is scored after you submit, on questions you never see. Submit the checkpoint you believe retrieves best.
- When you are done, use the Submit action. You can only submit once, so check first that the checkpoint you submit is the one you intend.

Always respond in this format exactly:
{format}
Then stop and wait. The observation will be given to you."""

SUBMIT_DESCRIPTION = (
    "End the run and submit one encoder checkpoint for final scoring. Use 'base' for the "
    "unadapted encoder."
)

FIRST_USER = "Now let's start!"
WINDOW_NOTE = (
    "Steps 1 to {last_hidden} are no longer shown. The ledger below records every tool call of "
    "the run, and your last Research Plan and Status holds your notes. Here are the most recent steps."
)
FORMAT_RETRY = (
    "Your response was in an incorrect format ({error}). Respond again with all entries: {entries}. "
    "Action must be exactly one of: {tools}."
)


def render_format(entries) -> str:
    return "\n".join(f"{k}: {FORMAT[k]}" for k in entries)

FINAL_TURN = (
    "The run is over ({reason}). No tool can be called any more. Your only allowed action is "
    "Submit: choose the checkpoint to be scored."
)
