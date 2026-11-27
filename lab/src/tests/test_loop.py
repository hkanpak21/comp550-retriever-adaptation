"""Tests for the agent loop, with a scripted model and the stub tools.

Run from lab/src:  python3 -m pytest tests -q   (or python3 -m unittest discover tests)
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pager.llm import Scripted
from pager.loop import Loop, LoopConfig
from pager.parse import FormatError, parse_action_input, parse_entries, split_think
from pager.stub_tools import registry


def resp(action: str, args: dict, plan: str = "1. baseline 2. adapt") -> str:
    return (
        "Reflection: none yet\n"
        f"Research Plan and Status: {plan}\n"
        "Fact Check: nothing confirmed\n"
        "Thought: next step\n"
        f"Action: {action}\n"
        f"Action Input: {json.dumps(args)}\n"
    )


def run(responses, **cfg):
    d = Path(tempfile.mkdtemp())
    llm = Scripted(responses)
    loop = Loop(LoopConfig(problem="Adapt the encoder.", **cfg), registry, llm, d / "run", d / "data")
    return loop, loop.run(), llm, d / "run"


class ParseTest(unittest.TestCase):
    def test_markdown_think_and_fake_observation(self):
        text = (
            "<think>let me think</think>\n**Reflection:** ok\n### Research Plan and Status: plan\n"
            "Fact Check: none\nThought: go\n**Action:** Inspect Corpus\n"
            "Action Input: ```json\n{}\n```\nObservation: I imagine 3 docs"
        )
        clean, think = split_think(text)
        self.assertEqual(think, "let me think")
        e = parse_entries(clean)
        self.assertEqual(e["Action"].strip("* "), "Inspect Corpus")
        self.assertEqual(parse_action_input(e["Action Input"]), {})

    def test_missing_entry(self):
        with self.assertRaises(FormatError):
            parse_entries("Thought: x\nAction: y")


class LoopTest(unittest.TestCase):
    def test_full_run_submits_trained_checkpoint(self):
        script = [
            resp("Inspect Corpus", {}),
            resp("Build Validation Set", {"size": 100, "query_style": "short factual questions"}),
            resp("Synthesize Pairs", {"n_pairs": 2000, "query_style": "short factual questions"}),
            resp("Train Encoder", {"pairs": "pairs-001", "init": "base", "method": "lora",
                                   "lr": 1e-4, "epochs": 1, "batch_size": 64}),
            resp("Evaluate", {"checkpoint": "ckpt-001", "validation_set": "val-001"}),
            resp("Submit", {"checkpoint": "ckpt-001", "note": "best on val"}),
        ]
        loop, out, llm, d = run(script)
        self.assertEqual(out.submitted, "ckpt-001")
        self.assertEqual(out.reason, "submitted")
        self.assertEqual(out.turns, 6)
        self.assertEqual(len(loop.ledger), 5)
        self.assertAlmostEqual(out.gpu_seconds, 90 + 100 + 300 + 240, places=1)
        self.assertTrue((d / "trace.jsonl").exists() and (d / "outcome.json").exists())
        # The ledger reaches the prompt.
        self.assertIn("ckpt-001", llm.calls[-1][-1]["content"])

    def test_format_retry_then_success(self):
        loop, out, llm, _ = run(["no format at all", resp("Submit", {"checkpoint": "base", "note": "x"})])
        self.assertEqual(out.format_errors, 1)
        self.assertEqual(out.submitted, "base")
        self.assertEqual(out.turns, 1)

    def test_long_argument_refused(self):
        long = "q" * 600
        loop, out, llm, _ = run([
            resp("Build Validation Set", {"size": 100, "query_style": long}),
            resp("Submit", {"checkpoint": "base", "note": "x"}),
        ])
        self.assertEqual(loop.ledger, [])
        self.assertIn("You may not write data yourself", loop.history[0]["observation"])

    def test_unknown_checkpoint_refused(self):
        loop, out, llm, _ = run([
            resp("Submit", {"checkpoint": "ckpt-999", "note": "x"}),
            resp("Submit", {"checkpoint": "base", "note": "x"}),
        ])
        self.assertEqual(out.turns, 2)
        self.assertEqual(out.submitted, "base")

    def test_budget_exhaustion_gives_one_submit_turn(self):
        train = resp("Train Encoder", {"pairs": "p", "init": "base", "method": "full",
                                       "lr": 1e-4, "epochs": 10, "batch_size": 64})
        loop, out, llm, _ = run([train, resp("Submit", {"checkpoint": "ckpt-001", "note": "x"})],
                                gpu_hours=1.0)
        self.assertEqual(out.reason, "submitted after gpu budget exhausted")
        self.assertEqual(out.submitted, "ckpt-001")
        self.assertIn("Your only allowed action is Submit", llm.calls[-1][-1]["content"])

    def test_turn_cap(self):
        loop, out, llm, _ = run([resp("Inspect Corpus", {})], max_turns=4)
        # Four tool turns, then the final turn, where Inspect Corpus is refused.
        self.assertEqual(len(loop.ledger), 4)
        self.assertEqual(out.submitted, "base")
        self.assertEqual(out.reason, "turns exhausted")

    def test_context_window(self):
        loop, out, llm, _ = run([resp("Inspect Corpus", {})] * 6
                                + [resp("Submit", {"checkpoint": "base", "note": "x"})])
        last = llm.calls[-1]
        self.assertEqual(sum(m["role"] == "assistant" for m in last), 3)
        self.assertIn("Steps 1 to 3 are no longer shown", last[1]["content"])
        self.assertIn("6 | Inspect Corpus", last[-1]["content"])


if __name__ == "__main__":
    unittest.main()
