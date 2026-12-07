"""Unit tests for the universal 8-tool sandbox and Track 2 Mem-Gallery integration."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from pager.llm import Scripted
from pager.loop import Loop, LoopConfig
from pager.sandbox_tools import registry, track2_registry
from pager.tools import ToolContext, ToolError


def _make_synthetic_corpus(data_dir: Path) -> None:
    rows = []
    for i in range(30):
        rows.append(
            {
                "global_id": f"sc1::T_{i:03d}",
                "unit_id": f"T_{i:03d}",
                "modality": "text",
                "scenario": "robotics" if i % 2 == 0 else "botany",
                "content": (
                    f"User: Tell me about autonomous surgical robotics system number {i} and sensor fusion.\n"
                    f"Assistant: Detailed robotics architecture discussion {i} covering actuators, vision, and safety. "
                    + ("extra legal and technical words " * 35 if i == 0 else "")
                ),
            }
        )
    for j in range(15):
        rows.append(
            {
                "global_id": f"sc1::IMG_{j:03d}",
                "unit_id": f"IMG_{j:03d}",
                "modality": "image",
                "scenario": "robotics" if j % 2 == 0 else "botany",
                "image_path": f"images/sc1/IMG_{j:03d}.jpg",
                "caption": f"Photo {j} of a greenhouse orchid plant and botanical research lab bench.",
            }
        )
    with open(data_dir / "corpus.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class SandboxToolsTest(unittest.TestCase):
    def setUp(self):
        self._prev_mode = os.environ.get("PAGER_BACKEND_MODE")
        os.environ["PAGER_BACKEND_MODE"] = "mock"
        self.tmp = Path(tempfile.mkdtemp())
        self.run_dir = self.tmp / "run"
        self.data_dir = self.tmp / "data"
        (self.run_dir / "artifacts").mkdir(parents=True)
        self.data_dir.mkdir(parents=True)
        _make_synthetic_corpus(self.data_dir)
        self.ctx = ToolContext(
            run_dir=self.run_dir,
            data_dir=self.data_dir,
            gpu_seconds_left=3600.0,
            seed=42,
            state={},
        )

    def tearDown(self):
        if self._prev_mode is None:
            os.environ.pop("PAGER_BACKEND_MODE", None)
        else:
            os.environ["PAGER_BACKEND_MODE"] = self._prev_mode

    def test_registry_has_all_8_tools_and_track2_omits_chunking(self):
        self.assertEqual(
            registry.names(),
            [
                "Inspect Corpus",
                "Sample Documents",
                "Chunk Corpus",
                "Probe Retrieval",
                "Build Validation Set",
                "Synthesize Pairs",
                "Train Encoder",
                "Evaluate",
            ],
        )
        self.assertNotIn("Chunk Corpus", track2_registry.names())
        self.assertEqual(len(track2_registry.names()), 7)

    def test_all_eight_tools_and_val_train_isolation(self):
        # 1. Inspect Corpus
        r1 = registry.get("Inspect Corpus").fn(self.ctx)
        self.assertIn("units=45", r1.observation)
        self.assertEqual(r1.gpu_seconds, 0.0)

        # 2. Sample Documents (filtered)
        r2 = registry.get("Sample Documents").fn(self.ctx, n=2, filter="modality=image")
        self.assertIn("modality=image", r2.observation)

        # 3. Chunk Corpus (preserves images, splits long text unit 0)
        r3 = registry.get("Chunk Corpus").fn(self.ctx, chunk_size=64, overlap=16)
        self.assertEqual(r3.artifacts["corpus"], "corpus-001")
        self.assertGreater(r3.metrics["n_units"], 45.0)
        # Ensure image units were preserved intact
        chunked_rows = [
            json.loads(line)
            for line in (self.run_dir / "artifacts" / "corpus-001.jsonl").read_text().splitlines()
            if line.strip()
        ]
        img_rows = [r for r in chunked_rows if r["modality"] == "image"]
        self.assertEqual(len(img_rows), 15)

        # 4. Probe Retrieval (dense + hybrid alpha_lexical)
        r4 = registry.get("Probe Retrieval").fn(
            self.ctx, query="greenhouse orchid plant", checkpoint="base", top_k=3, alpha_lexical=0.5
        )
        self.assertIn("IMG_", r4.observation)
        self.assertGreater(r4.gpu_seconds, 0.0)

        # 5. Build Validation Set
        r5 = registry.get("Build Validation Set").fn(
            self.ctx, size=20, query_style="short user question", modality="all"
        )
        self.assertEqual(r5.artifacts["validation_set"], "val-001")
        self.assertGreater(r5.gpu_seconds, 0.0)
        val_rows = [
            json.loads(line)
            for line in (self.run_dir / "artifacts" / "val-001.jsonl").read_text().splitlines()
            if line.strip()
        ]
        val_targets = {r["target_global_id"] for r in val_rows}

        # 6. Synthesize Pairs (must exclude val_targets, even when oversampling > pool)
        r6 = registry.get("Synthesize Pairs").fn(
            self.ctx,
            n_pairs=60,
            query_style="concise retrieval query",
            modality="all",
            hard_negatives=True,
        )
        self.assertEqual(r6.artifacts["pairs"], "pairs-001")
        pair_rows = [
            json.loads(line)
            for line in (self.run_dir / "artifacts" / "pairs-001.jsonl").read_text().splitlines()
            if line.strip()
        ]
        self.assertEqual(len(pair_rows), 60)
        train_targets = {r["target_global_id"] for r in pair_rows}
        self.assertTrue(val_targets.isdisjoint(train_targets))
        for pr in pair_rows:
            self.assertTrue(all(neg not in val_targets for neg in pr.get("hard_negative_ids", [])))

        # 7. Train Encoder (also verify unambiguous typo normalization pair_001 -> pairs-001)
        r7 = registry.get("Train Encoder").fn(
            self.ctx,
            pairs="pair_001",
            init="base",
            method="lora",
            lr=2e-4,
            epochs=2,
            batch_size=16,
            use_memory_queue=True,
        )
        self.assertEqual(r7.artifacts["checkpoint"], "ckpt-001")
        self.assertGreater(r7.gpu_seconds, 0.0)

        # 8. Evaluate (dense-only via eval.retrieval and hybrid via alpha_lexical; test val_001 -> val-001)
        r8_dense = registry.get("Evaluate").fn(
            self.ctx, checkpoint="ckpt_001", validation_set="val_001", alpha_lexical=0.0
        )
        self.assertIn("MRR=", r8_dense.observation)
        self.assertIn("val_mrr", r8_dense.metrics)

        r8 = registry.get("Evaluate").fn(
            self.ctx, checkpoint="ckpt-001", validation_set="val-001", alpha_lexical=0.2
        )
        self.assertIn("MRR=", r8.observation)
        self.assertIn("val_mrr", r8.metrics)

    def test_budget_overrun_refused(self):
        tight_ctx = ToolContext(
            run_dir=self.run_dir,
            data_dir=self.data_dir,
            gpu_seconds_left=0.5,
            seed=0,
            state={},
        )
        with self.assertRaises(ToolError):
            registry.get("Build Validation Set").fn(
                tight_ctx, size=20, query_style="short question", modality="all"
            )

    def test_end_to_end_loop_on_real_memgallery_corpus(self):
        memgallery_dir = Path(__file__).resolve().parents[2] / "data" / "mem_gallery"
        if not (memgallery_dir / "corpus.jsonl").exists():
            self.skipTest("mem_gallery corpus.jsonl not present")

        def resp(action: str, args: dict) -> str:
            return (
                "Reflection: ok\n"
                "Research Plan and Status: inspect -> val -> baseline -> synth -> train -> eval -> submit\n"
                "Fact Check: confirmed\n"
                "Thought: next step\n"
                f"Action: {action}\n"
                f"Action Input: {json.dumps(args)}\n"
            )

        llm = Scripted(
            [
                resp("Inspect Corpus", {}),
                resp("Sample Documents", {"n": 2, "filter": "modality=image"}),
                resp("Probe Retrieval", {"query": "robotic hospital", "checkpoint": "base", "top_k": 3}),
                resp("Build Validation Set", {"size": 30, "query_style": "short user question", "modality": "all"}),
                resp("Evaluate", {"checkpoint": "base", "validation_set": "val-001"}),
                resp(
                    "Synthesize Pairs",
                    {"n_pairs": 60, "query_style": "short visual query", "modality": "image", "hard_negatives": True},
                ),
                resp(
                    "Train Encoder",
                    {"pairs": "pairs-001", "init": "base", "method": "lora", "lr": 2e-4, "epochs": 2, "batch_size": 16},
                ),
                resp("Evaluate", {"checkpoint": "ckpt-001", "validation_set": "val-001"}),
                resp("Submit", {"checkpoint": "ckpt-001", "note": "unit test submission"}),
            ]
        )
        loop = Loop(
            LoopConfig(problem="Adapt encoder for Mem-Gallery.", gpu_hours=2.0, max_turns=15, seed=0),
            track2_registry,
            llm,
            self.tmp / "e2e_run",
            memgallery_dir,
        )
        outcome = loop.run()
        self.assertEqual(outcome.submitted, "ckpt-001")
        self.assertEqual(outcome.reason, "submitted")
        self.assertGreater(outcome.gpu_seconds, 0.0)
        self.assertEqual(len(loop.ledger), 8)
        self.assertTrue(all(row["status"] == "ok" for row in loop.ledger), loop.ledger)


if __name__ == "__main__":
    unittest.main()
