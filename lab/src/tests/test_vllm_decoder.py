"""Unit tests for concurrent vLLM DecoderBackend and vLLM cost estimation."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

from pager.backends import DecoderBackend
from pager.sandbox_tools import _estimate_decode_cost


class _MockVLLMHandler(BaseHTTPRequestHandler):
    server_version = "MockVLLM/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        if not self.path.endswith("/chat/completions"):
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        self.server.seen_models.append(payload.get("model"))  # type: ignore[attr-defined]
        self.server.seen_max_tokens.append(payload.get("max_tokens"))  # type: ignore[attr-defined]

        # Track concurrent in-flight requests
        with self.server.lock:  # type: ignore[attr-defined]
            self.server.in_flight += 1  # type: ignore[attr-defined]
            if self.server.in_flight > self.server.max_in_flight:  # type: ignore[attr-defined]
                self.server.max_in_flight = self.server.in_flight  # type: ignore[attr-defined]
        time.sleep(0.02)
        with self.server.lock:  # type: ignore[attr-defined]
            self.server.in_flight -= 1  # type: ignore[attr-defined]

        content = payload["messages"][0]["content"]
        if isinstance(content, list):
            # Multimodal image message
            reply = "Query: 'Which photo shows the laboratory setup?'"
        elif "UNIT_EMPTY" in content:
            reply = ""
        else:
            # Extract unit marker so we can verify deterministic index ordering
            marker = "unknown"
            for tok in content.split():
                if tok.startswith("UNIT_"):
                    marker = tok
                    break
            reply = f"Query: What happened in {marker}?"

        resp_body = json.dumps(
            {"choices": [{"message": {"content": reply}}]}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp_body)))
        self.end_headers()
        self.wfile.write(resp_body)


class VLLMDecoderTest(unittest.TestCase):
    def setUp(self) -> None:
        self._prev_mode = os.environ.get("PAGER_BACKEND_MODE")
        self._prev_url = os.environ.get("PAGER_DECODER_URL")
        self.tmp = Path(tempfile.mkdtemp())
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _MockVLLMHandler)
        self.server.lock = threading.Lock()  # type: ignore[attr-defined]
        self.server.in_flight = 0  # type: ignore[attr-defined]
        self.server.max_in_flight = 0  # type: ignore[attr-defined]
        self.server.seen_models = []  # type: ignore[attr-defined]
        self.server.seen_max_tokens = []  # type: ignore[attr-defined]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.vllm_url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        if self._prev_mode is None:
            os.environ.pop("PAGER_BACKEND_MODE", None)
        else:
            os.environ["PAGER_BACKEND_MODE"] = self._prev_mode
        if self._prev_url is None:
            os.environ.pop("PAGER_DECODER_URL", None)
        else:
            os.environ["PAGER_DECODER_URL"] = self._prev_url

    def test_concurrent_vllm_preserves_order_and_fallbacks(self) -> None:
        os.environ["PAGER_BACKEND_MODE"] = "real"
        units: List[Dict[str, Any]] = []
        for i in range(10):
            units.append(
                {
                    "global_id": f"sc1::T_{i:03d}",
                    "modality": "text",
                    "scenario": "robotics",
                    "content": f"Log entry UNIT_{i:03d} about sensor calibration.",
                }
            )
        units.append(
            {
                "global_id": "sc1::T_EMPTY",
                "modality": "text",
                "scenario": "robotics",
                "content": "Log entry UNIT_EMPTY should trigger mock fallback.",
            }
        )

        # Include an image unit (with real JPEG if Pillow is available)
        img_rel = "images/test_img.jpg"
        img_abs = self.tmp / img_rel
        img_abs.parent.mkdir(parents=True, exist_ok=True)
        has_pil = False
        try:
            from PIL import Image

            Image.new("RGB", (64, 64), color=(10, 120, 200)).save(img_abs, format="JPEG")
            has_pil = True
        except ImportError:
            pass

        units.append(
            {
                "global_id": "sc1::IMG_001",
                "modality": "image",
                "scenario": "robotics",
                "image_path": img_rel if has_pil else "",
                "caption": "Laboratory workbench with robotic arm",
            }
        )

        dec = DecoderBackend(model_name="qwen3-vl-8b-instruct", vllm_url=self.vllm_url)
        pairs, gpu_sec = dec.generate_queries(
            units, self.tmp, query_style="concise user memory question", seed=7, id_prefix="vtest"
        )

        self.assertEqual(len(pairs), len(units))
        self.assertGreater(gpu_sec, 0.0)
        self.assertGreater(self.server.max_in_flight, 1)  # type: ignore[attr-defined]
        self.assertTrue(all(m == "qwen3-vl-8b-instruct" for m in self.server.seen_models))  # type: ignore[attr-defined]
        self.assertTrue(all(mt == 48 for mt in self.server.seen_max_tokens))  # type: ignore[attr-defined]

        for i in range(10):
            self.assertEqual(pairs[i]["query_id"], f"vtest-{i + 1:05d}")
            self.assertEqual(pairs[i]["target_global_id"], f"sc1::T_{i:03d}")
            self.assertEqual(pairs[i]["query_text"], f"What happened in UNIT_{i:03d}?")

        # Empty response falls back to deterministic mock query
        self.assertEqual(pairs[10]["target_global_id"], "sc1::T_EMPTY")
        self.assertIn("What does the record say about", pairs[10]["query_text"])

        # Image unit strips "Query:" and outer quotes
        self.assertEqual(pairs[11]["target_global_id"], "sc1::IMG_001")
        self.assertEqual(pairs[11]["target_modality"], "image")
        if has_pil:
            self.assertEqual(pairs[11]["query_text"], "Which photo shows the laboratory setup?")

    def test_estimate_decode_cost_respects_vllm_url(self) -> None:
        os.environ["PAGER_BACKEND_MODE"] = "real"
        os.environ["PAGER_DECODER_URL"] = "http://127.0.0.1:8000/v1"
        self.assertEqual(_estimate_decode_cost(1000), 150.0)

        os.environ.pop("PAGER_DECODER_URL", None)
        self.assertEqual(_estimate_decode_cost(1000), 250.0)

    def test_multimodal_query_synthesis_encoding_and_eval(self) -> None:
        from pager.backends import EncoderBackend
        from pager.sandbox_tools import registry
        from pager.tools import ToolContext

        os.environ["PAGER_BACKEND_MODE"] = "mock"
        data_dir = self.tmp / "mm_data"
        run_dir = self.tmp / "mm_run"
        data_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "artifacts").mkdir(parents=True, exist_ok=True)

        rows = []
        for i in range(10):
            rows.append(
                {
                    "global_id": f"sc1::T_{i:03d}",
                    "unit_id": f"T_{i:03d}",
                    "modality": "text",
                    "scenario": "robotics",
                    "content": f"Dialogue {i} about sensor calibration.",
                }
            )
        for j in range(10):
            rows.append(
                {
                    "global_id": f"sc1::IMG_{j:03d}",
                    "unit_id": f"IMG_{j:03d}",
                    "modality": "image",
                    "scenario": "robotics",
                    "image_path": f"images/sc1/IMG_{j:03d}.jpg",
                    "caption": f"Photo {j} of robotic arm.",
                }
            )
        with open(data_dir / "corpus.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

        ctx = ToolContext(
            run_dir=run_dir,
            data_dir=data_dir,
            gpu_seconds_left=3600.0,
            seed=7,
            state={},
        )
        r_val = registry.get("Build Validation Set").fn(
            ctx, size=20, query_style="multimodal test", modality="multimodal"
        )
        val_rows = [
            json.loads(line)
            for line in (run_dir / "artifacts" / "val-001.jsonl").read_text().splitlines()
            if line.strip()
        ]
        self.assertEqual(len(val_rows), 20)
        self.assertTrue(all(r.get("query_image") for r in val_rows))
        self.assertTrue(all(r.get("query_modality") == "multimodal_query" for r in val_rows))

        r_eval = registry.get("Evaluate").fn(
            ctx, checkpoint="base", validation_set="val-001"
        )
        self.assertIn("Query=multimodal (n=20)", r_eval.observation)
        self.assertIn("val_text_hit1", r_eval.metrics)
        self.assertIn("val_img_hit1", r_eval.metrics)
        self.assertIn("val_mm_hit1", r_eval.metrics)

        enc = EncoderBackend()
        q_embs, q_sec = enc.encode_queries(val_rows[:4], data_dir)
        self.assertEqual(q_embs.shape, (4, enc.dim))
        self.assertGreater(q_sec, 0.0)

    def test_hard_negatives_resolved_in_build_training_pairs(self) -> None:
        from train.finetune_contrastive import build_training_pairs

        data_dir = self.tmp / "hn_data"
        data_dir.mkdir(parents=True, exist_ok=True)
        corpus_path = data_dir / "corpus.jsonl"
        pairs_path = data_dir / "pairs.jsonl"
        corpus_rows = [
            {"global_id": "sc::T1", "modality": "text", "content": "target text"},
            {"global_id": "sc::T2", "modality": "text", "content": "hard negative text"},
            {"global_id": "sc::IMG1", "modality": "image", "image_path": "a.jpg", "caption": "img"},
        ]
        pair_rows = [
            {
                "query_id": "q1",
                "query_text": "find target",
                "target_global_id": "sc::T1",
                "hard_negative_ids": ["sc::T1", "sc::T2", "sc::IMG1", "sc::MISSING"],
            }
        ]
        corpus_path.write_text("\n".join(json.dumps(r) for r in corpus_rows) + "\n", encoding="utf-8")
        pairs_path.write_text("\n".join(json.dumps(r) for r in pair_rows) + "\n", encoding="utf-8")

        built = build_training_pairs(data_dir, pairs_file=pairs_path, corpus_file=corpus_path)
        self.assertEqual(len(built), 1)
        hn_ids = [h["doc_id"] for h in built[0]["hard_negatives"]]
        self.assertEqual(hn_ids, ["sc::T2", "sc::IMG1"])


if __name__ == "__main__":
    unittest.main()
