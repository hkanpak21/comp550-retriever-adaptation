"""Unit tests for Mem-Gallery benchmark packaging."""

import json
import os
import unittest
from pathlib import Path


class TestMemGalleryPackaging(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_dir = Path(__file__).resolve().parent.parent.parent
        cls.data_dir = cls.base_dir / "data" / "mem_gallery"
        cls.corpus_file = cls.data_dir / "corpus.jsonl"
        cls.single_file = cls.data_dir / "heldout_single.jsonl"
        cls.all_file = cls.data_dir / "heldout_all.jsonl"

    def test_files_exist(self):
        self.assertTrue(self.corpus_file.exists(), f"Missing {self.corpus_file}")
        self.assertTrue(self.single_file.exists(), f"Missing {self.single_file}")
        self.assertTrue(self.all_file.exists(), f"Missing {self.all_file}")

    def test_corpus_counts_and_schema(self):
        units = []
        text_count = 0
        img_count = 0
        global_ids = set()

        with open(self.corpus_file, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                units.append(item)
                global_ids.add(item["global_id"])
                if item["modality"] == "text":
                    text_count += 1
                    self.assertIn("content", item)
                    self.assertTrue(len(item["content"]) > 0)
                elif item["modality"] == "image":
                    img_count += 1
                    self.assertIn("image_path", item)
                    # Verify image exists on disk
                    full_img_path = self.data_dir / item["image_path"]
                    self.assertTrue(
                        full_img_path.exists(),
                        f"Image file does not exist: {full_img_path}",
                    )

        self.assertEqual(len(units), 4965, "Total corpus units must equal 4965")
        self.assertEqual(text_count, 3962, "Text rounds must equal 3962")
        self.assertEqual(img_count, 1003, "Stored images must equal 1003")
        self.assertEqual(len(global_ids), 4965, "All global_ids must be unique")

    def test_heldout_single_queries(self):
        queries = []
        corpus_global_ids = set()
        with open(self.corpus_file, "r", encoding="utf-8") as f:
            for line in f:
                corpus_global_ids.add(json.loads(line)["global_id"])

        with open(self.single_file, "r", encoding="utf-8") as f:
            for line in f:
                q = json.loads(line)
                queries.append(q)
                self.assertIn("query_id", q)
                self.assertIn("query_text", q)
                self.assertTrue(len(q["query_text"]) > 0)
                self.assertEqual(len(q["clue"]), 1, "Single heldout must have len(clue)==1")
                self.assertIsNotNone(q["target_unit_id"])
                self.assertIn(q["target_global_id"], corpus_global_ids, f"Target {q['target_global_id']} not in corpus")

                if q.get("query_image"):
                    full_q_img = self.data_dir / q["query_image"]
                    self.assertTrue(full_q_img.exists(), f"Query image does not exist: {full_q_img}")

        self.assertEqual(len(queries), 579, "Held-out single queries must equal 579")

    def test_heldout_all_queries(self):
        queries = []
        with open(self.all_file, "r", encoding="utf-8") as f:
            for line in f:
                queries.append(json.loads(line))

        self.assertEqual(len(queries), 1711, "Held-out all queries must equal 1711")


if __name__ == "__main__":
    unittest.main()

