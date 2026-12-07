"""Unit tests for retrieval evaluation metrics."""

import unittest
import numpy as np

try:
    from eval.retrieval import compute_cosine_similarity_matrix, evaluate_retrieval
except ImportError:
    from lab.src.eval.retrieval import compute_cosine_similarity_matrix, evaluate_retrieval


class TestRetrievalMetrics(unittest.TestCase):
    def test_cosine_similarity_matrix(self):
        # 2 queries, 3 docs of dim 2
        q = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        c = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)

        sim = compute_cosine_similarity_matrix(q, c)
        self.assertEqual(sim.shape, (2, 3))
        self.assertAlmostEqual(sim[0, 0], 1.0, places=5)
        self.assertAlmostEqual(sim[0, 1], 0.0, places=5)
        self.assertAlmostEqual(sim[1, 1], 1.0, places=5)
        self.assertAlmostEqual(sim[0, 2], 1.0 / np.sqrt(2.0), places=5)

    def test_evaluate_retrieval(self):
        # 3 corpus items
        corpus_ids = ["c1", "c2", "c3"]
        corpus_emb = np.array(
            [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float32
        )

        # 2 queries
        # q1 is [1, 0] -> closest is c1 (rank 1)
        # q2 is [0, 1] -> closest is c2 (rank 1)
        # q3 is [0.1, 0.9] -> closest is c2, c3, then c1 (if target is c1, rank 3)
        query_emb = np.array(
            [[1.0, 0.0], [0.0, 1.0], [0.1, 0.9]], dtype=np.float32
        )
        queries = [
            {"query_id": "q1", "target_global_id": "c1", "point": "VS", "target_modality": "image"},
            {"query_id": "q2", "target_global_id": "c2", "point": "FR", "target_modality": "text"},
            {"query_id": "q3", "target_global_id": "c1", "point": "FR", "target_modality": "text"},
        ]

        metrics = evaluate_retrieval(query_emb, corpus_emb, queries, corpus_ids, top_k_list=[1, 2, 5])
        overall = metrics["overall"]
        self.assertEqual(overall["count"], 3)
        # ranks: q1=1, q2=1, q3=3
        # Hit@1: 2/3 = 0.6667
        # Hit@2: 2/3 = 0.6667
        # Hit@5: 3/3 = 1.0
        # MRR: (1/1 + 1/1 + 1/3) / 3 = (2.3333) / 3 = 0.7778
        self.assertAlmostEqual(overall["hit@1"], 0.6667, places=3)
        self.assertAlmostEqual(overall["hit@2"], 0.6667, places=3)
        self.assertAlmostEqual(overall["hit@5"], 1.0000, places=3)
        self.assertAlmostEqual(overall["mrr"], 0.7778, places=3)

        # Check breakdown
        self.assertEqual(metrics["by_point"]["VS"]["count"], 1)
        self.assertEqual(metrics["by_point"]["VS"]["hit@1"], 1.0)
        self.assertEqual(metrics["by_point"]["FR"]["count"], 2)


if __name__ == "__main__":
    unittest.main()

