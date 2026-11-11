"""High-throughput retrieval and metric evaluation module for multimodal memory."""

from typing import Any, Dict, List, Optional, Set, Union
import warnings
import numpy as np


def compute_cosine_similarity_matrix(
    query_embeddings: np.ndarray,
    corpus_embeddings: np.ndarray,
    batch_size: int = 512,
) -> np.ndarray:
    """Compute cosine similarity between query and corpus embeddings in blocks.

    Args:
        query_embeddings: Shape (N_queries, D)
        corpus_embeddings: Shape (N_corpus, D)
        batch_size: Query chunk size for vectorization

    Returns:
        similarity_matrix: Shape (N_queries, N_corpus)
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        # L2 normalize
        q_norm = query_embeddings / np.clip(
            np.linalg.norm(query_embeddings, axis=1, keepdims=True), 1e-12, None
        )
        c_norm = corpus_embeddings / np.clip(
            np.linalg.norm(corpus_embeddings, axis=1, keepdims=True), 1e-12, None
        )

        n_queries = q_norm.shape[0]
        sim_matrix = np.empty((n_queries, c_norm.shape[0]), dtype=np.float32)

        for i in range(0, n_queries, batch_size):
            q_batch = q_norm[i : i + batch_size].astype(np.float64)
            sim_matrix[i : i + batch_size] = np.matmul(q_batch, c_norm.astype(np.float64).T).astype(np.float32)

    return sim_matrix


def evaluate_retrieval(
    query_embeddings: np.ndarray,
    corpus_embeddings: np.ndarray,
    queries: List[Dict[str, Any]],
    corpus_ids: List[str],
    top_k_list: List[int] = (1, 5, 10, 20),
) -> Dict[str, Any]:
    """Calculate retrieval metrics (Hit@K, MRR) overall and broken down by subtask.

    Args:
        query_embeddings: (N_queries, D)
        corpus_embeddings: (N_corpus, D)
        queries: List of query dicts with 'query_id', 'target_global_id', 'point', etc.
        corpus_ids: List of corpus global_ids corresponding to corpus_embeddings rows.
        top_k_list: Top K ranks to evaluate.

    Returns:
        Dictionary of overall and subgroup metrics.
    """
    sim_matrix = compute_cosine_similarity_matrix(query_embeddings, corpus_embeddings)
    corpus_id_to_idx = {cid: idx for idx, cid in enumerate(corpus_ids)}

    # Get sorted ranks descending
    sorted_indices = np.argsort(-sim_matrix, axis=1)

    max_k = max(top_k_list)

    # Accumulators
    def create_bucket():
        return {
            "count": 0,
            "mrr_sum": 0.0,
            **{f"hit@{k}": 0 for k in top_k_list},
        }

    groups: Dict[str, Dict[str, Any]] = {
        "overall": create_bucket(),
        "by_point": {},
        "by_query_modality": {
            "text_only": create_bucket(),
            "multimodal_query": create_bucket(),
        },
        "by_target_modality": {
            "text": create_bucket(),
            "image": create_bucket(),
        },
    }

    per_query_results = []

    for i, q in enumerate(queries):
        target_id = q.get("target_global_id")
        target_idx = corpus_id_to_idx.get(target_id)

        # In case query has multiple acceptable targets
        acceptable_targets: Set[int] = set()
        if target_idx is not None:
            acceptable_targets.add(target_idx)
        if "target_global_ids" in q and q["target_global_ids"]:
            for tid in q["target_global_ids"]:
                if tid in corpus_id_to_idx:
                    acceptable_targets.add(corpus_id_to_idx[tid])

        # If no target found in corpus, rank is infinity
        if not acceptable_targets:
            rank = None
            rr = 0.0
            hits = {f"hit@{k}": 0 for k in top_k_list}
        else:
            ranks = []
            row = sorted_indices[i]
            for tgt in acceptable_targets:
                match_pos = np.where(row == tgt)[0]
                if len(match_pos) > 0:
                    ranks.append(int(match_pos[0]) + 1)
            rank = min(ranks) if ranks else None
            rr = 1.0 / rank if rank is not None else 0.0
            hits = {f"hit@{k}": 1 if (rank is not None and rank <= k) else 0 for k in top_k_list}

        per_query_results.append({
            "query_id": q.get("query_id"),
            "rank": rank,
            "mrr": rr,
            **hits,
        })

        # Update buckets
        point = q.get("point", "UNKNOWN")
        if point not in groups["by_point"]:
            groups["by_point"][point] = create_bucket()

        is_mm_query = bool(q.get("query_image"))
        q_mod_key = "multimodal_query" if is_mm_query else "text_only"
        t_mod_key = q.get("target_modality") or ("image" if (":IMG_" in str(q.get("target_unit_id", ""))) else "text")

        target_buckets = [
            groups["overall"],
            groups["by_point"][point],
            groups["by_query_modality"][q_mod_key],
            groups["by_target_modality"].get(t_mod_key),
        ]

        for b in target_buckets:
            if b is not None:
                b["count"] += 1
                b["mrr_sum"] += rr
                for k in top_k_list:
                    b[f"hit@{k}"] += hits[f"hit@{k}"]

    # Calculate final averages
    def finalize_bucket(b):
        cnt = max(b["count"], 1)
        res = {
            "count": b["count"],
            "mrr": round(b["mrr_sum"] / cnt, 4),
        }
        for k in top_k_list:
            res[f"hit@{k}"] = round(b[f"hit@{k}"] / cnt, 4)
        return res

    final_metrics = {
        "overall": finalize_bucket(groups["overall"]),
        "by_point": {p: finalize_bucket(b) for p, b in groups["by_point"].items()},
        "by_query_modality": {m: finalize_bucket(b) for m, b in groups["by_query_modality"].items()},
        "by_target_modality": {m: finalize_bucket(b) for m, b in groups["by_target_modality"].items()},
        "per_query_results": per_query_results,
    }

    return final_metrics
