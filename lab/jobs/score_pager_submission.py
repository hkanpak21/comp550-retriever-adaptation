#!/usr/bin/env python3
"""Score a completed Pager agent run once on the held-out Mem-Gallery set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
LAB_SRC = REPO_ROOT / "lab" / "src"
if str(LAB_SRC) not in sys.path:
    sys.path.insert(0, str(LAB_SRC))

from eval.retrieval import evaluate_retrieval
from pager.backends import EncoderBackend


def parse_args():
    parser = argparse.ArgumentParser(description="Score submitted Pager checkpoint on held-out set")
    parser.add_argument("--run-dir", required=True, help="Completed Pager run directory")
    parser.add_argument(
        "--data-dir",
        default=str(REPO_ROOT / "lab" / "data" / "mem_gallery"),
        help="Dataset directory containing corpus.jsonl and held-out JSONL",
    )
    parser.add_argument(
        "--heldout-file",
        default="heldout_single.jsonl",
        help="Held-out JSONL filename inside --data-dir (or absolute path)",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional checkpoint id override (e.g. ckpt-001, base); defaults to outcome.json['submitted']",
    )
    parser.add_argument(
        "--output-name",
        default="heldout_score.json",
        help="Output filename inside --run-dir (default: heldout_score.json)",
    )
    return parser.parse_args()


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _resolve_checkpoint(run_dir: Path, submitted: str) -> Optional[Path]:
    if submitted == "base":
        return None
    cand = run_dir / "artifacts" / submitted / "final_adapter"
    if cand.exists():
        return cand
    alt = run_dir / "artifacts" / submitted
    if alt.exists():
        return alt
    raise FileNotFoundError(f"Submitted checkpoint {submitted!r} not found under {run_dir / 'artifacts'}")


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    data_dir = Path(args.data_dir).resolve()

    if args.checkpoint is not None:
        submitted = args.checkpoint
    else:
        outcome_path = run_dir / "outcome.json"
        if not outcome_path.exists():
            raise FileNotFoundError(f"outcome.json not found in {run_dir}")
        outcome = json.loads(outcome_path.read_text(encoding="utf-8"))
        submitted = outcome["submitted"]

    ckpt_path = _resolve_checkpoint(run_dir, submitted)
    corpus_units = _load_jsonl(data_dir / "corpus.jsonl")
    corpus_ids = [str(u.get("global_id") or u.get("id") or u.get("unit_id")) for u in corpus_units]

    ho_path = Path(args.heldout_file)
    if not ho_path.is_absolute():
        ho_path = data_dir / args.heldout_file
    queries = _load_jsonl(ho_path)

    enc = EncoderBackend()
    enc.load(ckpt_path)
    corpus_embs, corpus_sec = enc.encode_corpus(corpus_units, data_dir)
    q_embs, q_sec = enc.encode_queries(queries, data_dir)

    metrics = evaluate_retrieval(q_embs, corpus_embs, queries, corpus_ids, top_k_list=[1, 5, 10, 20])
    payload = {
        "submitted": submitted,
        "checkpoint_path": str(ckpt_path) if ckpt_path else "base",
        "heldout_file": str(ho_path),
        "encode_seconds": round(corpus_sec + q_sec, 2),
        "overall": metrics["overall"],
        "by_target_modality": metrics["by_target_modality"],
        "by_query_modality": metrics["by_query_modality"],
        "by_point": metrics["by_point"],
    }

    out_file = run_dir / args.output_name
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    ov = metrics["overall"]
    txt = metrics["by_target_modality"].get("text", {})
    img = metrics["by_target_modality"].get("image", {})
    print(f"Submitted checkpoint: {submitted} ({payload['checkpoint_path']})")
    print(
        f"Overall (n={ov['count']}): MRR={ov['mrr']:.4f} | "
        f"Hit@1={ov['hit@1']*100:.2f}% | Hit@5={ov['hit@5']*100:.2f}% | Hit@10={ov['hit@10']*100:.2f}%"
    )
    if txt.get("count", 0):
        print(
            f"Text    (n={txt['count']}): MRR={txt['mrr']:.4f} | "
            f"Hit@1={txt['hit@1']*100:.2f}% | Hit@10={txt['hit@10']*100:.2f}%"
        )
    if img.get("count", 0):
        print(
            f"Image   (n={img['count']}): MRR={img['mrr']:.4f} | "
            f"Hit@1={img['hit@1']*100:.2f}% | Hit@10={img['hit@10']*100:.2f}%"
        )
    mm_q = metrics["by_query_modality"].get("multimodal_query", {})
    if mm_q.get("count", 0):
        print(
            f"MMQuery (n={mm_q['count']}): MRR={mm_q['mrr']:.4f} | "
            f"Hit@1={mm_q['hit@1']*100:.2f}% | Hit@10={mm_q['hit@10']*100:.2f}%"
        )
    print(f"Saved held-out score to {out_file}")


if __name__ == "__main__":
    main()
