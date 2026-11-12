#!/usr/bin/env python3
"""Frozen baseline retrieval evaluation for google/embeddinggemma-2 on Mem-Gallery."""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

# Ensure project root is in sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab.src.eval.retrieval import evaluate_retrieval


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate frozen EmbeddingGemma 2 on Mem-Gallery")
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="google/embeddinggemma-2",
        help="Path or HuggingFace ID for embeddinggemma-2",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="lab/data/mem_gallery",
        help="Directory containing corpus.jsonl, heldout_single.jsonl, and images/",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="lab/results/memgallery-frozen",
        help="Directory to save evaluation results and metrics",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for encoding",
    )
    parser.add_argument(
        "--image_batch_size",
        type=int,
        default=8,
        help="Batch size for image encoding (default: 8 to fit within GPU VRAM)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use ('cuda', 'cpu', or 'mps')",
    )
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help="Run on a small subset (20 corpus items, 5 queries) for rapid verification",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic mock embeddings for fast pipeline testing without loading weights",
    )
    return parser.parse_args()


class ModelWrapper:
    """Wrapper supporting SentenceTransformer or native HF transformers for EmbeddingGemma 2."""

    def __init__(self, model_name_or_path: str, device: str = "cuda", mock: bool = False):
        self.mock = mock
        self.device = device
        self.dim = 768

        if self.mock:
            print("[INFO] Initialized ModelWrapper in MOCK mode (synthetic 768-D embeddings).")
            return

        import torch

        if self.device == "cuda" and not torch.cuda.is_available():
            print("[WARN] CUDA requested but not available. Falling back to CPU.")
            self.device = "cpu"

        print(f"[INFO] Loading model from {model_name_or_path} onto {self.device}...")
        self.backend = None
        dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if self.device == "cuda" else torch.float32)

        # Try sentence-transformers first
        try:
            from sentence_transformers import SentenceTransformer

            # Omit audio tower to save memory
            config_kwargs = {"audio_config": None}
            model_kwargs = {"torch_dtype": dtype}
            self.st_model = SentenceTransformer(
                model_name_or_path,
                config_kwargs=config_kwargs,
                model_kwargs=model_kwargs,
                device=self.device,
                trust_remote_code=True,
            )
            self.backend = "sentence-transformers"
            print(f"[INFO] Successfully loaded model via sentence-transformers (dtype={dtype}).")
        except Exception as e:
            print(f"[WARN] Failed to load via sentence-transformers ({e}). Attempting native AutoModel...")
            from transformers import AutoModel

            try:
                from transformers import AutoProcessor
                self.processor = AutoProcessor.from_pretrained(
                    model_name_or_path, trust_remote_code=True
                )
                self.tokenizer = None
                self.image_processor = None
            except Exception as proc_e:
                print(f"[WARN] AutoProcessor failed ({proc_e}). Loading individual tokenizer and image processor...")
                from transformers import AutoTokenizer, AutoImageProcessor
                try:
                    self.tokenizer = AutoTokenizer.from_pretrained(
                        model_name_or_path, extra_special_tokens={}, trust_remote_code=True
                    )
                except Exception:
                    self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
                try:
                    self.image_processor = AutoImageProcessor.from_pretrained(
                        model_name_or_path, trust_remote_code=True
                    )
                except Exception:
                    self.image_processor = None
                self.processor = None

            dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
            self.model = AutoModel.from_pretrained(
                model_name_or_path,
                torch_dtype=dtype,
                trust_remote_code=True,
            ).to(self.device)
            self.model.eval()
            self.backend = "transformers"
            print("[INFO] Successfully loaded model via native HuggingFace AutoModel.")

    def encode_texts(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        if self.mock:
            # Deterministic pseudo-random embeddings based on hash
            rng = np.random.default_rng(42)
            return rng.standard_normal((len(texts), self.dim), dtype=np.float32)

        if self.backend == "sentence-transformers":
            emb = self.st_model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            return emb
        else:
            import torch

            all_embs = []
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i : i + batch_size]
                if self.processor is not None:
                    inputs = self.processor(text=batch_texts, return_tensors="pt", padding=True, truncation=True)
                else:
                    inputs = self.tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    # Use pooler_output or mean pooling
                    if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                        batch_emb = outputs.pooler_output
                    elif hasattr(outputs, "last_hidden_state"):
                        batch_emb = outputs.last_hidden_state.mean(dim=1)
                    else:
                        batch_emb = outputs[0].mean(dim=1)
                    batch_emb = torch.nn.functional.normalize(batch_emb, p=2, dim=-1)
                    all_embs.append(batch_emb.cpu().to(torch.float32).numpy())
            return np.concatenate(all_embs, axis=0)

    def encode_images(self, image_paths: List[Path], batch_size: int = 8) -> np.ndarray:
        if self.mock:
            rng = np.random.default_rng(100)
            return rng.standard_normal((len(image_paths), self.dim), dtype=np.float32)

        import torch
        all_embs = []
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i : i + batch_size]
            batch_imgs = []
            for p in batch_paths:
                try:
                    img = Image.open(p).convert("RGB")
                except Exception as e:
                    print(f"[WARN] Error opening {p}: {e}. Using blank fallback.")
                    img = Image.new("RGB", (224, 224), color=(128, 128, 128))
                batch_imgs.append(img)

            if self.backend == "sentence-transformers":
                inputs = [{"image": img} for img in batch_imgs]
                batch_emb = self.st_model.encode(
                    inputs,
                    batch_size=len(batch_imgs),
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                )
                all_embs.append(batch_emb)
            else:
                if self.processor is not None:
                    inputs = self.processor(images=batch_imgs, return_tensors="pt")
                elif self.image_processor is not None:
                    inputs = self.image_processor(images=batch_imgs, return_tensors="pt")
                else:
                    raise RuntimeError("No image processor available.")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                        batch_emb = outputs.pooler_output
                    elif hasattr(outputs, "last_hidden_state"):
                        batch_emb = outputs.last_hidden_state.mean(dim=1)
                    else:
                        batch_emb = outputs[0].mean(dim=1)
                    batch_emb = torch.nn.functional.normalize(batch_emb, p=2, dim=-1)
                    all_embs.append(batch_emb.cpu().to(torch.float32).numpy())

            del batch_imgs
            if self.device == "cuda" and (i // batch_size) % 10 == 0:
                torch.cuda.empty_cache()

        return np.concatenate(all_embs, axis=0) if all_embs else np.empty((0, self.dim), dtype=np.float32)


def load_dataset(data_dir: Path, smoke_test: bool = False):
    corpus_file = data_dir / "corpus.jsonl"
    single_file = data_dir / "heldout_single.jsonl"

    corpus = []
    with open(corpus_file, "r", encoding="utf-8") as f:
        for line in f:
            corpus.append(json.loads(line))

    queries = []
    with open(single_file, "r", encoding="utf-8") as f:
        for line in f:
            queries.append(json.loads(line))

    if smoke_test:
        print("[INFO] Smoke test enabled: selecting 20 corpus items and 5 queries.")
        # Ensure target of smoke queries is included in smoke corpus
        queries = queries[:5]
        target_ids = {q["target_global_id"] for q in queries}
        smoke_corpus = [c for c in corpus if c["global_id"] in target_ids]
        remaining = [c for c in corpus if c["global_id"] not in target_ids]
        corpus = smoke_corpus + remaining[: max(0, 20 - len(smoke_corpus))]

    return corpus, queries


def main():
    args = parse_args()
    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Starting Frozen Baseline Evaluation ===")
    print(f"Model: {args.model_name_or_path}")
    print(f"Data directory: {data_dir}")
    print(f"Output directory: {output_dir}")

    corpus, queries = load_dataset(data_dir, smoke_test=args.smoke_test)
    print(f"Loaded {len(corpus)} corpus units and {len(queries)} evaluation queries.")

    model = ModelWrapper(args.model_name_or_path, device=args.device, mock=args.mock)

    # 1. Encode Corpus Units
    print("\n--- Encoding Memory Corpus ---")
    text_corpus_indices = [i for i, c in enumerate(corpus) if c["modality"] == "text"]
    img_corpus_indices = [i for i, c in enumerate(corpus) if c["modality"] == "image"]

    t0 = time.time()
    corpus_embeddings = np.zeros((len(corpus), model.dim), dtype=np.float32)

    if text_corpus_indices:
        print(f"Encoding {len(text_corpus_indices)} text dialogue units...")
        text_inputs = [corpus[i]["content"] for i in text_corpus_indices]
        text_embs = model.encode_texts(text_inputs, batch_size=args.batch_size)
        for idx, orig_idx in enumerate(text_corpus_indices):
            corpus_embeddings[orig_idx] = text_embs[idx]

    if args.device == "cuda":
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()

    if img_corpus_indices:
        print(f"Encoding {len(img_corpus_indices)} image memory units (batch_size={args.image_batch_size})...")
        img_paths = [data_dir / corpus[i]["image_path"] for i in img_corpus_indices]
        img_embs = model.encode_images(img_paths, batch_size=args.image_batch_size)
        for idx, orig_idx in enumerate(img_corpus_indices):
            corpus_embeddings[orig_idx] = img_embs[idx]

    if args.device == "cuda":
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()

    t_corpus = time.time() - t0
    print(f"Corpus encoding completed in {t_corpus:.2f}s ({len(corpus)/max(t_corpus, 1e-4):.1f} units/s).")

    # 2. Encode Evaluation Queries
    print("\n--- Encoding Evaluation Queries ---")
    t0 = time.time()
    # Queries can be text or multimodal. For text queries, encode text.
    # For multimodal queries with query_image, encode text or combined representation.
    query_texts = [q["query_text"] for q in queries]
    query_embeddings = model.encode_texts(query_texts, batch_size=args.batch_size)
    t_query = time.time() - t0
    print(f"Query encoding completed in {t_query:.2f}s.")

    # 3. Evaluate Retrieval Metrics
    print("\n--- Evaluating Retrieval Metrics ---")
    corpus_ids = [c["global_id"] for c in corpus]
    metrics = evaluate_retrieval(
        query_embeddings=query_embeddings,
        corpus_embeddings=corpus_embeddings,
        queries=queries,
        corpus_ids=corpus_ids,
        top_k_list=[1, 5, 10, 20],
    )

    # 4. Save Artifacts
    results_file = output_dir / "results.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    np.save(output_dir / "corpus_embeddings.npy", corpus_embeddings)
    np.save(output_dir / "query_embeddings.npy", query_embeddings)

    # 5. Print Summary Table
    print("\n" + "=" * 65)
    print(f"{'EVALUATION RESULTS (Frozen Baseline)':^65}")
    print("=" * 65)
    overall = metrics["overall"]
    print(f"Overall (N={overall['count']}):")
    print(f"  Hit@1:  {overall['hit@1'] * 100:.2f}%")
    print(f"  Hit@5:  {overall['hit@5'] * 100:.2f}%")
    print(f"  Hit@10: {overall['hit@10'] * 100:.2f}%")
    print(f"  MRR:    {overall['mrr']:.4f}")

    print("\nSubtask Breakdown (by Point):")
    for pt, m in sorted(metrics["by_point"].items()):
        print(f"  {pt:<8} (N={m['count']:<3}): Hit@1={m['hit@1']*100:5.1f}% | Hit@10={m['hit@10']*100:5.1f}% | MRR={m['mrr']:.4f}")

    print("\nModality Breakdown:")
    for mod, m in sorted(metrics["by_target_modality"].items()):
        print(f"  Target {mod:<6} (N={m['count']:<3}): Hit@1={m['hit@1']*100:5.1f}% | Hit@10={m['hit@10']*100:5.1f}% | MRR={m['mrr']:.4f}")

    print("=" * 65)
    print(f"Full results saved to: {results_file}\n")


if __name__ == "__main__":
    main()
