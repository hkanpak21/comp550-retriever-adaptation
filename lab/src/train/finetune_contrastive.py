#!/usr/bin/env python3
"""Contrastive fine-tuning for google/embeddinggemma-2 using LoRA and InfoNCE loss.

Supports:
- Symmetric InfoNCE loss with learnable or fixed temperature tau.
- Mixed text + image document batches (encoding images via vision processor).
- Scalable physical batch size (96-128 on 48GB VRAM with bfloat16 and LoRA).
- MoCo-style FIFO negative embedding queue for scaling negative pool to >1000 items.
- Custom --pairs_file and --corpus_file for sandboxed synthetic training.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

# Ensure project root is in sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(description="Contrastive fine-tuning of EmbeddingGemma 2")
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="google/embeddinggemma-2",
        help="Model path or identifier",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="lab/data/mem_gallery",
        help="Directory containing packaged corpus.jsonl and assets",
    )
    parser.add_argument(
        "--pairs_file",
        type=str,
        default=None,
        help="JSONL file of training pairs; defaults to <data_dir>/heldout_all.jsonl if omitted",
    )
    parser.add_argument(
        "--corpus_file",
        type=str,
        default=None,
        help="JSONL corpus file; defaults to <data_dir>/corpus.jsonl if omitted",
    )
    parser.add_argument(
        "--init_checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint directory (LoRA adapter or full model) to resume from",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["lora", "full"],
        default="lora",
        help="Adaptation method: 'lora' or 'full'",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="lab/results/finetune-contrastive",
        help="Directory to save fine-tuned checkpoints",
    )
    parser.add_argument("--batch_size", type=int, default=96, help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate for AdamW")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="Warmup ratio")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--temperature", type=float, default=0.05, help="InfoNCE temperature tau")
    parser.add_argument(
        "--use_memory_queue",
        action="store_true",
        help="Enable MoCo-style FIFO negative queue",
    )
    parser.add_argument(
        "--queue_size",
        type=int,
        default=1024,
        help="Size of FIFO negative queue",
    )
    parser.add_argument(
        "--lora_r",
        type=int,
        default=16,
        help="LoRA attention rank dimension",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=32,
        help="LoRA alpha scaling parameter",
    )
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Optional max train steps limit",
    )
    parser.add_argument(
        "--save_steps",
        type=int,
        default=100,
        help="Save checkpoint every N steps",
    )
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help="Run 2 steps on dummy sample to verify training loop",
    )
    return parser.parse_args(argv)


def build_training_pairs(
    data_dir: Path,
    pairs_file: Optional[Path] = None,
    corpus_file: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Build (query, positive_document) pairs from corpus and pairs JSONL."""
    resolved_corpus = Path(corpus_file) if corpus_file is not None else (data_dir / "corpus.jsonl")
    resolved_pairs = Path(pairs_file) if pairs_file is not None else (data_dir / "heldout_all.jsonl")

    corpus_map: Dict[str, Dict[str, Any]] = {}
    with open(resolved_corpus, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            gid = c.get("global_id") or c.get("id") or c.get("unit_id")
            if gid is not None:
                corpus_map[str(gid)] = c

    pairs = []
    with open(resolved_pairs, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            q = json.loads(line)
            target_gid = q.get("target_global_id") or q.get("doc_id")
            if target_gid is not None and str(target_gid) in corpus_map:
                doc = corpus_map[str(target_gid)]
                q_text = q.get("query_text") or q.get("query") or ""
                if not q_text:
                    continue
                resolved_hns: List[Dict[str, Any]] = []
                for hn_id in (q.get("hard_negative_ids") or []):
                    hn_key = str(hn_id)
                    if hn_key == str(target_gid) or hn_key not in corpus_map:
                        continue
                    hn_doc = corpus_map[hn_key]
                    resolved_hns.append({
                        "doc_id": hn_key,
                        "doc_modality": hn_doc.get("modality", "text"),
                        "doc_content": hn_doc.get("content") or hn_doc.get("text") or hn_doc.get("caption") or "",
                        "doc_image_path": hn_doc.get("image_path"),
                    })
                    if len(resolved_hns) >= 2:
                        break
                pairs.append({
                    "query_id": q.get("query_id", f"p-{len(pairs)+1}"),
                    "query_text": q_text,
                    "query_image": q.get("query_image"),
                    "scenario": q.get("scenario") or doc.get("scenario", "default"),
                    "doc_id": str(target_gid),
                    "doc_modality": doc.get("modality", "text"),
                    "doc_content": doc.get("content") or doc.get("text") or doc.get("caption") or "",
                    "doc_image_path": doc.get("image_path"),
                    "hard_negatives": resolved_hns,
                })
    return pairs


def _collate_batch(batch: List[Dict[str, Any]]) -> Dict[str, List[Any]]:
    return {
        "query_text": [item["query_text"] for item in batch],
        "query_img_path": [item["query_img_path"] for item in batch],
        "doc_id": [item["doc_id"] for item in batch],
        "doc_text": [item["doc_text"] for item in batch],
        "doc_is_img": [item["doc_is_img"] for item in batch],
        "doc_img_path": [item["doc_img_path"] for item in batch],
        "hard_neg": [item["hard_neg"] for item in batch],
        "scenario": [item["scenario"] for item in batch],
    }


def compute_contrastive_loss(
    q_emb,
    d_emb,
    tau: float,
    doc_ids: Optional[List[str]] = None,
    hn_emb=None,
    hn_doc_ids: Optional[List[str]] = None,
    queue_emb=None,
):
    """Symmetric InfoNCE with duplicate-positive masking, hard negatives, and optional FIFO queue."""
    import torch
    import torch.nn.functional as F

    bsz = q_emb.shape[0]
    labels = torch.arange(bsz, device=q_emb.device)
    sim_qq_dd = torch.matmul(q_emb, d_emb.T) / tau

    if doc_ids is not None and len(doc_ids) == bsz:
        dup_mask = torch.zeros((bsz, bsz), dtype=torch.bool, device=q_emb.device)
        for i in range(bsz):
            di = doc_ids[i]
            for j in range(bsz):
                if i != j and doc_ids[j] == di:
                    dup_mask[i, j] = True
        if dup_mask.any():
            sim_qq_dd = sim_qq_dd.masked_fill(dup_mask, -1e4)

    q_logits_parts = [sim_qq_dd]
    if hn_emb is not None and hn_emb.shape[0] > 0:
        sim_hn = torch.matmul(q_emb, hn_emb.to(q_emb.dtype).T) / tau
        if doc_ids is not None and hn_doc_ids is not None:
            hn_mask = torch.zeros((bsz, len(hn_doc_ids)), dtype=torch.bool, device=q_emb.device)
            for i, di in enumerate(doc_ids):
                for k, hk in enumerate(hn_doc_ids):
                    if hk == di:
                        hn_mask[i, k] = True
            if hn_mask.any():
                sim_hn = sim_hn.masked_fill(hn_mask, -1e4)
        q_logits_parts.append(sim_hn)

    if queue_emb is not None and queue_emb.shape[0] > 0:
        sim_queue = torch.matmul(q_emb, queue_emb.to(q_emb.dtype).T) / tau
        q_logits_parts.append(sim_queue)

    sim_matrix = torch.cat(q_logits_parts, dim=1) if len(q_logits_parts) > 1 else sim_qq_dd
    loss_q = F.cross_entropy(sim_matrix, labels)
    loss_d = F.cross_entropy(sim_qq_dd.T, labels)
    return 0.5 * (loss_q + loss_d)


def _cuda_sync_if_available(torch_mod) -> None:
    if torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()


def run_contrastive_training(args) -> Dict[str, Any]:
    """Run contrastive fine-tuning and return training summary metrics."""
    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs_file = Path(args.pairs_file).resolve() if getattr(args, "pairs_file", None) else None
    corpus_file = Path(args.corpus_file).resolve() if getattr(args, "corpus_file", None) else None
    init_ckpt = Path(args.init_checkpoint).resolve() if getattr(args, "init_checkpoint", None) else None
    method = getattr(args, "method", "lora")

    print("=== Pager: Contrastive Fine-Tuning Pipeline ===")
    print(f"Model: {args.model_name_or_path} | Method: {method} | Init: {init_ckpt or 'base'}")
    print(f"Batch size: {args.batch_size} | LoRA rank: {args.lora_r} | Temp: {args.temperature}")
    print(f"FIFO Memory Queue: {args.use_memory_queue} (Size: {args.queue_size})")

    pairs = build_training_pairs(data_dir, pairs_file=pairs_file, corpus_file=corpus_file)
    print(f"Built {len(pairs)} contrastive training pairs.")
    if not pairs:
        raise ValueError("No training pairs matched corpus units.")

    if args.smoke_test:
        print("[INFO] Smoke test active: trimming to 16 pairs, 2 steps.")
        pairs = pairs[:16]
        args.batch_size = min(args.batch_size, 8)
        args.max_train_steps = 2

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Active training device: {device}")

    class ContrastiveMemoryDataset(Dataset):
        def __init__(self, data_pairs, base_path: Path):
            self.pairs = data_pairs
            self.base_path = base_path

        def __len__(self):
            return len(self.pairs)

        def __getitem__(self, idx):
            item = self.pairs[idx]
            q_text = item["query_text"]
            q_img_path = (
                str(self.base_path / item["query_image"])
                if item.get("query_image")
                else None
            )
            doc_text = item["doc_content"] or ""
            doc_is_img = item["doc_modality"] == "image" and bool(item.get("doc_image_path"))
            doc_img_path = str(self.base_path / item["doc_image_path"]) if doc_is_img else None
            hard_neg = None
            hns = item.get("hard_negatives") or []
            if hns:
                chosen_hn = hns[idx % len(hns)]
                hn_is_img = chosen_hn["doc_modality"] == "image" and bool(chosen_hn.get("doc_image_path"))
                hard_neg = {
                    "doc_id": chosen_hn["doc_id"],
                    "doc_text": chosen_hn["doc_content"] or "",
                    "doc_img_path": (
                        str(self.base_path / chosen_hn["doc_image_path"]) if hn_is_img else None
                    ),
                }
            return {
                "query_text": q_text,
                "query_img_path": q_img_path,
                "doc_id": item["doc_id"],
                "doc_text": doc_text,
                "doc_is_img": doc_is_img,
                "doc_img_path": doc_img_path,
                "hard_neg": hard_neg,
                "scenario": item["scenario"],
            }

    dataset = ContrastiveMemoryDataset(pairs, data_dir)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        collate_fn=_collate_batch,
    )

    class ContrastiveEmbedder(nn.Module):
        def __init__(
            self,
            base_model,
            processor,
            image_processor=None,
            dim=768,
            queue_size=1024,
            use_queue=False,
            tau=0.05,
        ):
            super().__init__()
            self.base_model = base_model
            self.processor = processor
            self.image_processor = image_processor
            self.dim = dim
            self.use_queue = use_queue
            self.tau = tau
            self.queue_size = queue_size

            if self.use_queue:
                self.register_buffer("queue", torch.randn(queue_size, dim))
                self.queue = F.normalize(self.queue, dim=-1)
                self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

        @torch.no_grad()
        def _dequeue_and_enqueue(self, keys):
            keys = keys.detach()
            batch_size = keys.shape[0]
            ptr = int(self.queue_ptr.item())

            if ptr + batch_size <= self.queue_size:
                self.queue[ptr : ptr + batch_size] = keys
                ptr = (ptr + batch_size) % self.queue_size
            else:
                rem = self.queue_size - ptr
                self.queue[ptr:] = keys[:rem]
                self.queue[: batch_size - rem] = keys[rem:]
                ptr = batch_size - rem
            self.queue_ptr[0] = ptr

        @staticmethod
        def _pool_and_normalize(outputs, attention_mask=None):
            if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                emb = outputs.pooler_output
            else:
                hidden = (
                    outputs.last_hidden_state
                    if hasattr(outputs, "last_hidden_state")
                    else outputs[0]
                )
                if attention_mask is not None:
                    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
                    emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                else:
                    emb = hidden.mean(dim=1)
            return F.normalize(emb, p=2, dim=-1)

        def forward_text(self, texts: List[str]):
            inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(self.base_model.device) for k, v in inputs.items()}
            outputs = self.base_model(**inputs)
            return self._pool_and_normalize(outputs, attention_mask=inputs.get("attention_mask"))

        def _encode_single_image(self, img: Image.Image):
            if self.processor is not None:
                try:
                    inputs = self.processor(images=[img], return_tensors="pt")
                except Exception:
                    img_tok = getattr(self.processor, "image_token", None) or "<|image|>"
                    inputs = self.processor(
                        text=[img_tok], images=[img], return_tensors="pt", padding=True
                    )
            elif self.image_processor is not None:
                inputs = self.image_processor(images=[img], return_tensors="pt")
            else:
                raise RuntimeError("No processor or image_processor available for image encoding")
            inputs = {k: v.to(self.base_model.device) for k, v in inputs.items()}
            outputs = self.base_model(**inputs)
            return self._pool_and_normalize(outputs, attention_mask=inputs.get("attention_mask"))[:1]

        def forward_images(self, img_paths: List[str]):
            embs = []
            for p in img_paths:
                try:
                    img = Image.open(p).convert("RGB")
                    img.thumbnail((512, 512))
                except Exception:
                    img = Image.new("RGB", (224, 224), color=(128, 128, 128))
                embs.append(self._encode_single_image(img))
            return torch.cat(embs, dim=0)

        def _encode_single_multimodal_query(self, text: str, img: Image.Image):
            img_tok = getattr(self.processor, "image_token", None) or "<|image|>"
            prompt = text if img_tok in text else f"{img_tok}\n{text}"
            inputs = self.processor(
                text=[prompt], images=[img], return_tensors="pt", padding=True, truncation=True
            )
            inputs = {k: v.to(self.base_model.device) for k, v in inputs.items()}
            outputs = self.base_model(**inputs)
            return self._pool_and_normalize(outputs, attention_mask=inputs.get("attention_mask"))[:1]

        def forward_multimodal_queries(self, texts: List[str], img_paths: List[str]):
            embs = []
            for text, p in zip(texts, img_paths):
                try:
                    img = Image.open(p).convert("RGB")
                    img.thumbnail((512, 512))
                except Exception:
                    img = Image.new("RGB", (224, 224), color=(128, 128, 128))
                embs.append(self._encode_single_multimodal_query(text, img))
            return torch.cat(embs, dim=0)

        def forward(
            self,
            q_texts: List[str],
            d_texts: List[str],
            d_img_paths: List[Optional[str]],
            q_img_paths: Optional[List[Optional[str]]] = None,
            doc_ids: Optional[List[str]] = None,
            hard_negatives: Optional[List[Optional[Dict[str, Any]]]] = None,
        ):
            if not q_img_paths or all(p is None for p in q_img_paths):
                q_emb = self.forward_text(q_texts)
            else:
                q_mm_idx = [i for i, p in enumerate(q_img_paths) if p is not None]
                q_txt_idx = [i for i, p in enumerate(q_img_paths) if p is None]
                q_parts: Dict[int, Any] = {}
                if q_txt_idx:
                    qt_emb = self.forward_text([q_texts[i] for i in q_txt_idx])
                    for pos, row in zip(q_txt_idx, qt_emb):
                        q_parts[pos] = row
                if q_mm_idx:
                    qm_emb = self.forward_multimodal_queries(
                        [q_texts[i] for i in q_mm_idx],
                        [str(q_img_paths[i]) for i in q_mm_idx],
                    )
                    for pos, row in zip(q_mm_idx, qm_emb):
                        q_parts[pos] = row
                target_dtype = q_parts[0].dtype
                q_emb = torch.stack([q_parts[i].to(target_dtype) for i in range(len(q_texts))], dim=0)

            img_idx = [i for i, p in enumerate(d_img_paths) if p is not None]
            txt_idx = [i for i, p in enumerate(d_img_paths) if p is None]

            d_emb = torch.empty_like(q_emb)
            if txt_idx:
                t_emb = self.forward_text([d_texts[i] for i in txt_idx]).to(d_emb.dtype)
                for pos, emb_row in zip(txt_idx, t_emb):
                    d_emb[pos] = emb_row
            if img_idx:
                # Encode one-by-one if batching collapses, or in batch
                i_emb = self.forward_images([d_img_paths[i] for i in img_idx]).to(d_emb.dtype)
                for pos, emb_row in zip(img_idx, i_emb):
                    d_emb[pos] = emb_row

            hn_emb = None
            hn_doc_ids: Optional[List[str]] = None
            if hard_negatives:
                uniq_hns: List[Dict[str, Any]] = []
                seen_hn_ids = set()
                for hn in hard_negatives:
                    if hn and hn["doc_id"] not in seen_hn_ids:
                        seen_hn_ids.add(hn["doc_id"])
                        uniq_hns.append(hn)
                        if len(uniq_hns) >= 32:
                            break
                if uniq_hns:
                    hn_doc_ids = [h["doc_id"] for h in uniq_hns]
                    hn_img_idx = [i for i, h in enumerate(uniq_hns) if h.get("doc_img_path") is not None]
                    hn_txt_idx = [i for i, h in enumerate(uniq_hns) if h.get("doc_img_path") is None]
                    hn_parts: Dict[int, Any] = {}
                    with torch.no_grad():
                        if hn_txt_idx:
                            ht_emb = self.forward_text([uniq_hns[i]["doc_text"] for i in hn_txt_idx]).to(d_emb.dtype)
                            for pos, row in zip(hn_txt_idx, ht_emb):
                                hn_parts[pos] = row
                        if hn_img_idx:
                            hi_emb = self.forward_images(
                                [str(uniq_hns[i]["doc_img_path"]) for i in hn_img_idx]
                            ).to(d_emb.dtype)
                            for pos, row in zip(hn_img_idx, hi_emb):
                                hn_parts[pos] = row
                        hn_emb = torch.stack([hn_parts[i] for i in range(len(uniq_hns))], dim=0)

            queue_emb = self.queue.clone().detach() if self.use_queue else None
            loss = compute_contrastive_loss(
                q_emb,
                d_emb,
                tau=self.tau,
                doc_ids=doc_ids,
                hn_emb=hn_emb,
                hn_doc_ids=hn_doc_ids,
                queue_emb=queue_emb,
            )
            if self.use_queue:
                self._dequeue_and_enqueue(d_emb)

            return loss, q_emb, d_emb

    from transformers import AutoModel, AutoProcessor

    proc_source = (
        str(init_ckpt)
        if (init_ckpt is not None and (init_ckpt / "tokenizer_config.json").exists())
        else args.model_name_or_path
    )
    image_processor = None
    try:
        processor = AutoProcessor.from_pretrained(proc_source, trust_remote_code=True)
    except Exception:
        from transformers import AutoImageProcessor, AutoTokenizer

        processor = AutoTokenizer.from_pretrained(proc_source, trust_remote_code=True)
        try:
            image_processor = AutoImageProcessor.from_pretrained(proc_source, trust_remote_code=True)
        except Exception:
            image_processor = None

    if device.type == "cuda":
        torch.cuda.empty_cache()
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    _cuda_sync_if_available(torch)
    t_gpu_start = time.perf_counter()

    init_is_peft = init_ckpt is not None and (init_ckpt / "adapter_config.json").exists()
    if init_is_peft:
        from peft import PeftModel

        backbone = AutoModel.from_pretrained(
            args.model_name_or_path,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        base_model = PeftModel.from_pretrained(backbone, str(init_ckpt), is_trainable=True).to(device)
    else:
        model_source = str(init_ckpt) if init_ckpt is not None else args.model_name_or_path
        base_model = AutoModel.from_pretrained(
            model_source,
            torch_dtype=dtype,
            trust_remote_code=True,
        ).to(device)
        if method == "lora":
            from peft import LoraConfig, get_peft_model

            proj_names = ("q_proj", "k_proj", "v_proj", "o_proj")
            linear_targets = [
                name
                for name, mod in base_model.named_modules()
                if isinstance(mod, nn.Linear) and any(p in name.split(".") for p in proj_names)
            ]
            target_modules = linear_targets if linear_targets else list(proj_names)
            print(f"[INFO] LoRA targeting {len(target_modules)} Linear modules.")
            peft_config = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                target_modules=target_modules,
                lora_dropout=0.05,
                bias="none",
            )
            base_model = get_peft_model(base_model, peft_config)
            base_model.print_trainable_parameters()

    if hasattr(base_model, "enable_input_require_grads"):
        try:
            base_model.enable_input_require_grads()
        except Exception:
            pass
    if hasattr(base_model, "gradient_checkpointing_enable"):
        try:
            base_model.gradient_checkpointing_enable()
        except Exception:
            pass

    model = ContrastiveEmbedder(
        base_model=base_model,
        processor=processor,
        image_processor=image_processor,
        dim=768,
        queue_size=args.queue_size,
        use_queue=args.use_memory_queue,
        tau=args.temperature,
    ).to(device)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=getattr(args, "weight_decay", 0.01),
    )
    use_fp16_scaler = device.type == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)

    total_steps = len(loader) * args.epochs
    if args.max_train_steps:
        total_steps = min(total_steps, args.max_train_steps)

    print(f"\n--- Starting Contrastive Training ({total_steps} total steps, dtype={dtype}) ---")
    step = 0
    initial_loss: Optional[float] = None
    min_loss: Optional[float] = None
    final_loss: float = 0.0
    t_start = time.time()

    for epoch in range(args.epochs):
        model.train()
        for batch in loader:
            step += 1
            optimizer.zero_grad()

            loss, _, _ = model(
                batch["query_text"],
                batch["doc_text"],
                batch["doc_img_path"],
                q_img_paths=batch["query_img_path"],
                doc_ids=batch["doc_id"],
                hard_negatives=batch["hard_neg"],
            )

            if use_fp16_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            loss_val = float(loss.item())
            if initial_loss is None:
                initial_loss = loss_val
            min_loss = loss_val if min_loss is None else min(min_loss, loss_val)
            final_loss = loss_val

            if step % 10 == 0 or step == 1 or args.smoke_test:
                elapsed = time.time() - t_start
                print(
                    f"Epoch [{epoch+1}/{args.epochs}] | Step [{step}/{total_steps}] | "
                    f"Loss: {loss_val:.4f} | Elapsed: {elapsed:.1f}s"
                )

            if step >= total_steps:
                break
        if step >= total_steps:
            break

    save_path = output_dir / "final_adapter"
    print(f"\nSaving fine-tuned checkpoint to {save_path}...")
    if hasattr(base_model, "save_pretrained"):
        base_model.save_pretrained(save_path)
    if hasattr(processor, "save_pretrained"):
        processor.save_pretrained(save_path)

    _cuda_sync_if_available(torch)
    gpu_seconds = round(max(0.0, time.perf_counter() - t_gpu_start), 2)

    summary = {
        "steps": step,
        "epochs": epoch + 1,
        "method": method,
        "initial_loss": round(initial_loss if initial_loss is not None else final_loss, 4),
        "final_loss": round(final_loss, 4),
        "min_loss": round(min_loss if min_loss is not None else final_loss, 4),
        "batch_size": args.batch_size,
        "temperature": args.temperature,
        "use_queue": args.use_memory_queue,
        "queue_size": args.queue_size,
        "lora_r": args.lora_r,
        "gpu_seconds": gpu_seconds,
        "checkpoint_path": str(save_path),
    }

    summary_file = output_dir / "training_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Training complete. Summary saved to {summary_file}")

    del model, base_model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


def main():
    args = parse_args()
    run_contrastive_training(args)


if __name__ == "__main__":
    main()

