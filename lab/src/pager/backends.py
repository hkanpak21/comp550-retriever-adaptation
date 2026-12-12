"""Reusable encoder, decoder, and lexical backends for Pager sandbox tools.

Supports two modes via ``PAGER_BACKEND_MODE``:
- ``real`` (default): loads EmbeddingGemma 2 and Qwen3-VL-8B-Instruct (or an
  OpenAI-compatible vLLM endpoint via ``PAGER_DECODER_URL``) and measures GPU
  time with ``torch.cuda.synchronize()``.
- ``mock``: deterministic CPU-only hashed bag-of-tokens embeddings and template
  query generation for fast unit tests and offline dry runs.
"""

from __future__ import annotations

import base64
import contextlib
import gc
import hashlib
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def get_backend_mode() -> str:
    """Return 'mock' or 'real' based on PAGER_BACKEND_MODE."""
    mode = os.environ.get("PAGER_BACKEND_MODE", "real").strip().lower()
    return "mock" if mode == "mock" else "real"


def _cuda_sync_if_available() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


@contextlib.contextmanager
def cuda_timer() -> Iterator[Dict[str, float]]:
    """Measure elapsed wall-clock seconds, synchronizing CUDA before start and end."""
    _cuda_sync_if_available()
    t0 = time.perf_counter()
    box = {"seconds": 0.0}
    try:
        yield box
    finally:
        _cuda_sync_if_available()
        box["seconds"] = max(0.0, time.perf_counter() - t0)


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


class SimpleBM25:
    """Lightweight pure-Python BM25 scorer over corpus text and image captions."""

    def __init__(self, texts: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: List[Counter] = []
        self.doc_lens: List[int] = []
        df: Counter = Counter()
        for t in texts:
            toks = _tokenize(t)
            c = Counter(toks)
            self.docs.append(c)
            self.doc_lens.append(len(toks))
            for tok in c:
                df[tok] += 1
        self.n_docs = len(texts)
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        if self.avgdl <= 0:
            self.avgdl = 1.0
        self.idf: Dict[str, float] = {
            tok: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def score_query(self, query: str) -> np.ndarray:
        """Return min-max normalized BM25 scores in [0, 1] over all corpus docs."""
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if self.n_docs == 0:
            return scores
        q_toks = _tokenize(query)
        if not q_toks:
            return scores
        for i, doc_tf in enumerate(self.docs):
            dl = self.doc_lens[i]
            s = 0.0
            for tok in q_toks:
                tf = doc_tf.get(tok, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(tok, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                s += idf * (tf * (self.k1 + 1.0)) / denom
            scores[i] = s
        max_s = float(scores.max())
        if max_s > 0.0:
            scores /= max_s
        return scores

    def score_queries(self, queries: List[str]) -> np.ndarray:
        """Return (N_queries, N_docs) matrix of per-query normalized BM25 scores."""
        if not queries:
            return np.zeros((0, self.n_docs), dtype=np.float32)
        return np.vstack([self.score_query(q) for q in queries])


def _mock_embed_text(text: str, dim: int) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    toks = _tokenize(text)
    if not toks:
        toks = ["empty"]
    for tok in toks:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % dim
        sign = 1.0 if ((val >> 16) & 1) else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec /= norm
    else:
        vec[0] = 1.0
    return vec


class EncoderBackend:
    """Loads EmbeddingGemma 2 (base, LoRA, or full checkpoint) and encodes units."""

    def __init__(
        self,
        base_model_name: Optional[str] = None,
        dim: int = 768,
        device: str = "cuda",
    ):
        self.base_model_name = base_model_name or os.environ.get(
            "PAGER_ENCODER_MODEL", "google/embeddinggemma-2"
        )
        self.dim = dim
        self.requested_device = device
        self.device = device
        self.backend: Optional[str] = None
        self.st_model = None
        self.model = None
        self.processor = None
        self.tokenizer = None
        self.image_processor = None
        self._loaded_key: Optional[str] = None

    def load(self, checkpoint_path: Optional[Path] = None) -> None:
        key = str(checkpoint_path.resolve()) if checkpoint_path is not None else "base"
        if self._loaded_key == key and self.backend is not None:
            return

        if get_backend_mode() == "mock":
            self.backend = "mock"
            self._loaded_key = key
            return

        self.unload()
        import torch

        self.device = (
            "cuda"
            if (self.requested_device == "cuda" and torch.cuda.is_available())
            else "cpu"
        )
        dtype = (
            torch.bfloat16
            if (self.device == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if self.device == "cuda" else torch.float32)
        )

        # For base weights, try SentenceTransformer first (matches frozen baseline)
        if checkpoint_path is None:
            try:
                from sentence_transformers import SentenceTransformer

                self.st_model = SentenceTransformer(
                    self.base_model_name,
                    config_kwargs={"audio_config": None},
                    model_kwargs={"torch_dtype": dtype},
                    device=self.device,
                    trust_remote_code=True,
                )
                self.backend = "sentence-transformers"
                self._loaded_key = key
                return
            except Exception:
                self.st_model = None

        from transformers import AutoModel

        is_peft = checkpoint_path is not None and (checkpoint_path / "adapter_config.json").exists()
        proc_source = (
            str(checkpoint_path)
            if (checkpoint_path is not None and (checkpoint_path / "tokenizer_config.json").exists())
            else self.base_model_name
        )
        self._load_processors(proc_source)

        if is_peft:
            from peft import PeftModel

            base = AutoModel.from_pretrained(
                self.base_model_name,
                torch_dtype=dtype,
                trust_remote_code=True,
            )
            self.model = PeftModel.from_pretrained(base, str(checkpoint_path)).to(self.device)
        else:
            model_source = str(checkpoint_path) if checkpoint_path is not None else self.base_model_name
            self.model = AutoModel.from_pretrained(
                model_source,
                torch_dtype=dtype,
                trust_remote_code=True,
            ).to(self.device)

        self.model.eval()
        self.backend = "transformers"
        self._loaded_key = key

    def _load_processors(self, source: str) -> None:
        try:
            from transformers import AutoProcessor

            self.processor = AutoProcessor.from_pretrained(source, trust_remote_code=True)
            self.tokenizer = None
            self.image_processor = None
        except Exception:
            from transformers import AutoImageProcessor, AutoTokenizer

            self.processor = None
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    source, extra_special_tokens={}, trust_remote_code=True
                )
            except Exception:
                self.tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=True)
            try:
                self.image_processor = AutoImageProcessor.from_pretrained(
                    source, trust_remote_code=True
                )
            except Exception:
                self.image_processor = None

    def unload(self) -> None:
        self.st_model = None
        self.model = None
        self.processor = None
        self.tokenizer = None
        self.image_processor = None
        self.backend = None
        self._loaded_key = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    @staticmethod
    def _pool_outputs(outputs: Any, attention_mask: Any = None) -> Any:
        import torch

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
        return torch.nn.functional.normalize(emb, p=2, dim=-1)

    def encode_texts(self, texts: List[str], batch_size: int = 64) -> Tuple[np.ndarray, float]:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32), 0.0

        if get_backend_mode() == "mock" or self.backend == "mock":
            embs = np.vstack([_mock_embed_text(t, self.dim) for t in texts]).astype(np.float32)
            return embs, round(0.002 * len(texts), 4)

        if self.backend is None:
            self.load(None)

        with cuda_timer() as timer:
            if self.backend == "sentence-transformers":
                embs = self.st_model.encode(
                    texts,
                    batch_size=batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                ).astype(np.float32)
            else:
                import torch

                all_embs = []
                for i in range(0, len(texts), batch_size):
                    batch = texts[i : i + batch_size]
                    if self.processor is not None:
                        inputs = self.processor(
                            text=batch, return_tensors="pt", padding=True, truncation=True
                        )
                    else:
                        inputs = self.tokenizer(
                            batch, return_tensors="pt", padding=True, truncation=True
                        )
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    with torch.no_grad():
                        emb = self._pool_outputs(
                            self.model(**inputs), attention_mask=inputs.get("attention_mask")
                        )
                        all_embs.append(emb.cpu().to(torch.float32).numpy())
                embs = np.concatenate(all_embs, axis=0)
        return embs, timer["seconds"]

    def encode_images(
        self,
        image_paths: List[Path],
        batch_size: int = 8,
        fallback_texts: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, float]:
        if not image_paths:
            return np.empty((0, self.dim), dtype=np.float32), 0.0

        if get_backend_mode() == "mock" or self.backend == "mock":
            embs = []
            for idx, p in enumerate(image_paths):
                hint = fallback_texts[idx] if fallback_texts and idx < len(fallback_texts) else ""
                seed_text = hint.strip() or p.stem.replace("_", " ")
                embs.append(_mock_embed_text(seed_text, self.dim))
            return np.vstack(embs).astype(np.float32), round(0.006 * len(image_paths), 4)

        if self.backend is None:
            self.load(None)

        from PIL import Image

        with cuda_timer() as timer:
            all_embs = []
            for i in range(0, len(image_paths), batch_size):
                batch_paths = image_paths[i : i + batch_size]
                batch_imgs = []
                for p in batch_paths:
                    try:
                        img = Image.open(p).convert("RGB")
                    except Exception:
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
                    ).astype(np.float32)
                    all_embs.append(batch_emb)
                else:
                    import torch

                    for img in batch_imgs:
                        if self.processor is not None:
                            inputs = self.processor(images=[img], return_tensors="pt")
                        elif self.image_processor is not None:
                            inputs = self.image_processor(images=[img], return_tensors="pt")
                        else:
                            raise RuntimeError("No image processor available on encoder backend")
                        inputs = {k: v.to(self.device) for k, v in inputs.items()}
                        with torch.no_grad():
                            emb = self._pool_outputs(
                                self.model(**inputs), attention_mask=inputs.get("attention_mask")
                            )
                            all_embs.append(emb[:1].cpu().to(torch.float32).numpy())
        return np.concatenate(all_embs, axis=0), timer["seconds"]

    def encode_corpus(
        self,
        units: List[Dict[str, Any]],
        data_dir: Path,
        text_bs: int = 64,
        img_bs: int = 8,
    ) -> Tuple[np.ndarray, float]:
        """Encode heterogeneous text/image units in their original list order."""
        n = len(units)
        if n == 0:
            return np.empty((0, self.dim), dtype=np.float32), 0.0

        text_indices = [i for i, u in enumerate(units) if u.get("modality", "text") != "image"]
        img_indices = [i for i, u in enumerate(units) if u.get("modality") == "image"]

        out = np.zeros((n, self.dim), dtype=np.float32)
        total_gpu = 0.0

        if text_indices:
            texts = [units[i].get("content") or units[i].get("caption") or "" for i in text_indices]
            t_emb, t_sec = self.encode_texts(texts, batch_size=text_bs)
            total_gpu += t_sec
            for pos, row_emb in zip(text_indices, t_emb):
                out[pos] = row_emb

        if img_indices:
            img_paths = [
                (data_dir / units[i]["image_path"])
                if units[i].get("image_path")
                else (data_dir / "__missing__.jpg")
                for i in img_indices
            ]
            captions = [units[i].get("caption") or units[i].get("content") or "" for i in img_indices]
            i_emb, i_sec = self.encode_images(
                img_paths, batch_size=img_bs, fallback_texts=captions
            )
            if i_emb.shape[0] != len(img_indices):
                raise RuntimeError(
                    f"encode_images returned {i_emb.shape[0]} rows for {len(img_indices)} images"
                )
            total_gpu += i_sec
            for pos, row_emb in zip(img_indices, i_emb):
                out[pos] = row_emb

        return out, total_gpu

    def encode_queries(
        self,
        queries: List[Dict[str, Any]],
        data_dir: Path,
        text_bs: int = 64,
    ) -> Tuple[np.ndarray, float]:
        """Encode text-only and multimodal (query_text + query_image) queries."""
        n = len(queries)
        if n == 0:
            return np.empty((0, self.dim), dtype=np.float32), 0.0

        text_indices = [i for i, q in enumerate(queries) if not q.get("query_image")]
        mm_indices = [i for i, q in enumerate(queries) if q.get("query_image")]

        out = np.zeros((n, self.dim), dtype=np.float32)
        total_gpu = 0.0

        if text_indices:
            t_texts = [queries[i].get("query_text") or "" for i in text_indices]
            t_emb, t_sec = self.encode_texts(t_texts, batch_size=text_bs)
            total_gpu += t_sec
            for pos, row_emb in zip(text_indices, t_emb):
                out[pos] = row_emb

        if mm_indices:
            if get_backend_mode() == "mock" or self.backend == "mock":
                for pos in mm_indices:
                    q = queries[pos]
                    seed = f"{q.get('query_text', '')} {Path(str(q['query_image'])).stem}".strip()
                    out[pos] = _mock_embed_text(seed, self.dim)
                total_gpu += round(0.006 * len(mm_indices), 4)
            else:
                if self.backend is None:
                    self.load(None)
                from PIL import Image

                with cuda_timer() as timer:
                    for pos in mm_indices:
                        q = queries[pos]
                        q_text = q.get("query_text") or ""
                        img_path = data_dir / str(q["query_image"])
                        try:
                            img = Image.open(img_path).convert("RGB")
                            img.thumbnail((512, 512))
                        except Exception:
                            img = Image.new("RGB", (224, 224), color=(128, 128, 128))

                        if self.backend == "sentence-transformers":
                            try:
                                emb = self.st_model.encode(
                                    [{"text": q_text, "image": img}],
                                    batch_size=1,
                                    show_progress_bar=False,
                                    convert_to_numpy=True,
                                    normalize_embeddings=True,
                                ).astype(np.float32)[0]
                                out[pos] = emb
                                continue
                            except Exception:
                                pass

                        if self.processor is not None:
                            import torch

                            img_tok = getattr(self.processor, "image_token", None) or "<|image|>"
                            prompt = q_text if img_tok in q_text else f"{img_tok}\n{q_text}"
                            inputs = self.processor(
                                text=[prompt],
                                images=[img],
                                return_tensors="pt",
                                padding=True,
                                truncation=True,
                            )
                            inputs = {k: v.to(self.device) for k, v in inputs.items()}
                            with torch.no_grad():
                                emb_t = self._pool_outputs(
                                    self.model(**inputs),
                                    attention_mask=inputs.get("attention_mask"),
                                )
                            out[pos] = emb_t.cpu().to(torch.float32).numpy()[0]
                        else:
                            t_emb, _ = self.encode_texts([q_text], batch_size=1)
                            out[pos] = t_emb[0]
                total_gpu += timer["seconds"]

        return out, total_gpu


class DecoderBackend:
    """Universal multimodal decoder (Qwen/Qwen3-VL-8B-Instruct, vLLM URL, or mock)."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        vllm_url: Optional[str] = None,
        device: str = "cuda",
    ):
        self.model_name = model_name or os.environ.get(
            "PAGER_DECODER_MODEL", "Qwen/Qwen3-VL-8B-Instruct"
        )
        self.vllm_url = (
            vllm_url if vllm_url is not None else os.environ.get("PAGER_DECODER_URL", "")
        ).strip()
        self.served_model_name = (
            os.environ.get("PAGER_DECODER_SERVED_NAME", "").strip() or self.model_name
        )
        self.max_tokens = int(os.environ.get("PAGER_DECODER_MAX_TOKENS", "48"))
        self.vllm_concurrency = max(1, int(os.environ.get("PAGER_DECODER_CONCURRENCY", "16")))
        self.requested_device = device
        self.device = device
        self.model = None
        self.processor = None

    def _load_hf(self) -> None:
        if self.model is not None and self.processor is not None:
            return
        import torch
        from transformers import AutoProcessor

        self.device = (
            "cuda"
            if (self.requested_device == "cuda" and torch.cuda.is_available())
            else "cpu"
        )
        dtype = (
            torch.bfloat16
            if (self.device == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if self.device == "cuda" else torch.float32)
        )
        self.processor = AutoProcessor.from_pretrained(self.model_name, trust_remote_code=True)

        model_cls = None
        for cls_name in (
            "AutoModelForImageTextToText",
            "AutoModelForVision2Seq",
            "AutoModelForCausalLM",
        ):
            try:
                import transformers

                model_cls = getattr(transformers, cls_name)
                break
            except AttributeError:
                continue
        if model_cls is None:
            raise RuntimeError("No suitable transformers model class found for decoder")

        load_kwargs: Dict[str, Any] = {
            "torch_dtype": dtype,
            "device_map": "auto" if self.device == "cuda" else None,
            "trust_remote_code": True,
        }
        try:
            self.model = model_cls.from_pretrained(
                self.model_name,
                attn_implementation="sdpa",
                **load_kwargs,
            )
        except (TypeError, ValueError):
            self.model = model_cls.from_pretrained(self.model_name, **load_kwargs)
        if self.device != "cuda":
            self.model = self.model.to(self.device)
        self.model.eval()

    def unload(self) -> None:
        self.model = None
        self.processor = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    @staticmethod
    def _clean_question(raw: str) -> str:
        line = (raw or "").strip().splitlines()[0].strip()
        line = re.sub(r"^(?:Query|Question|Soru)\s*:\s*", "", line, flags=re.I).strip()
        return line.strip('"\'')

    def _generate_one_vllm(
        self, unit: Dict[str, Any], data_dir: Path, query_style: str
    ) -> str:
        date_val = unit.get("date") or (unit.get("raw") or {}).get("date")
        date_hint = f"\nRecord date: {date_val}" if date_val else ""
        prompt = (
            f"Write one concise search query matching this style: {query_style}.\n"
            f"Output only the query text, with no preamble or quotes.{date_hint}"
        )
        if unit.get("modality") == "image" and unit.get("image_path"):
            img_path = data_dir / unit["image_path"]
            content: Any = [{"type": "text", "text": prompt}]
            if img_path.exists():
                from PIL import Image

                img = Image.open(img_path).convert("RGB")
                img.thumbnail((512, 512))
                import io

                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=85)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                content.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                )
            elif unit.get("caption"):
                content = f"{prompt}\n\nImage description:\n{unit['caption'][:1500]}"
        else:
            snippet = (unit.get("content") or unit.get("caption") or "")[:2000]
            content = f"{prompt}\n\nDocument:\n{snippet}"

        payload = {
            "model": self.served_model_name,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.7,
            "max_tokens": self.max_tokens,
        }
        url = self.vllm_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get("PAGER_DECODER_API_KEY", "")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        body = json.dumps(payload).encode("utf-8")
        last_err: Optional[Exception] = None
        for attempt, backoff in enumerate((0.5, 1.0, 0.0), start=1):
            req = urllib.request.Request(url, data=body, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=120.0) as resp:
                    data = json.loads(resp.read())
                return self._clean_question(data["choices"][0]["message"]["content"])
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
                last_err = exc
                if attempt < 3 and backoff > 0:
                    time.sleep(backoff)
        if last_err is not None:
            raise last_err
        return ""

    def _generate_one_hf(
        self, unit: Dict[str, Any], data_dir: Path, query_style: str
    ) -> str:
        import torch
        from PIL import Image

        self._load_hf()
        date_val = unit.get("date") or (unit.get("raw") or {}).get("date")
        date_hint = f"\nRecord date: {date_val}" if date_val else ""
        prompt = (
            f"Write one concise search query matching this style: {query_style}.\n"
            f"Output only the query text, with no preamble or quotes.{date_hint}"
        )
        images = None
        if unit.get("modality") == "image" and unit.get("image_path"):
            img_path = data_dir / unit["image_path"]
            if img_path.exists():
                img = Image.open(img_path).convert("RGB")
                img.thumbnail((768, 768))
                images = [img]
                messages = [
                    {
                        "role": "user",
                        "content": [{"type": "image"}, {"type": "text", "text": prompt}],
                    }
                ]
            else:
                messages = [
                    {
                        "role": "user",
                        "content": f"{prompt}\n\nImage description:\n{(unit.get('caption') or '')[:1500]}",
                    }
                ]
        else:
            snippet = (unit.get("content") or unit.get("caption") or "")[:2000]
            messages = [{"role": "user", "content": f"{prompt}\n\nDocument:\n{snippet}"}]

        if hasattr(self.processor, "apply_chat_template"):
            chat_text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            chat_text = prompt

        proc_kwargs: Dict[str, Any] = {"text": [chat_text], "return_tensors": "pt", "padding": True}
        if images is not None:
            proc_kwargs["images"] = images
        inputs = self.processor(**proc_kwargs)
        model_device = next(self.model.parameters()).device
        inputs = {k: v.to(model_device) for k, v in inputs.items()}
        with torch.no_grad():
            out_ids = self.model.generate(**inputs, max_new_tokens=96, do_sample=True, temperature=0.7)
        prompt_len = inputs["input_ids"].shape[1]
        gen_ids = out_ids[:, prompt_len:]
        decoded = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        return self._clean_question(decoded)

    def _generate_one_mock(self, unit: Dict[str, Any], query_style: str, rng: random.Random) -> str:
        raw = (unit.get("caption") or unit.get("content") or unit.get("global_id") or "").strip()
        # Strip User:/Assistant: prefixes for cleaner mock questions
        cleaned = re.sub(r"\b(?:User|Assistant)\s*:\s*", " ", raw)
        toks = _tokenize(cleaned)
        # Keep informative tokens if available
        content_toks = [t for t in toks if len(t) >= 4][:10] or toks[:8] or ["item"]
        rng.shuffle(content_toks)
        chosen = " ".join(content_toks[:6])
        style_hint = " ".join(_tokenize(query_style)[:4])
        if unit.get("_query_image_path"):
            return f"Using the attached image, what does the record say about {chosen} ({style_hint})?"
        if unit.get("modality") == "image":
            return f"Find the image showing {chosen} ({style_hint})?"
        return f"What does the record say about {chosen} ({style_hint})?"

    def generate_queries(
        self,
        units: List[Dict[str, Any]],
        data_dir: Path,
        query_style: str,
        seed: int = 0,
        id_prefix: str = "q",
    ) -> Tuple[List[Dict[str, Any]], float]:
        """Generate one synthetic query per unit and return (pairs, gpu_seconds)."""
        if not units:
            return [], 0.0

        rng = random.Random(seed)
        mode = get_backend_mode()
        pairs: List[Dict[str, Any]] = []

        if mode == "mock":
            for i, u in enumerate(units):
                q_text = self._generate_one_mock(u, query_style, rng)
                pair: Dict[str, Any] = {
                    "query_id": f"{id_prefix}-{i + 1:05d}",
                    "query_text": q_text,
                    "target_global_id": u["global_id"],
                    "target_modality": u.get("modality", "text"),
                    "scenario": u.get("scenario", "default"),
                    "point": (
                        "SYNTH_MM"
                        if u.get("_query_image_path")
                        else ("SYNTH_IMG" if u.get("modality") == "image" else "SYNTH_TEXT")
                    ),
                }
                if u.get("_query_image_path"):
                    pair["query_image"] = u["_query_image_path"]
                    pair["query_modality"] = "multimodal_query"
                pairs.append(pair)
            return pairs, round(0.05 * len(units), 4)

        with cuda_timer() as timer:
            if self.vllm_url:
                def _worker(idx_unit: Tuple[int, Dict[str, Any]]) -> Tuple[int, str]:
                    idx, u = idx_unit
                    try:
                        q_text = self._generate_one_vllm(u, data_dir, query_style)
                    except Exception:
                        q_text = ""
                    if not q_text:
                        q_text = self._generate_one_mock(
                            u, query_style, random.Random(seed + idx)
                        )
                    return idx, q_text

                max_workers = min(self.vllm_concurrency, len(units))
                results_by_idx: List[Optional[str]] = [None] * len(units)
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    for idx, q_text in pool.map(_worker, enumerate(units)):
                        results_by_idx[idx] = q_text

                for i, u in enumerate(units):
                    q_text = results_by_idx[i] or self._generate_one_mock(
                        u, query_style, random.Random(seed + i)
                    )
                    pair: Dict[str, Any] = {
                        "query_id": f"{id_prefix}-{i + 1:05d}",
                        "query_text": q_text,
                        "target_global_id": u["global_id"],
                        "target_modality": u.get("modality", "text"),
                        "scenario": u.get("scenario", "default"),
                        "point": (
                            "SYNTH_MM"
                            if u.get("_query_image_path")
                            else ("SYNTH_IMG" if u.get("modality") == "image" else "SYNTH_TEXT")
                        ),
                    }
                    if u.get("_query_image_path"):
                        pair["query_image"] = u["_query_image_path"]
                        pair["query_modality"] = "multimodal_query"
                    pairs.append(pair)
            else:
                pairs = self._generate_batched_hf(units, data_dir, query_style, rng, id_prefix)
        return pairs, timer["seconds"]

    def _generate_batched_hf(
        self,
        units: List[Dict[str, Any]],
        data_dir: Path,
        query_style: str,
        rng: random.Random,
        id_prefix: str,
    ) -> List[Dict[str, Any]]:
        import torch
        from PIL import Image

        self._load_hf()
        if hasattr(self.processor, "tokenizer") and self.processor.tokenizer is not None:
            self.processor.tokenizer.padding_side = "left"

        prompt = (
            f"Write one concise search query matching this style: {query_style}.\n"
            "Output only the query text, with no preamble or quotes."
        )
        def _img_rel_for_unit(u: Dict[str, Any]) -> Optional[str]:
            rel = u.get("_query_image_path") or (
                u.get("image_path") if u.get("modality") == "image" else None
            )
            if rel and (data_dir / str(rel)).exists():
                return str(rel)
            return None

        img_idx = [i for i, u in enumerate(units) if _img_rel_for_unit(u) is not None]
        img_set = set(img_idx)
        text_idx = [i for i in range(len(units)) if i not in img_set]
        results: List[Optional[str]] = [None] * len(units)

        def _run_batch(batch_indices: List[int], is_img: bool) -> None:
            chat_texts: List[str] = []
            batch_images: List[Any] = []
            for idx in batch_indices:
                u = units[idx]
                date_val = u.get("date") or (u.get("raw") or {}).get("date")
                u_prompt = f"{prompt}\nRecord date: {date_val}" if date_val else prompt
                img_rel = _img_rel_for_unit(u) if is_img else None
                if is_img and img_rel is not None:
                    img = Image.open(data_dir / img_rel).convert("RGB")
                    img.thumbnail((512, 512))
                    batch_images.append(img)
                    if u.get("_query_image_path"):
                        snippet = (u.get("content") or u.get("caption") or "")[:1000]
                        mm_text = (
                            f"{u_prompt}\nThe user is attaching this image as part of their query "
                            f"(e.g. 'this picture' / 'the image shown'). Write a concise question "
                            f"linking this image to the target record:\n{snippet}"
                        )
                        msgs = [
                            {
                                "role": "user",
                                "content": [{"type": "image"}, {"type": "text", "text": mm_text}],
                            }
                        ]
                    else:
                        msgs = [
                            {
                                "role": "user",
                                "content": [{"type": "image"}, {"type": "text", "text": u_prompt}],
                            }
                        ]
                else:
                    snippet = (u.get("content") or u.get("caption") or "")[:1500]
                    msgs = [{"role": "user", "content": f"{u_prompt}\n\nDocument:\n{snippet}"}]

                if hasattr(self.processor, "apply_chat_template"):
                    chat_texts.append(
                        self.processor.apply_chat_template(
                            msgs, tokenize=False, add_generation_prompt=True
                        )
                    )
                else:
                    chat_texts.append(prompt)

            proc_kwargs: Dict[str, Any] = {
                "text": chat_texts,
                "return_tensors": "pt",
                "padding": True,
            }
            if is_img and batch_images:
                proc_kwargs["images"] = batch_images
            inputs = self.processor(**proc_kwargs)
            model_device = next(self.model.parameters()).device
            inputs = {k: v.to(model_device) for k, v in inputs.items()}
            with torch.no_grad():
                out_ids = self.model.generate(
                    **inputs, max_new_tokens=self.max_tokens, do_sample=True, temperature=0.7
                )
            prompt_len = inputs["input_ids"].shape[1]
            decoded_list = self.processor.batch_decode(
                out_ids[:, prompt_len:], skip_special_tokens=True
            )
            for idx, dec_raw in zip(batch_indices, decoded_list):
                results[idx] = self._clean_question(dec_raw)

        text_bs = max(1, int(os.environ.get("PAGER_DECODER_TEXT_BATCH", "16")))
        img_bs = max(1, int(os.environ.get("PAGER_DECODER_IMG_BATCH", "8")))
        for s in range(0, len(text_idx), text_bs):
            _run_batch(text_idx[s : s + text_bs], is_img=False)
        for s in range(0, len(img_idx), img_bs):
            _run_batch(img_idx[s : s + img_bs], is_img=True)

        pairs: List[Dict[str, Any]] = []
        for i, u in enumerate(units):
            q_text = results[i] or self._generate_one_mock(u, query_style, rng)
            pair: Dict[str, Any] = {
                "query_id": f"{id_prefix}-{i + 1:05d}",
                "query_text": q_text,
                "target_global_id": u["global_id"],
                "target_modality": u.get("modality", "text"),
                "scenario": u.get("scenario", "default"),
                "point": (
                    "SYNTH_MM"
                    if u.get("_query_image_path")
                    else ("SYNTH_IMG" if u.get("modality") == "image" else "SYNTH_TEXT")
                ),
            }
            if u.get("_query_image_path"):
                pair["query_image"] = u["_query_image_path"]
                pair["query_modality"] = "multimodal_query"
            pairs.append(pair)
        return pairs
