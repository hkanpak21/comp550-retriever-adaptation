"""Universal 8-tool sandbox for the Pager first-stage agent loop.

Covers all four adaptation phases agreed on 2026-11-12:
1. Inspect & sample: Inspect Corpus, Sample Documents, Chunk Corpus
2. Probe & diagnose: Probe Retrieval
3. Enrich & build validation: Build Validation Set, Synthesize Pairs
4. Adapt & score: Train Encoder, Evaluate

Use ``pager.sandbox_tools:registry`` for raw-document tracks (e.g., Track 1)
and ``pager.sandbox_tools:track2_registry`` (omits ``Chunk Corpus``) for
pre-unitized tracks like Mem-Gallery.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import types
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .backends import DecoderBackend, EncoderBackend, SimpleBM25, get_backend_mode
from .tools import Registry, ToolContext, ToolError, ToolResult

try:
    from eval.retrieval import compute_cosine_similarity_matrix, evaluate_retrieval
except ImportError:
    from lab.src.eval.retrieval import compute_cosine_similarity_matrix, evaluate_retrieval

try:
    from train.finetune_contrastive import run_contrastive_training
except ImportError:
    from lab.src.train.finetune_contrastive import run_contrastive_training

registry = Registry()

_RESERVED_META_KEYS = {"global_id", "unit_id", "id", "modality", "content", "text", "caption", "image_path"}


# --------------------------------------------------------------------- helpers


def _normalize_unit(row: Dict[str, Any], idx: int) -> Dict[str, Any]:
    gid = str(row.get("global_id") or row.get("id") or row.get("unit_id") or f"unit-{idx}")
    modality = str(row.get("modality") or ("image" if row.get("image_path") else "text")).lower()
    content = row.get("content") if row.get("content") is not None else row.get("text")
    caption = row.get("caption")
    image_path = row.get("image_path")
    scenario = str(row.get("scenario") or row.get("court") or "default")
    meta = {k: v for k, v in row.items() if k not in _RESERVED_META_KEYS}
    return {
        "global_id": gid,
        "unit_id": str(row.get("unit_id") or gid),
        "modality": modality,
        "content": str(content) if content is not None else "",
        "caption": str(caption) if caption is not None else "",
        "image_path": str(image_path) if image_path is not None else None,
        "scenario": scenario,
        "meta": meta,
        "raw": row,
    }


def _active_corpus_path(ctx: ToolContext) -> Path:
    custom = ctx.state.get("active_corpus_path")
    if custom:
        return Path(custom)
    p = ctx.data_dir / "corpus.jsonl"
    if not p.exists():
        raise ToolError(f"corpus file not found at {p}")
    return p


def _active_corpus_id(ctx: ToolContext) -> str:
    return str(ctx.state.get("active_corpus_id", "corpus-base"))


def _load_corpus(ctx: ToolContext) -> List[Dict[str, Any]]:
    path = _active_corpus_path(ctx)
    cache = ctx.state.setdefault("loaded_corpora", {})
    key = str(path.resolve())
    if key in cache:
        return cache[key]
    units: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            units.append(_normalize_unit(json.loads(line), i))
    if not units:
        raise ToolError(f"corpus at {path} is empty")
    cache[key] = units
    return units


def _get_encoder(ctx: ToolContext) -> EncoderBackend:
    enc = ctx.state.get("encoder_backend")
    if enc is None:
        enc = EncoderBackend()
        ctx.state["encoder_backend"] = enc
    return enc


def _get_decoder(ctx: ToolContext) -> DecoderBackend:
    dec = ctx.state.get("decoder_backend")
    if dec is None:
        dec = DecoderBackend()
        ctx.state["decoder_backend"] = dec
    return dec


_ARTIFACT_ID_RE = re.compile(r"^(pair|val|ckpt|corpus)s?[-_\s]*0*(\d+)$", re.I)


def _normalize_artifact_token(raw: str) -> str:
    s = (raw or "").strip().lower()
    m = _ARTIFACT_ID_RE.match(s)
    if m:
        prefix, num = m.group(1), int(m.group(2))
        canon_prefix = "pairs" if prefix == "pair" else prefix
        return f"{canon_prefix}-{num:03d}"
    return s.replace("_", "-")


def _resolve_artifact_id(
    requested: str,
    mapping: Dict[str, Any],
    kind: str,
    retry_hint: str,
) -> str:
    if requested in mapping:
        return requested
    req_norm = _normalize_artifact_token(requested)
    matches = [k for k in mapping if _normalize_artifact_token(k) == req_norm]
    if len(matches) == 1:
        return matches[0]
    avail = sorted(mapping.keys())
    if avail:
        raise ToolError(
            f"unknown {kind} {requested!r}. {retry_hint} Available {kind} ids: {avail}."
        )
    raise ToolError(f"unknown {kind} {requested!r}: none created yet. {retry_hint}")


def _resolve_checkpoint_path(ctx: ToolContext, checkpoint: str) -> Optional[Path]:
    if checkpoint.strip().lower() == "base":
        return None
    ckpts = ctx.state.get("checkpoints", {})
    resolved = _resolve_artifact_id(
        checkpoint,
        ckpts,
        kind="checkpoint",
        retry_hint="Use 'base' or one of the trained checkpoint ids.",
    )
    return Path(ckpts[resolved])


def _unit_searchable_text(u: Dict[str, Any]) -> str:
    if u["modality"] == "image":
        return u.get("caption") or u.get("content") or u["global_id"]
    return u.get("content") or u.get("caption") or ""


def _get_bm25(ctx: ToolContext, units: List[Dict[str, Any]]) -> SimpleBM25:
    corpus_id = _active_corpus_id(ctx)
    bm25_cache = ctx.state.setdefault("bm25_cache", {})
    if corpus_id not in bm25_cache:
        bm25_cache[corpus_id] = SimpleBM25([_unit_searchable_text(u) for u in units])
    return bm25_cache[corpus_id]


def _estimate_encode_cost(n_units: int) -> float:
    if get_backend_mode() == "mock":
        return 0.004 * n_units
    return max(5.0, 0.04 * n_units)


def _estimate_decode_cost(n_pairs: int) -> float:
    if get_backend_mode() == "mock":
        return 0.05 * n_pairs
    if os.environ.get("PAGER_DECODER_URL", "").strip():
        return max(5.0, 0.15 * n_pairs)
    return max(5.0, 0.25 * n_pairs)


def _estimate_train_cost(n_pairs: int, epochs: int, method: str) -> float:
    if get_backend_mode() == "mock":
        return 2.0 * epochs
    mult = 2.0 if method == "full" else 1.0
    return max(10.0, 0.05 * n_pairs * epochs * mult)


def _ensure_corpus_embeddings(
    ctx: ToolContext,
    checkpoint: str,
    units: List[Dict[str, Any]],
) -> Tuple[np.ndarray, float]:
    corpus_id = _active_corpus_id(ctx)
    cache = ctx.state.setdefault("corpus_cache", {})
    key = (checkpoint, corpus_id)
    if key in cache:
        return cache[key], 0.0

    ckpt_path = _resolve_checkpoint_path(ctx, checkpoint)
    est = _estimate_encode_cost(len(units))
    if est > ctx.gpu_seconds_left:
        raise ToolError(
            f"re-encoding {len(units)} units needs ~{est:.1f}s GPU, only {ctx.gpu_seconds_left:.1f}s left"
        )

    # Free decoder VRAM before loading encoder in real mode
    if get_backend_mode() != "mock" and "decoder_backend" in ctx.state:
        ctx.state["decoder_backend"].unload()

    enc = _get_encoder(ctx)
    enc.load(ckpt_path)
    embs, gpu_sec = enc.encode_corpus(units, ctx.data_dir)
    cache[key] = embs
    return embs, gpu_sec


def _stratified_sample(
    units: List[Dict[str, Any]],
    n: int,
    modality: str,
    seed: int,
    allow_replacement: bool = False,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    mod = modality.strip().lower()
    if mod not in ("all", "text", "image", "multimodal"):
        raise ToolError(
            f"modality must be 'all', 'text', 'image', or 'multimodal', got {modality!r}"
        )

    if mod in ("text", "image"):
        pool = [u for u in units if u["modality"] == mod]
        if not pool:
            raise ToolError(f"no corpus units with modality={mod!r}")
        if n <= len(pool):
            return rng.sample(pool, n)
        if not allow_replacement:
            raise ToolError(f"requested {n} unique {mod} units, only {len(pool)} available")
        return [rng.choice(pool) for _ in range(n)]

    # mod == "all" or "multimodal": balance across modalities present in pool
    text_pool = [u for u in units if u["modality"] != "image"]
    img_pool = [u for u in units if u["modality"] == "image"]
    if not text_pool or not img_pool:
        pool = text_pool or img_pool
        if not pool:
            raise ToolError("no eligible corpus units available")
        if n <= len(pool):
            return rng.sample(pool, n)
        if not allow_replacement:
            raise ToolError(f"requested {n} unique units, only {len(pool)} available")
        return [rng.choice(pool) for _ in range(n)]

    # Proportional-but-balanced allocation (at least 30% minority when possible)
    img_frac = max(0.3, min(0.7, len(img_pool) / len(units)))
    n_img = max(1, int(round(n * img_frac)))
    n_txt = n - n_img
    if not allow_replacement:
        n_img = min(n_img, len(img_pool))
        n_txt = min(n - n_img, len(text_pool))
        if n_img + n_txt < n:
            # Top up from whichever pool still has room
            extra_img = min(n - (n_img + n_txt), len(img_pool) - n_img)
            n_img += extra_img
            n_txt += min(n - (n_img + n_txt), len(text_pool) - n_txt)
        if n_img + n_txt < n:
            raise ToolError(f"requested {n} unique units, only {len(units)} available")
        chosen = rng.sample(text_pool, n_txt) + rng.sample(img_pool, n_img)
    else:
        chosen = [rng.choice(text_pool) for _ in range(n_txt)] + [
            rng.choice(img_pool) for _ in range(n_img)
        ]
    rng.shuffle(chosen)
    return chosen


def _attach_query_images(
    chosen: List[Dict[str, Any]],
    pool_units: List[Dict[str, Any]],
    modality: str,
    seed: int,
) -> List[Dict[str, Any]]:
    """Attach `_query_image_path` to multimodal-query targets without mutating corpus units."""
    mod = modality.strip().lower()
    if mod not in ("all", "multimodal"):
        return chosen

    img_pool = [
        u for u in pool_units if u.get("modality") == "image" and u.get("image_path")
    ]
    if not img_pool:
        return chosen

    by_scenario: Dict[str, List[Dict[str, Any]]] = {}
    for iu in img_pool:
        by_scenario.setdefault(str(iu.get("scenario", "default")), []).append(iu)

    rng = random.Random(seed + 7919)
    n = len(chosen)
    if mod == "multimodal":
        mm_indices = set(range(n))
    else:
        n_mm = max(1, round(0.12 * n)) if n >= 8 else 0
        mm_indices = set(rng.sample(range(n), n_mm)) if n_mm > 0 else set()

    out: List[Dict[str, Any]] = []
    for idx, u in enumerate(chosen):
        u_copy = dict(u)
        if idx in mm_indices:
            sc_imgs = by_scenario.get(str(u.get("scenario", "default")), []) or img_pool
            alt_imgs = [iu for iu in sc_imgs if iu.get("global_id") != u.get("global_id")]
            picked = (
                rng.choice(alt_imgs)
                if alt_imgs
                else (
                    u
                    if (u.get("modality") == "image" and u.get("image_path"))
                    else rng.choice(sc_imgs)
                )
            )
            u_copy["_query_image_path"] = picked["image_path"]
        out.append(u_copy)
    return out


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _save_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _detect_language(units: List[Dict[str, Any]]) -> str:
    sample_text = " ".join(_unit_searchable_text(u) for u in units[:50]).lower()
    tr_chars = sum(sample_text.count(ch) for ch in "çğıöşü")
    if tr_chars > 5:
        return "tr"
    return "en"


# ----------------------------------------------------------------------- tools


@registry.tool(
    name="Inspect Corpus",
    description="Corpus statistics: unit count, modality breakdown, length percentiles, metadata fields, and near-duplicates.",
    usage={},
    returns="a compact summary table of corpus statistics",
)
def inspect_corpus(ctx: ToolContext) -> ToolResult:
    units = _load_corpus(ctx)
    mod_counts = Counter(u["modality"] for u in units)
    word_lens = sorted(len(_unit_searchable_text(u).split()) for u in units)
    n = len(units)
    p50 = word_lens[n // 2]
    p95 = word_lens[min(n - 1, int(0.95 * n))]
    max_len = word_lens[-1]

    meta_keys: Counter = Counter()
    scenarios: Counter = Counter()
    hashes: Set[str] = set()
    dup_count = 0
    for u in units:
        for k in u["meta"]:
            meta_keys[k] += 1
        scenarios[u["scenario"]] += 1
        sig = hashlib.blake2b(
            " ".join(_unit_searchable_text(u).lower().split()).encode("utf-8"),
            digest_size=8,
        ).hexdigest()
        if sig in hashes:
            dup_count += 1
        else:
            hashes.add(sig)

    dup_pct = 100.0 * dup_count / max(1, n)
    lang = _detect_language(units)
    mod_str = ", ".join(f"{k}={v}" for k, v in sorted(mod_counts.items()))
    top_scenarios = ", ".join(f"{k}({v})" for k, v in scenarios.most_common(5))
    fields_str = ", ".join(sorted(meta_keys.keys())[:10]) or "none"

    obs = (
        f"Corpus ({_active_corpus_id(ctx)}): units={n} ({mod_str})\n"
        f"Word lengths: p50={p50}, p95={p95}, max={max_len} | est_lang={lang} | exact_dups={dup_pct:.1f}%\n"
        f"Metadata fields: [{fields_str}]\n"
        f"Scenarios/groups ({len(scenarios)} total, top 5): {top_scenarios}"
    )
    return ToolResult(
        observation=obs,
        gpu_seconds=0.0,
        metrics={
            "n_units": float(n),
            "n_text": float(mod_counts.get("text", 0)),
            "n_image": float(mod_counts.get("image", 0)),
        },
    )


@registry.tool(
    name="Sample Documents",
    description="Show a few corpus units cut to 600 chars, optionally filtered by field=value (e.g., modality=image or scenario=...).",
    usage={
        "n": "int, number of units to show, 1 to 5",
        "filter": "str, optional, key=value filter such as modality=image or scenario=Botany",
    },
    returns="the sampled units with ids, modality, metadata, and truncated content",
)
def sample_documents(ctx: ToolContext, n: int, filter: str = "") -> ToolResult:
    n_int = int(n)
    if not 1 <= n_int <= 5:
        raise ToolError("n must be between 1 and 5")

    units = _load_corpus(ctx)
    pool = units
    if filter.strip():
        if "=" not in filter:
            raise ToolError("filter must be in key=value format, e.g. modality=image")
        fkey, fval = [x.strip() for x in filter.split("=", 1)]
        fval_low = fval.lower()
        pool = []
        for u in units:
            if fkey == "modality" and u["modality"].lower() == fval_low:
                pool.append(u)
            elif fkey == "scenario" and fval_low in u["scenario"].lower():
                pool.append(u)
            elif fkey in u["meta"] and fval_low in str(u["meta"][fkey]).lower():
                pool.append(u)
            elif fkey in u["raw"] and fval_low in str(u["raw"][fkey]).lower():
                pool.append(u)
        if not pool:
            raise ToolError(f"no units matched filter {filter!r}")

    call_idx = ctx.state.setdefault("n_sample_calls", 0) + 1
    ctx.state["n_sample_calls"] = call_idx
    rng = random.Random(ctx.seed + call_idx * 97)
    chosen = rng.sample(pool, min(n_int, len(pool)))

    blocks = []
    for u in chosen:
        if u["modality"] == "image":
            body = f"image_path={u['image_path']} | caption={u['caption'][:500]}"
        else:
            body = u["content"][:600]
        blocks.append(f"[{u['global_id']}] modality={u['modality']} scenario={u['scenario']}\n{body}")

    return ToolResult(observation="\n---\n".join(blocks), gpu_seconds=0.0)


@registry.tool(
    name="Chunk Corpus",
    description="Split long text units into overlapping word chunks and set the chunked corpus as active.",
    usage={
        "chunk_size": "int, target words per chunk, 64 to 1024",
        "overlap": "int, overlapping words between adjacent chunks, 0 to 256",
    },
    returns="new corpus id and updated unit counts",
)
def chunk_corpus(ctx: ToolContext, chunk_size: int, overlap: int = 32) -> ToolResult:
    c_size = int(chunk_size)
    ov = int(overlap)
    if not 64 <= c_size <= 1024:
        raise ToolError("chunk_size must be between 64 and 1024")
    if not 0 <= ov < c_size or ov > 256:
        raise ToolError("overlap must be between 0 and min(256, chunk_size - 1)")

    # Always chunk from the original base corpus so repeated calls don't re-chunk chunks
    base_path = ctx.data_dir / "corpus.jsonl"
    if not base_path.exists():
        raise ToolError(f"base corpus not found at {base_path}")
    base_units = [_normalize_unit(r, i) for i, r in enumerate(_load_jsonl(base_path))]

    stride = c_size - ov
    chunked_rows: List[Dict[str, Any]] = []
    for u in base_units:
        if u["modality"] == "image":
            chunked_rows.append(dict(u["raw"]))
            continue
        words = u["content"].split()
        if len(words) <= c_size:
            chunked_rows.append(dict(u["raw"]))
            continue
        idx = 0
        for start in range(0, len(words), stride):
            slice_words = words[start : start + c_size]
            if not slice_words:
                break
            row = dict(u["raw"])
            row["global_id"] = f"{u['global_id']}::chunk_{idx}"
            row["unit_id"] = f"{u['unit_id']}::chunk_{idx}"
            row["parent_global_id"] = u["global_id"]
            row["content"] = " ".join(slice_words)
            chunked_rows.append(row)
            idx += 1
            if start + c_size >= len(words):
                break

    n = ctx.state.setdefault("n_corpora", 0) + 1
    ctx.state["n_corpora"] = n
    cid = f"corpus-{n:03d}"
    out_path = ctx.run_dir / "artifacts" / f"{cid}.jsonl"
    _save_jsonl(out_path, chunked_rows)

    ctx.state["active_corpus_path"] = str(out_path)
    ctx.state["active_corpus_id"] = cid
    ctx.state.setdefault("loaded_corpora", {}).pop(str(out_path.resolve()), None)
    ctx.state.setdefault("bm25_cache", {}).pop(cid, None)

    return ToolResult(
        observation=f"Created {cid} with {len(chunked_rows)} units (from {len(base_units)} base units, chunk_size={c_size}, overlap={ov}).",
        gpu_seconds=0.0,
        metrics={"n_units": float(len(chunked_rows))},
        artifacts={"corpus": cid},
    )


@registry.tool(
    name="Probe Retrieval",
    description="Run one ad-hoc query against a checkpoint index to inspect top-k retrieved units and scores.",
    usage={
        "query": "str, search query text to probe",
        "checkpoint": "str, checkpoint id or base",
        "top_k": "int, number of results to return, 1 to 10",
        "alpha_lexical": "float, optional BM25 lexical blend weight, 0.0 to 1.0",
    },
    returns="top-k retrieved unit ids, modalities, scores, and short snippets",
)
def probe_retrieval(
    ctx: ToolContext,
    query: str,
    checkpoint: str = "base",
    top_k: int = 5,
    alpha_lexical: float = 0.0,
) -> ToolResult:
    if not query.strip():
        raise ToolError("query must be non-empty")
    k = int(top_k)
    if not 1 <= k <= 10:
        raise ToolError("top_k must be between 1 and 10")
    alpha = float(alpha_lexical)
    if not 0.0 <= alpha <= 1.0:
        raise ToolError("alpha_lexical must be between 0.0 and 1.0")

    units = _load_corpus(ctx)
    corpus_embs, enc_gpu = _ensure_corpus_embeddings(ctx, checkpoint, units)
    enc = _get_encoder(ctx)
    q_emb, q_gpu = enc.encode_texts([query])
    total_gpu = enc_gpu + q_gpu

    dense_scores = compute_cosine_similarity_matrix(q_emb, corpus_embs)[0]
    if alpha > 0.0:
        bm25 = _get_bm25(ctx, units)
        lex_scores = bm25.score_query(query)
        scores = (1.0 - alpha) * dense_scores + alpha * lex_scores
    else:
        scores = dense_scores

    top_idx = np.argsort(-scores)[:k]
    lines = [f"Probe results for checkpoint={checkpoint}, alpha_lexical={alpha:.2f}:"]
    for rank, idx in enumerate(top_idx, start=1):
        u = units[int(idx)]
        snippet = _unit_searchable_text(u).replace("\n", " ")[:140]
        lines.append(
            f"  #{rank} [{u['global_id']}] mod={u['modality']} score={float(scores[idx]):.4f} | {snippet}"
        )

    return ToolResult(observation="\n".join(lines), gpu_seconds=round(total_gpu, 2))


@registry.tool(
    name="Build Validation Set",
    description="Build a held-aside validation set of query-unit pairs from the corpus using the fixed decoder. Uses the GPU.",
    usage={
        "size": "int, number of pairs, 20 to 1000",
        "query_style": "str, one sentence telling the decoder what kind of question to write",
        "modality": "str, optional target modality: all, text, or image",
    },
    returns="validation set id, count, and three example pairs",
)
def build_validation_set(
    ctx: ToolContext,
    size: int,
    query_style: str,
    modality: str = "all",
) -> ToolResult:
    sz = int(size)
    if not 20 <= sz <= 1000:
        raise ToolError("size must be between 20 and 1000")
    if not query_style.strip():
        raise ToolError("query_style must be non-empty")

    est = _estimate_decode_cost(sz)
    if est > ctx.gpu_seconds_left:
        raise ToolError(f"needs about {est:.1f} GPU seconds, {ctx.gpu_seconds_left:.1f} left")

    units = _load_corpus(ctx)
    train_ids: Set[str] = ctx.state.setdefault("train_unit_ids", set())
    eligible = [u for u in units if u["global_id"] not in train_ids]
    if len(eligible) < sz:
        eligible = units

    call_idx = ctx.state.setdefault("n_val", 0) + 1
    chosen = _stratified_sample(
        eligible, sz, modality=modality, seed=ctx.seed + call_idx * 1009, allow_replacement=False
    )
    chosen_with_qimg = _attach_query_images(
        chosen, eligible, modality=modality, seed=ctx.seed + call_idx * 1009
    )

    if get_backend_mode() != "mock" and "encoder_backend" in ctx.state:
        ctx.state["encoder_backend"].unload()

    dec = _get_decoder(ctx)
    pairs, gpu_sec = dec.generate_queries(
        chosen_with_qimg, ctx.data_dir, query_style=query_style, seed=ctx.seed + call_idx, id_prefix=f"val-{call_idx:03d}"
    )

    val_ids: Set[str] = ctx.state.setdefault("val_unit_ids", set())
    for u in chosen:
        val_ids.add(u["global_id"])

    vid = f"val-{call_idx:03d}"
    out_path = ctx.run_dir / "artifacts" / f"{vid}.jsonl"
    _save_jsonl(out_path, pairs)
    ctx.state["n_val"] = call_idx
    ctx.state.setdefault("val_sets", {})[vid] = str(out_path)

    mod_dist = Counter(p["target_modality"] for p in pairs)
    examples = "\n".join(
        f"  - [{p['target_modality']}] {p['query_text']} -> {p['target_global_id']}"
        for p in pairs[:3]
    )
    obs = (
        f"Built {vid} with {len(pairs)} pairs ({dict(mod_dist)}), gpu_seconds={gpu_sec:.1f}s.\n"
        f"Examples:\n{examples}"
    )
    return ToolResult(
        observation=obs,
        gpu_seconds=round(gpu_sec, 2),
        metrics={"val_size": float(len(pairs))},
        artifacts={"validation_set": vid},
    )


@registry.tool(
    name="Synthesize Pairs",
    description="Generate training query-unit pairs from non-validation corpus units with the fixed decoder. Uses the GPU.",
    usage={
        "n_pairs": "int, number of training pairs, 50 to 50000",
        "query_style": "str, one sentence telling the decoder what kind of question to write",
        "modality": "str, optional target modality: all, text, image, or multimodal",
        "hard_negatives": "bool, optional, mine top-5 hard negatives with the current encoder",
    },
    returns="pair set id, count, and three example pairs",
)
def synthesize_pairs(
    ctx: ToolContext,
    n_pairs: int,
    query_style: str,
    modality: str = "all",
    hard_negatives: bool = False,
) -> ToolResult:
    n_req = int(n_pairs)
    max_synth = int(os.environ.get("PAGER_MAX_SYNTH_PAIRS", "50000"))
    if not 50 <= n_req <= max_synth:
        raise ToolError(
            f"n_pairs must be between 50 and {max_synth}. Retry Synthesize Pairs with n_pairs={min(n_req, max_synth)}."
        )
    if not query_style.strip():
        raise ToolError("query_style must be non-empty")

    units = _load_corpus(ctx)
    val_ids: Set[str] = ctx.state.setdefault("val_unit_ids", set())
    non_val_units = [u for u in units if u["global_id"] not in val_ids]
    if not non_val_units:
        raise ToolError("no non-validation corpus units left to synthesize training pairs")

    est = _estimate_decode_cost(n_req) + (_estimate_encode_cost(len(units)) if hard_negatives else 0.0)
    if est > ctx.gpu_seconds_left:
        raise ToolError(f"needs about {est:.1f} GPU seconds, {ctx.gpu_seconds_left:.1f} left")

    call_idx = ctx.state.setdefault("n_pairs", 0) + 1
    chosen = _stratified_sample(
        non_val_units,
        n_req,
        modality=modality,
        seed=ctx.seed + call_idx * 2027,
        allow_replacement=True,
    )
    chosen_with_qimg = _attach_query_images(
        chosen, non_val_units, modality=modality, seed=ctx.seed + call_idx * 2027
    )

    if get_backend_mode() != "mock" and "encoder_backend" in ctx.state:
        ctx.state["encoder_backend"].unload()

    dec = _get_decoder(ctx)
    pairs, dec_gpu = dec.generate_queries(
        chosen_with_qimg, ctx.data_dir, query_style=query_style, seed=ctx.seed + call_idx, id_prefix=f"pairs-{call_idx:03d}"
    )

    total_gpu = dec_gpu
    if hard_negatives:
        active_ckpt = ctx.state.get("latest_checkpoint", "base")
        corpus_embs, enc_gpu = _ensure_corpus_embeddings(ctx, active_ckpt, units)
        enc = _get_encoder(ctx)
        q_embs, q_gpu = enc.encode_queries(pairs, ctx.data_dir)
        total_gpu += enc_gpu + q_gpu
        sim = compute_cosine_similarity_matrix(q_embs, corpus_embs)
        for i, p in enumerate(pairs):
            top_ids = np.argsort(-sim[i])[:8]
            negs = [
                units[int(j)]["global_id"]
                for j in top_ids
                if units[int(j)]["global_id"] != p["target_global_id"]
                and units[int(j)]["global_id"] not in val_ids
            ][:5]
            p["hard_negative_ids"] = negs

    train_ids: Set[str] = ctx.state.setdefault("train_unit_ids", set())
    for u in chosen:
        train_ids.add(u["global_id"])

    pid = f"pairs-{call_idx:03d}"
    out_path = ctx.run_dir / "artifacts" / f"{pid}.jsonl"
    _save_jsonl(out_path, pairs)
    ctx.state["n_pairs"] = call_idx
    ctx.state.setdefault("pair_sets", {})[pid] = str(out_path)

    mod_dist = Counter(p["target_modality"] for p in pairs)
    examples = "\n".join(
        f"  - [{p['target_modality']}] {p['query_text']} -> {p['target_global_id']}"
        for p in pairs[:3]
    )
    obs = (
        f"Synthesized {pid} with {len(pairs)} pairs ({dict(mod_dist)}), "
        f"hard_negatives={bool(hard_negatives)}, gpu_seconds={total_gpu:.1f}s.\n"
        f"Examples:\n{examples}"
    )
    return ToolResult(
        observation=obs,
        gpu_seconds=round(total_gpu, 2),
        metrics={"n_pairs": float(len(pairs))},
        artifacts={"pairs": pid},
    )


@registry.tool(
    name="Train Encoder",
    description="Contrastive InfoNCE fine-tuning of EmbeddingGemma 2 on a synthesized pair set. Uses the GPU.",
    usage={
        "pairs": "str, a pair set id from Synthesize Pairs",
        "init": "str, checkpoint id to start from, or base",
        "method": "str, lora or full",
        "lr": "float, learning rate, 1e-6 to 1e-3",
        "epochs": "int, 1 to 10",
        "batch_size": "int, 8 to 256",
        "use_memory_queue": "bool, optional, enable MoCo FIFO negative queue",
        "temperature": "float, optional, InfoNCE temperature, 0.01 to 0.5",
    },
    returns="checkpoint id and summary of training loss curve",
)
def train_encoder(
    ctx: ToolContext,
    pairs: str,
    init: str,
    method: str,
    lr: float,
    epochs: int,
    batch_size: int,
    use_memory_queue: bool = False,
    temperature: float = 0.05,
) -> ToolResult:
    pair_sets = ctx.state.get("pair_sets", {})
    pairs = _resolve_artifact_id(
        pairs,
        pair_sets,
        kind="pair set",
        retry_hint="Retry Train Encoder with one of the available pair set ids (or call Synthesize Pairs first).",
    )
    init_path = _resolve_checkpoint_path(ctx, init)
    if method not in ("lora", "full"):
        raise ToolError("method must be 'lora' or 'full'")
    lr_f = float(lr)
    if not 1e-6 <= lr_f <= 1e-3:
        raise ToolError("lr must be between 1e-6 and 1e-3")
    ep = int(epochs)
    if not 1 <= ep <= 10:
        raise ToolError("epochs must be between 1 and 10")
    bs = int(batch_size)
    if not 8 <= bs <= 256:
        raise ToolError("batch_size must be between 8 and 256")
    temp = float(temperature)
    if not 0.01 <= temp <= 0.5:
        raise ToolError("temperature must be between 0.01 and 0.5")

    pairs_path = Path(pair_sets[pairs])
    with open(pairs_path, "r", encoding="utf-8") as f:
        n_rows = sum(1 for _ in f)
    est = _estimate_train_cost(n_rows, ep, method)
    if est > ctx.gpu_seconds_left:
        raise ToolError(f"needs about {est:.1f} GPU seconds, {ctx.gpu_seconds_left:.1f} left")

    ckpt_num = ctx.state.setdefault("n_ckpt", 0) + 1
    ckpt_id = f"ckpt-{ckpt_num:03d}"
    ckpt_out_dir = ctx.run_dir / "artifacts" / ckpt_id

    if get_backend_mode() == "mock":
        ckpt_out_dir.mkdir(parents=True, exist_ok=True)
        rng = random.Random(ctx.seed + ckpt_num)
        init_loss = round(rng.uniform(1.8, 2.4), 4)
        final_loss = round(max(0.15, init_loss - 0.35 * ep), 4)
        gpu_sec = round(2.0 * ep, 2)
        saved_path = ckpt_out_dir / "final_adapter"
        saved_path.mkdir(parents=True, exist_ok=True)
        (saved_path / "mock_checkpoint.json").write_text(
            json.dumps(
                {
                    "checkpoint_id": ckpt_id,
                    "init": init,
                    "pairs": pairs,
                    "method": method,
                    "lr": lr_f,
                    "epochs": ep,
                    "batch_size": bs,
                    "use_memory_queue": bool(use_memory_queue),
                    "temperature": temp,
                    "final_loss": final_loss,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    else:
        if "decoder_backend" in ctx.state:
            ctx.state["decoder_backend"].unload()
        if "encoder_backend" in ctx.state:
            ctx.state["encoder_backend"].unload()

        enc_model = _get_encoder(ctx).base_model_name
        train_args = types.SimpleNamespace(
            model_name_or_path=enc_model,
            data_dir=str(ctx.data_dir),
            pairs_file=str(pairs_path),
            corpus_file=str(_active_corpus_path(ctx)),
            init_checkpoint=str(init_path) if init_path is not None else None,
            method=method,
            output_dir=str(ckpt_out_dir),
            batch_size=bs,
            epochs=ep,
            lr=lr_f,
            warmup_ratio=0.1,
            weight_decay=0.01,
            temperature=temp,
            use_memory_queue=bool(use_memory_queue),
            queue_size=1024,
            lora_r=16,
            lora_alpha=32,
            max_train_steps=None,
            save_steps=100,
            smoke_test=False,
        )
        summary = run_contrastive_training(train_args)
        init_loss = float(summary["initial_loss"])
        final_loss = float(summary["final_loss"])
        gpu_sec = float(summary["gpu_seconds"])
        saved_path = Path(summary["checkpoint_path"])

    ctx.state["n_ckpt"] = ckpt_num
    ctx.state.setdefault("checkpoints", {})[ckpt_id] = str(saved_path)
    ctx.state["latest_checkpoint"] = ckpt_id

    obs = (
        f"Trained {ckpt_id} from {init} on {pairs} ({method}, lr={lr_f}, epochs={ep}, bs={bs}): "
        f"loss {init_loss:.3f} -> {final_loss:.3f} in {gpu_sec:.1f}s GPU."
    )
    return ToolResult(
        observation=obs,
        gpu_seconds=round(gpu_sec, 2),
        metrics={"final_loss": final_loss},
        artifacts={"checkpoint": ckpt_id},
    )


@registry.tool(
    name="Evaluate",
    description="Score a checkpoint on a validation set (Hit@1, Hit@5, Hit@10, MRR, modality breakdown, and 5 failed queries). Uses the GPU.",
    usage={
        "checkpoint": "str, checkpoint id or base",
        "validation_set": "str, a validation set id from Build Validation Set",
        "alpha_lexical": "float, optional BM25 lexical blend weight, 0.0 to 1.0",
    },
    returns="Hit@1, Hit@5, Hit@10, MRR, modality breakdown, and up to 5 failed queries",
)
def evaluate(
    ctx: ToolContext,
    checkpoint: str,
    validation_set: str,
    alpha_lexical: float = 0.0,
) -> ToolResult:
    val_sets = ctx.state.get("val_sets", {})
    validation_set = _resolve_artifact_id(
        validation_set,
        val_sets,
        kind="validation set",
        retry_hint="Retry Evaluate with one of the available validation set ids (or call Build Validation Set first).",
    )
    alpha = float(alpha_lexical)
    if not 0.0 <= alpha <= 1.0:
        raise ToolError("alpha_lexical must be between 0.0 and 1.0")

    units = _load_corpus(ctx)
    corpus_ids = [u["global_id"] for u in units]
    corpus_embs, enc_gpu = _ensure_corpus_embeddings(ctx, checkpoint, units)

    val_queries = _load_jsonl(Path(val_sets[validation_set]))
    # If corpus was chunked after validation was built, map parent_global_id -> chunk ids
    parent_to_chunks: Dict[str, List[str]] = {}
    for u in units:
        p_id = u["raw"].get("parent_global_id")
        if p_id:
            parent_to_chunks.setdefault(str(p_id), []).append(u["global_id"])
    corpus_id_set = set(corpus_ids)
    eval_queries = []
    for q in val_queries:
        q_copy = dict(q)
        tgt = q_copy.get("target_global_id")
        if tgt not in corpus_id_set and tgt in parent_to_chunks:
            q_copy["target_global_ids"] = parent_to_chunks[tgt]
        eval_queries.append(q_copy)

    enc = _get_encoder(ctx)
    q_embs, q_gpu = enc.encode_queries(eval_queries, ctx.data_dir)
    total_gpu = enc_gpu + q_gpu

    if alpha == 0.0:
        metrics = evaluate_retrieval(q_embs, corpus_embs, eval_queries, corpus_ids, top_k_list=[1, 5, 10, 20])
        sim = compute_cosine_similarity_matrix(q_embs, corpus_embs)
    else:
        dense_sim = compute_cosine_similarity_matrix(q_embs, corpus_embs)
        bm25 = _get_bm25(ctx, units)
        lex_sim = bm25.score_queries([q["query_text"] for q in eval_queries])
        sim = (1.0 - alpha) * dense_sim + alpha * lex_sim
        metrics = _evaluate_from_similarity_matrix(sim, eval_queries, corpus_ids, top_k_list=[1, 5, 10, 20])

    ov = metrics["overall"]
    by_mod = metrics["by_target_modality"]
    txt_m = by_mod.get("text", {})
    img_m = by_mod.get("image", {})

    # Collect up to 5 failed queries (rank > 1 or None)
    unit_by_id = {u["global_id"]: u for u in units}
    per_query_list = metrics.get("per_query_results") or metrics.get("per_query") or []
    failures: List[str] = []
    for i, res in enumerate(per_query_list):
        if res["rank"] is None or res["rank"] > 1:
            top1_idx = int(np.argmax(sim[i]))
            top1_id = corpus_ids[top1_idx]
            gold_id = eval_queries[i].get("target_global_id")
            q_txt = eval_queries[i]["query_text"][:90]
            top1_mod = unit_by_id[top1_id]["modality"]
            failures.append(
                f"  - q={q_txt!r} | gold={gold_id} (rank={res['rank']}) | top1={top1_id} ({top1_mod})"
            )
            if len(failures) >= 5:
                break

    obs_lines = [
        f"Eval {checkpoint} on {validation_set} (alpha_lexical={alpha:.2f}, n={ov['count']}, gpu={total_gpu:.1f}s):",
        f"  Overall: Hit@1={ov['hit@1']*100:.2f}% | Hit@5={ov['hit@5']*100:.2f}% | Hit@10={ov['hit@10']*100:.2f}% | MRR={ov['mrr']:.4f}",
    ]
    if txt_m.get("count", 0) > 0:
        obs_lines.append(
            f"  Target=text (n={txt_m['count']}): Hit@1={txt_m['hit@1']*100:.2f}% | Hit@10={txt_m['hit@10']*100:.2f}% | MRR={txt_m['mrr']:.4f}"
        )
    if img_m.get("count", 0) > 0:
        obs_lines.append(
            f"  Target=image (n={img_m['count']}): Hit@1={img_m['hit@1']*100:.2f}% | Hit@10={img_m['hit@10']*100:.2f}% | MRR={img_m['mrr']:.4f}"
        )
    mm_q = metrics.get("by_query_modality", {}).get("multimodal_query", {})
    if mm_q.get("count", 0) > 0:
        obs_lines.append(
            f"  Query=multimodal (n={mm_q['count']}): Hit@1={mm_q['hit@1']*100:.2f}% | Hit@10={mm_q['hit@10']*100:.2f}% | MRR={mm_q['mrr']:.4f}"
        )
    if failures:
        obs_lines.append("Sample failed queries:")
        obs_lines.extend(failures)

    eval_metrics: Dict[str, float] = {
        "val_mrr": round(float(ov["mrr"]), 4),
        "val_hit1": round(float(ov["hit@1"]), 4),
        "val_hit10": round(float(ov["hit@10"]), 4),
    }
    if txt_m.get("count", 0) > 0:
        eval_metrics["val_text_hit1"] = round(float(txt_m["hit@1"]), 4)
    if img_m.get("count", 0) > 0:
        eval_metrics["val_img_hit1"] = round(float(img_m["hit@1"]), 4)
    if mm_q.get("count", 0) > 0:
        eval_metrics["val_mm_hit1"] = round(float(mm_q["hit@1"]), 4)

    return ToolResult(
        observation="\n".join(obs_lines),
        gpu_seconds=round(total_gpu, 2),
        metrics=eval_metrics,
    )


def _evaluate_from_similarity_matrix(
    sim_matrix: np.ndarray,
    queries: List[Dict[str, Any]],
    corpus_ids: List[str],
    top_k_list: List[int],
) -> Dict[str, Any]:
    """Mirror eval.retrieval.evaluate_retrieval for arbitrary hybrid score matrices."""
    corpus_id_to_idx = {cid: idx for idx, cid in enumerate(corpus_ids)}
    sorted_indices = np.argsort(-sim_matrix, axis=1)

    def bucket():
        return {"count": 0, "mrr_sum": 0.0, **{f"hit@{k}": 0 for k in top_k_list}}

    overall = bucket()
    by_target_modality = {"text": bucket(), "image": bucket()}
    per_query = []

    for i, q in enumerate(queries):
        acceptable: Set[int] = set()
        tid = q.get("target_global_id")
        if tid in corpus_id_to_idx:
            acceptable.add(corpus_id_to_idx[tid])
        for alt in q.get("target_global_ids", []) or []:
            if alt in corpus_id_to_idx:
                acceptable.add(corpus_id_to_idx[alt])

        if not acceptable:
            rank, rr = None, 0.0
            hits = {f"hit@{k}": 0 for k in top_k_list}
        else:
            row = sorted_indices[i]
            ranks = [int(np.where(row == tgt)[0][0]) + 1 for tgt in acceptable if len(np.where(row == tgt)[0]) > 0]
            rank = min(ranks) if ranks else None
            rr = 1.0 / rank if rank is not None else 0.0
            hits = {f"hit@{k}": 1 if (rank is not None and rank <= k) else 0 for k in top_k_list}

        per_query.append({"query_id": q.get("query_id"), "rank": rank, "mrr": rr, **hits})
        t_mod = q.get("target_modality", "text")
        for b in (overall, by_target_modality.get(t_mod)):
            if b is not None:
                b["count"] += 1
                b["mrr_sum"] += rr
                for k in top_k_list:
                    b[f"hit@{k}"] += hits[f"hit@{k}"]

    def norm(b: Dict[str, Any]) -> Dict[str, Any]:
        c = b["count"]
        if c == 0:
            return {"count": 0, "mrr": 0.0, **{f"hit@{k}": 0.0 for k in top_k_list}}
        return {"count": c, "mrr": b["mrr_sum"] / c, **{f"hit@{k}": b[f"hit@{k}"] / c for k in top_k_list}}

    return {
        "overall": norm(overall),
        "by_target_modality": {k: norm(v) for k, v in by_target_modality.items()},
        "per_query_results": per_query,
    }


track2_registry = registry.without("Chunk Corpus")
