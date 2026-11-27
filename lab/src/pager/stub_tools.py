"""STUB tools. Every number here is fake.

They exist so the loop runs end to end before the real tools exist, and so
that each tool shows the shape of the contract in ``tools.py``. The names,
arguments and observations are a proposal for the first-stage tool set
(inspect, enrich, train, score), not a decision. Replace each body with the
real implementation and keep the decorator honest.
"""

from __future__ import annotations

import random

from .tools import Registry, ToolContext, ToolError, ToolResult

registry = Registry()


@registry.tool(
    name="Inspect Corpus",
    description="Corpus statistics: document count, length distribution, language, metadata fields, near-duplicates.",
    usage={},
    returns="a short table of corpus statistics",
)
def inspect_corpus(ctx: ToolContext) -> ToolResult:
    return ToolResult(
        observation="STUB documents=100000 tokens_p50=812 tokens_p95=4310 lang=tr fields=[id, court, date, text] near_duplicates=1.8%",
        gpu_seconds=0,
    )


@registry.tool(
    name="Sample Documents",
    description="Show a few documents, each cut to a fixed length, chosen at random or by a field filter.",
    usage={
        "n": "int, number of documents, 1 to 5",
        "filter": "str, optional, field=value, for example court=9. HD",
    },
    returns="the sampled documents, each cut to 600 characters",
)
def sample_documents(ctx: ToolContext, n: int, filter: str = "") -> ToolResult:
    if not 1 <= int(n) <= 5:
        raise ToolError("n must be between 1 and 5")
    return ToolResult(observation="\n---\n".join(f"STUB document {i}" for i in range(int(n))))


@registry.tool(
    name="Build Validation Set",
    description="Build a validation set of query-document pairs from the corpus with the fixed decoder. Uses the GPU.",
    usage={
        "size": "int, number of pairs, 50 to 2000",
        "query_style": "str, one sentence telling the decoder what kind of question to write",
    },
    returns="validation set id and a few example pairs",
)
def build_validation_set(ctx: ToolContext, size: int, query_style: str) -> ToolResult:
    cost = 0.9 * int(size)
    if cost > ctx.gpu_seconds_left:
        raise ToolError(f"needs about {cost:.0f} GPU seconds, {ctx.gpu_seconds_left:.0f} left")
    n = ctx.state.setdefault("n_val", 0) + 1
    ctx.state["n_val"] = n
    return ToolResult(
        observation=f"STUB built val-{n:03d} with {size} pairs",
        gpu_seconds=cost,
        artifacts={"validation_set": f"val-{n:03d}"},
    )


@registry.tool(
    name="Synthesize Pairs",
    description="Generate training query-document pairs from the corpus with the fixed decoder. Uses the GPU.",
    usage={
        "n_pairs": "int, 1000 to 200000",
        "query_style": "str, one sentence telling the decoder what kind of question to write",
        "hard_negatives": "bool, mine hard negatives with the current encoder",
    },
    returns="pair set id, count, and three example pairs",
)
def synthesize_pairs(ctx: ToolContext, n_pairs: int, query_style: str, hard_negatives: bool = False) -> ToolResult:
    cost = 0.05 * int(n_pairs) + (600 if hard_negatives else 0)
    if cost > ctx.gpu_seconds_left:
        raise ToolError(f"needs about {cost:.0f} GPU seconds, {ctx.gpu_seconds_left:.0f} left")
    n = ctx.state.setdefault("n_pairs", 0) + 1
    ctx.state["n_pairs"] = n
    return ToolResult(
        observation=f"STUB pairs-{n:03d}: {n_pairs} pairs",
        gpu_seconds=cost,
        artifacts={"pairs": f"pairs-{n:03d}"},
        metrics={"n_pairs": int(n_pairs)},
    )


@registry.tool(
    name="Train Encoder",
    description="Contrastive (InfoNCE) tuning of the encoder on a pair set, starting from a checkpoint. Uses the GPU.",
    usage={
        "pairs": "str, a pair set id",
        "init": "str, checkpoint id to start from, or base",
        "method": "str, lora or full",
        "lr": "float, 1e-6 to 1e-3",
        "epochs": "int, 1 to 10",
        "batch_size": "int, 16 to 512",
    },
    returns="checkpoint id, training loss curve summary",
)
def train_encoder(ctx: ToolContext, pairs: str, init: str, method: str, lr: float, epochs: int, batch_size: int) -> ToolResult:
    if method not in ("lora", "full"):
        raise ToolError("method must be lora or full")
    cost = 300.0 * int(epochs) * (2 if method == "full" else 1)
    n = ctx.state.setdefault("n_ckpt", 0) + 1
    ctx.state["n_ckpt"] = n
    return ToolResult(
        observation=f"STUB trained ckpt-{n:03d} from {init} on {pairs}, final loss {random.uniform(0.3, 1.2):.3f}",
        gpu_seconds=cost,
        artifacts={"checkpoint": f"ckpt-{n:03d}"},
    )


@registry.tool(
    name="Evaluate",
    description="Score a checkpoint on a validation set: Hit@1, Hit@10, MRR, and five failed queries. Re-encodes the corpus, so it uses the GPU.",
    usage={
        "checkpoint": "str, checkpoint id or base",
        "validation_set": "str, a validation set id",
    },
    returns="Hit@1, Hit@10, MRR and five failed queries with the gold and the top retrieved document ids",
)
def evaluate(ctx: ToolContext, checkpoint: str, validation_set: str) -> ToolResult:
    mrr = random.uniform(0.3, 0.7)
    return ToolResult(
        observation=f"STUB {checkpoint} on {validation_set}: MRR {mrr:.3f}",
        gpu_seconds=240,
        metrics={"val_mrr": round(mrr, 4)},
    )
