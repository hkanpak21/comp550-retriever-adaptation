"""Fine-tune a LoRA adapter for google/embeddinggemma-2 on the corpus using
synthetic queries + dense-mined hard negatives.  Runs on the GPU VM.

Inputs : corpus/corpus.jsonl, queries.jsonl
Outputs: submission/model/ (PEFT adapter), submission/config.json,
         submission/NOTES.md, train/metrics.json
"""
import json
import os
import subprocess
import sys
import time

T0 = time.time()
TRAIN_DEADLINE = T0 + 1700.0   # keep total script under ~35 min
TIME_LIMIT = 2400.0


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def sh(cmd):
    log("RUN", " ".join(cmd))
    subprocess.run(cmd, check=True)


sh([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
    "sentence-transformers==6.2.0", "transformers==5.21.0", "peft",
    "accelerate", "hf_transfer", "safetensors"])
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

torch.manual_seed(0)
np.random.seed(0)

QP = "task: search result | query: "


def doc_text(d):
    return f"title: {d['title']} | text: {d['text']}"


def q_text(q):
    return QP + q


# ---------------------------------------------------------------- load data
docs = []
with open("corpus/corpus.jsonl") as f:
    for line in f:
        docs.append(json.loads(line))
queries = {}
with open("queries.jsonl") as f:
    for line in f:
        o = json.loads(line)
        queries[o["id"]] = o["queries"]
log("docs", len(docs), "queries", len(queries))

rng = np.random.RandomState(42)
perm = rng.permutation(len(docs))
val_idx = set(perm[:500].tolist())
train_docs = [d for i, d in enumerate(docs) if i not in val_idx]
val_docs = [d for i, d in enumerate(docs) if i in val_idx]
log("train_docs", len(train_docs), "val_docs", len(val_docs))

# ---------------------------------------------------------------- load model
import peft  # noqa: E402
from sentence_transformers import InputExample, SentenceTransformer, losses  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402

log("peft", peft.__version__)

log("loading embeddinggemma-2 ...")
model = SentenceTransformer(
    "google/embeddinggemma-2", device="cuda",
    model_kwargs={"dtype": torch.bfloat16, "attn_implementation": "sdpa"},
    config_kwargs={"vision_config": None, "audio_config": None})
model.prompts = {}
model.default_prompt_name = None
model.max_seq_length = 256
log("model loaded; max_seq_length", model.max_seq_length)
log("model[0]:", type(model[0]).__name__, "auto_model:", type(model[0].auto_model).__name__)


def encode(texts, batch_size=128):
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                        show_progress_bar=False, convert_to_numpy=True)


# -------------------------------------------------- base corpus embeddings
t = time.time()
corpus_texts = [doc_text(d) for d in docs]
base_corpus_emb = encode(corpus_texts, batch_size=128).astype(np.float32)
log("base corpus encoded", base_corpus_emb.shape, f"{time.time()-t:.0f}s")



# -------------------------------------------------- hard negative mining
def mine_negatives(the_model, texts, pos_indices, k=3):
    """Return list of lists of hard-negative corpus indices per query."""
    t = time.time()
    qe = encode(texts, batch_size=256).astype(np.float32)
    ce = base_corpus_emb
    out = []
    B = 1024
    for s in range(0, len(qe), B):
        sims = qe[s:s + B] @ ce.T          # (b, N)
        # mask out the positive
        for r in range(sims.shape[0]):
            sims[r, pos_indices[s + r]] = -1e9
        top = np.argpartition(-sims, k, axis=1)[:, :k]
        out.extend(top.tolist())
    log(f"mined negatives for {len(texts)} queries in {time.time()-t:.0f}s")
    return out


train_q_texts = []
train_pos = []
for i, d in enumerate(docs):
    if i in val_idx:
        continue
    for q in queries[d["id"]]:
        train_q_texts.append(q_text(q))
        train_pos.append(i)
# cap to keep things quick
MAX_TRAIN = 12000
train_q_texts = train_q_texts[:MAX_TRAIN]
train_pos = train_pos[:MAX_TRAIN]
log("train pairs", len(train_q_texts))

neg_idx = mine_negatives(model, train_q_texts, train_pos, k=3)
examples = []
for q, p, negs in zip(train_q_texts, train_pos, neg_idx):
    texts = [q, corpus_texts[p]] + [corpus_texts[n] for n in negs]
    examples.append(InputExample(texts=texts))
log("examples", len(examples))

# -------------------------------------------------- LoRA
lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    task_type="FEATURE_EXTRACTION")
wrapped = get_peft_model(model[0].auto_model, lora)
model[0].auto_model = wrapped
is_wrapper = hasattr(wrapped, "peft_config")
log("wrapped type", type(wrapped).__name__, "is_wrapper", is_wrapper)
tp = sum(p.numel() for p in wrapped.parameters() if p.requires_grad)
tt = sum(p.numel() for p in wrapped.parameters())
log(f"trainable params {tp} / {tt} ({100.0 * tp / tt:.3f}%)")
try:
    wrapped.gradient_checkpointing_enable()
except Exception as e:
    log("grad checkpointing not enabled:", e)

loader = DataLoader(examples, shuffle=True, batch_size=64)
train_loss = losses.MultipleNegativesRankingLoss(model)

log("training ...")
model.fit(
    train_objectives=[(loader, train_loss)],
    epochs=3,
    warmup_steps=30,
    optimizer_class=torch.optim.AdamW,
    optimizer_params={"lr": 1e-4},
    weight_decay=0.01,
    max_grad_norm=1.0,
    use_amp=False,
    show_progress_bar=True,
)
log("training done")

# -------------------------------------------------- save adapter
os.makedirs("submission/model", exist_ok=True)
if is_wrapper:
    model[0].auto_model.save_pretrained("submission/model")
    log("adapter (PeftModel) saved")
else:
    model.save_pretrained("submission/model")
    log("full SentenceTransformer saved (adapters injected in place)")
try:
    model.tokenizer.save_pretrained("submission/model")
except Exception as e:
    log("tokenizer save skipped:", e)

# -------------------------------------------------- evaluation
def retrieval_metrics(corpus_emb, qemb, pos_indices, ks=(1, 10)):
    corpus_emb = corpus_emb.astype(np.float32)
    qemb = qemb.astype(np.float32)
    hits = {k: 0 for k in ks}
    rr = 0.0
    n = len(pos_indices)
    B = 512
    for s in range(0, n, B):
        sims = qemb[s:s + B] @ corpus_emb.T
        pos = np.array(pos_indices[s:s + B])
        order = np.argsort(-sims, axis=1)
        ranks = np.empty(len(pos), dtype=np.int64)
        for r in range(len(pos)):
            ranks[r] = int(np.where(order[r] == pos[r])[0][0])
        for k in ks:
            hits[k] += int((ranks < k).sum())
        rr += float((1.0 / (ranks + 1)).sum())
    return {f"Hit@{k}": hits[k] / n for k in ks} | {"MRR": rr / n, "n": n}


val_q = []
val_pos = []
val_title_q = []
val_title_pos = []
for i, d in enumerate(docs):
    if i not in val_idx:
        continue
    for q in queries[d["id"]]:
        val_q.append(q_text(q))
        val_pos.append(i)
    val_title_q.append(QP + d["title"])
    val_title_pos.append(i)

base_q_emb = encode(val_q, batch_size=256)
base_t_emb = encode(val_title_q, batch_size=256)
tuned_q_emb = encode(val_q, batch_size=256)
tuned_t_emb = encode(val_title_q, batch_size=256)
tuned_corpus_emb = encode(corpus_texts, batch_size=128).astype(np.float32)

metrics = {
    "base_val": retrieval_metrics(base_corpus_emb, base_q_emb, val_pos),
    "tuned_val": retrieval_metrics(tuned_corpus_emb, tuned_q_emb, val_pos),
    "base_title": retrieval_metrics(base_corpus_emb, base_t_emb, val_title_pos),
    "tuned_title": retrieval_metrics(tuned_corpus_emb, tuned_t_emb, val_title_pos),
}
log("METRICS", json.dumps(metrics, indent=1))
os.makedirs("train", exist_ok=True)
with open("train/metrics.json", "w") as f:
    json.dump(metrics, f, indent=1)

# -------------------------------------------------- config + notes
config = {
    "query_prompt": QP,
    "document_prompt": "title: {title} | text: ",
    "max_seq_length": 1024,
}
os.makedirs("submission", exist_ok=True)
with open("submission/config.json", "w") as f:
    json.dump(config, f, indent=1)

better = metrics["tuned_val"]["MRR"] >= metrics["base_val"]["MRR"]
notes = f"""# Submission notes

LoRA adapter (r=16, alpha=32) for `google/embeddinggemma-2`, fine-tuned with
MultipleNegativesRankingLoss on synthetic queries generated from the corpus by
Qwen2.5-3B-Instruct, using in-batch negatives plus 3 dense-mined hard negatives.

Validation (500 held-out docs, 1000 synthetic queries, retrieval over all 5183 docs):
- base : {metrics['base_val']}
- tuned: {metrics['tuned_val']}
Title-as-query:
- base : {metrics['base_title']}
- tuned: {metrics['tuned_title']}

Tuned MRR >= base MRR: {better}. Prompts are the task defaults.
"""
with open("submission/NOTES.md", "w") as f:
    f.write(notes)

print("PAGER_DONE_TRAIN", json.dumps(metrics), flush=True)
