"""Fast LoRA adaptation of google/embeddinggemma-2.

Custom training loop (one forward pass per batch for all columns), no gradient
checkpointing, conservative sizes so it finishes in a few minutes.
"""
import json
import os
import subprocess
import sys
import time

T0 = time.time()
TRAIN_END = T0 + 130.0      # stop adding training steps after this
SCRIPT_END = T0 + 260.0     # hard-ish internal stop


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def sh(cmd):
    log("RUN", " ".join(cmd))
    subprocess.run(cmd, check=True)


sh([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
    "sentence-transformers==6.2.0", "transformers==5.21.0", "peft",
    "accelerate", "safetensors"])
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

import os as _os
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
import re  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.manual_seed(0)
np.random.seed(0)
torch.backends.cuda.matmul.allow_tf32 = True

QP = "task: search result | query: "
DP = "title: {title} | text: "


def doc_text(d):
    return f"title: {d['title']} | text: {d['text']}"


docs = [json.loads(l) for l in open("corpus/corpus.jsonl")]
queries = {json.loads(l)["id"]: json.loads(l)["queries"] for l in open("queries.jsonl")}
log("docs", len(docs), "queries", len(queries))
corpus_texts = [doc_text(d) for d in docs]

rng = np.random.RandomState(42)
perm = rng.permutation(len(docs))
val_idx = set(perm[:400].tolist())

from sentence_transformers import SentenceTransformer  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402

log("loading model ...")
model = SentenceTransformer(
    "google/embeddinggemma-2", device="cuda",
    model_kwargs={"dtype": torch.bfloat16, "attn_implementation": "sdpa"},
    config_kwargs={"vision_config": None, "audio_config": None})
model.prompts = {}
model.default_prompt_name = None
model.max_seq_length = 96
tok = model.tokenizer
device = "cuda"
log("model loaded")


def encode(texts, batch_size=128):
    return np.asarray(model.encode(texts, batch_size=batch_size,
                                   normalize_embeddings=True,
                                   show_progress_bar=False, convert_to_numpy=True),
                      dtype=np.float32)


def embed_train(texts, max_length=128):
    feats = tok(texts, padding=True, truncation=True, max_length=max_length,
                return_tensors="pt")
    feats = {k: v.to(device) for k, v in feats.items()}
    out = model(feats)
    return F.normalize(out["sentence_embedding"], dim=-1)


# ---- hard negative mining ------------------------------------------------
t = time.time()
base_corpus = encode(corpus_texts, batch_size=128)
log("base corpus encoded", base_corpus.shape, f"{time.time()-t:.0f}s")

train_pairs = []
for i, d in enumerate(docs):
    if i in val_idx:
        continue
    for q in queries[d["id"]]:
        train_pairs.append((QP + q, i))
rng.shuffle(train_pairs)
train_pairs = train_pairs[:2000]
log("train pairs", len(train_pairs))

train_texts = [p[0] for p in train_pairs]
train_pos = [p[1] for p in train_pairs]
qe = encode(train_texts, batch_size=256)
K = 2
negs = []
for s in range(0, len(qe), 2048):
    sims = qe[s:s + 2048] @ base_corpus.T
    for r in range(sims.shape[0]):
        sims[r, train_pos[s + r]] = -1e9
    top = np.argpartition(-sims, K, axis=1)[:, :K]
    negs.extend(top.tolist())
log("mined negatives", f"{time.time()-t:.0f}s")

examples = []
for (q, p), nn in zip(train_pairs, negs):
    examples.append([q, corpus_texts[p]] + [corpus_texts[n] for n in nn])

# ---- LoRA ----------------------------------------------------------------
_auto = model[0].auto_model
_layer_ids = set()
for _n, _ in _auto.named_modules():
    _m = re.search(r"\.layers\.(\d+)\.", _n)
    if _m:
        _layer_ids.add(int(_m.group(1)))
_n_layers = max(_layer_ids) + 1
_keep = set(range(max(0, _n_layers - 8), _n_layers))
_suffixes = ("q_proj", "k_proj", "v_proj", "o_proj",
             "gate_proj", "up_proj", "down_proj")
_targets = []
for _n, _ in _auto.named_modules():
    if not _n.endswith(_suffixes):
        continue
    _m = re.search(r"\.layers\.(\d+)\.", _n)
    if _m and int(_m.group(1)) in _keep:
        _targets.append(_n)
log("n_layers", _n_layers, "lora target modules", len(_targets))
lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
    target_modules=_targets,
    task_type="FEATURE_EXTRACTION")
model[0].auto_model = get_peft_model(model[0].auto_model, lora)
is_wrapper = hasattr(model[0].auto_model, "peft_config")
tp = sum(p.numel() for p in model[0].auto_model.parameters() if p.requires_grad)
log("is_wrapper", is_wrapper, "trainable", tp)

opt = torch.optim.AdamW([p for p in model[0].auto_model.parameters()
                         if p.requires_grad], lr=2e-4, weight_decay=0.01)
model.train()
n_col = 2 + K
B = 16
steps = 0
t = time.time()
for epoch in range(4):
    done = False
    for s in range(0, len(examples), B):
        if time.time() > TRAIN_END:
            done = True
            break
        batch = examples[s:s + B]
        flat = [x for ex in batch for x in ex]
        emb = embed_train(flat).view(len(batch), n_col, -1)
        q = emb[:, 0, :]
        pos = emb[:, 1, :]
        neg = emb[:, 2:, :].reshape(-1, emb.shape[-1])
        cand = torch.cat([pos, neg], 0)
        sim = (q @ cand.T) * 20.0
        labels = torch.arange(len(batch), device=device)
        loss = F.cross_entropy(sim, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        steps += 1
        if steps % 20 == 0:
            log(f"epoch {epoch} step {steps} loss {loss.item():.4f} "
                f"{(time.time()-t)/steps:.2f}s/step")
    if done:
        break
log("training done", steps, "steps", f"{time.time()-t:.0f}s")

# ---- save ----------------------------------------------------------------
os.makedirs("submission/model", exist_ok=True)
if is_wrapper:
    model[0].auto_model.save_pretrained("submission/model")
    log("adapter saved")
else:
    model.save_pretrained("submission/model")
    log("full model saved")
try:
    model.tokenizer.save_pretrained("submission/model")
except Exception as e:
    log("tok save skip", e)

config = {"query_prompt": QP, "document_prompt": DP, "max_seq_length": 1024}
os.makedirs("submission", exist_ok=True)
json.dump(config, open("submission/config.json", "w"), indent=1)

notes = f"""# Submission notes

LoRA adapter (r=16, alpha=32) for `google/embeddinggemma-2`, trained on
synthetic queries generated from the collection with Qwen2.5-3B-Instruct,
MultipleNegativesRankingLoss with in-batch + {K} dense-mined hard negatives,
custom loop, 1 pass over {steps}*{B} examples, max_seq_length 128 during
training, {DP!r} document / {QP!r} query prompt at scoring.
"""
open("submission/NOTES.md", "w").write(notes)

# ---- quick eval (only if time allows) ------------------------------------
try:
    if time.time() < SCRIPT_END - 90:
        tuned_corpus = encode(corpus_texts, batch_size=128)
        vq, vp = [], []
        for i, d in enumerate(docs):
            if i in val_idx:
                for q in queries[d["id"]]:
                    vq.append(QP + q)
                    vp.append(i)
        qemb = encode(vq, batch_size=256)
        sims = qemb @ tuned_corpus.T
        order = np.argsort(-sims, axis=1)
        ranks = np.array([int(np.where(order[r] == vp[r])[0][0]) for r in range(len(vp))])
        m = {"Hit@1": float((ranks < 1).mean()), "Hit@10": float((ranks < 10).mean()),
             "MRR": float((1.0 / (ranks + 1)).mean()), "n": len(vp)}
        log("TUNED VAL", json.dumps(m))
        json.dump(m, open("train/metrics_fast.json", "w"), indent=1)
except Exception as e:
    log("eval failed", repr(e))

print("PAGER_DONE_FAST", steps, flush=True)
