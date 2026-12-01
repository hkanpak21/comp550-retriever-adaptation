"""Generate synthetic search queries for each corpus document with a small
instruct LLM.  Batched generation for speed.  Runs on the GPU VM.

Output: queries.jsonl with one object per line:
    {"id": ..., "queries": ["...", ...]}
"""
import json
import os
import subprocess
import sys
import time

T0 = time.time()
TIME_BUDGET = 1200.0


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def sh(cmd):
    log("RUN", " ".join(cmd))
    subprocess.run(cmd, check=True)


sh([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
    "transformers==5.21.0", "accelerate", "hf_transfer", "safetensors"])
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

log("torch", torch.__version__, "cuda", torch.cuda.get_device_name(0))

MODEL = os.environ.get("GEN_MODEL", "Qwen/Qwen2.5-3B-Instruct")
N_PER_DOC = int(os.environ.get("N_PER_DOC", "2"))
BATCH = int(os.environ.get("GEN_BATCH", "48"))

docs = []
with open("corpus/corpus.jsonl") as f:
    for line in f:
        docs.append(json.loads(line))
log("docs", len(docs))

tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.bfloat16, device_map="cuda",
    attn_implementation="sdpa")
model.eval()
log("model loaded")

SYS = ("You write search queries for a scientific literature search engine. "
       "Given the title and abstract of a paper, output exactly one natural "
       "search query that a researcher could type to find this paper. "
       "The query must be self-contained, 6-16 words, and must not contain "
       "any numbering, quotes, or extra commentary.")


def make_prompt(d):
    abstract = d["text"][:800]
    return [
        {"role": "system", "content": SYS},
        {"role": "user", "content": f"Title: {d['title']}\n\nAbstract: {abstract}\n\nSearch query:"},
    ]


out_path = "queries.jsonl"
n_done = 0
t_gen = time.time()
with open(out_path, "w") as fout:
    for start in range(0, len(docs), BATCH):
        if time.time() - T0 > TIME_BUDGET:
            log("soft time budget reached, stopping generation")
            break
        batch = docs[start:start + BATCH]
        prompts = [tok.apply_chat_template(make_prompt(d), tokenize=False,
                                           add_generation_prompt=True) for d in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=1024).to("cuda")
        with torch.no_grad():
            gen = model.generate(
                **enc, max_new_tokens=40, do_sample=True, temperature=0.9,
                top_p=0.9, num_return_sequences=N_PER_DOC,
                pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        new = new.view(len(batch), N_PER_DOC, -1)
        for j, d in enumerate(batch):
            qs = []
            for r in range(N_PER_DOC):
                q = tok.decode(new[j, r], skip_special_tokens=True).strip()
                q = q.split("\n")[0].strip().strip('"').strip()
                if len(q) >= 12:
                    qs.append(q)
            if not qs:
                qs = [d["title"]]
            fout.write(json.dumps({"id": d["id"], "queries": qs}) + "\n")
            n_done += 1
        if (start // BATCH) % 10 == 0:
            fout.flush()
            rate = n_done / (time.time() - t_gen)
            log(f"generated {n_done}/{len(docs)}  {rate:.1f} docs/s  "
                f"eta {(len(docs) - n_done) / max(rate, 1e-6):.0f}s")
            print("SAMPLE", json.dumps({"title": batch[0]["title"], "queries": qs if batch else []}), flush=True)

log("wrote", out_path, "docs", n_done)
print("PAGER_DONE_GEN", n_done, flush=True)
