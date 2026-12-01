import json, os, sys, time
t_start = time.time()
def log(*a):
    print(f"[{time.time()-t_start:7.1f}s]", *a, flush=True)

WORK = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(WORK, "out")
os.makedirs(OUT, exist_ok=True)

# ---------- deps ----------
log("installing deps ...")
r = os.system("pip install -q sentence-transformers==6.2.0 transformers==5.21.0 2>&1 | tail -1")
log("pip rc =", r)

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
log("imports ok, cuda:", torch.cuda.is_available())

QUERY_PROMPT = "task: search result | query: "
DOC_PROMPT = "title: {title} | text: "

def doc_text(title, text):
    if "{title}" in DOC_PROMPT:
        return DOC_PROMPT.replace("{title}", title) + text
    return title + " " + text

# ---------- load corpus ----------
docs = []
with open(os.path.join(WORK, "corpus/corpus.jsonl")) as f:
    for line in f:
        docs.append(json.loads(line))
log("corpus size", len(docs))

def split_of(i):
    return "val" if (int(docs[i]["id"][-5:]) % 8 == 0) else "train"

# ---------- synthetic query generation ----------
LLM = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(LLM)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
gen_model = AutoModelForCausalLM.from_pretrained(
    LLM, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda")
gen_model.eval()
log("LLM loaded")

STYLES = [
    "a direct factual question (what, how, why, does ...)",
    "a short keyword-style phrase without function words",
    "a question about a mechanism, pathway or process",
    "a request to find studies about a specific topic, method or molecule",
    "a question about a clinical application, treatment or outcome",
]
PREAMBLE = (
    "You are simulating search queries for a scientific literature search engine.\n"
    "Below is a scientific document.\n\nTitle: {title}\nAbstract: {abstract}\n\n"
    "Write ONE short search query (5 to 15 words) in the style: {style}.\n"
    "The query must be natural text that a scientist would type into a search box, "
    "and this document must be the single best answer to it among a large corpus. "
    "Mention specific concepts from the document (techniques, molecules, diseases, outcomes) "
    "so the query is specific. Do not copy the title verbatim.\n"
    "Reply with ONLY the query text: no quotes, no label, no explanation."
)

idx = list(range(len(docs)))
prompts = []
for i in idx:
    d = docs[i]
    style = STYLES[i % len(STYLES)]
    msg = PREAMBLE.format(title=d["title"], abstract=d["text"][:2400], style=style)
    prompts.append(tok.apply_chat_template(
        [{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True))

order = sorted(idx, key=lambda i: len(prompts[i]), reverse=True)
gen_queries = [None] * len(docs)
BS = 64
for b in range(0, len(order), BS):
    batch_ids = order[b:b+BS]
    maxlen = max(len(prompts[i]) for i in batch_ids)
    input_ids = torch.full((len(batch_ids), maxlen), tok.pad_token_id, dtype=torch.long)
    attn = torch.zeros((len(batch_ids), maxlen), dtype=torch.long)
    for j, i in enumerate(batch_ids):
        p = tok.encode(prompts[i])
        input_ids[j, maxlen-len(p):] = torch.tensor(p)
        attn[j, maxlen-len(p):] = 1
    with torch.no_grad():
        out = gen_model.generate(
            input_ids.cuda(), attention_mask=attn.cuda(),
            max_new_tokens=48, do_sample=True, temperature=0.9, top_p=0.95,
            pad_token_id=tok.eos_token_id)
    new = out[:, maxlen:]
    for j, i in enumerate(batch_ids):
        s = tok.decode(new[j], skip_special_tokens=True).strip()
        s = s.split("\n")[0].strip().strip('"').strip("*").strip()
        if len(s) > 200:
            s = " ".join(s.split()[:20])
        gen_queries[i] = s
    if b % (BS*4) == 0:
        log(f"generated {b+len(batch_ids)}/{len(docs)}")

n_bad = sum(1 for q in gen_queries if not q)
log("generation done, empty:", n_bad)

with open(os.path.join(OUT, "queries.jsonl"), "w") as f:
    for i in idx:
        f.write(json.dumps({"id": docs[i]["id"], "query": gen_queries[i],
                            "style": STYLES[i % len(STYLES)], "split": split_of(i)}) + "\n")

# free LLM memory before encoding
del gen_model
torch.cuda.empty_cache()

# ---------- encode corpus with base encoder ----------
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("google/embeddinggemma-2", device="cuda",
    model_kwargs={"dtype": torch.bfloat16, "attn_implementation": "sdpa"},
    config_kwargs={"vision_config": None, "audio_config": None})
model.max_seq_length = 1024
log("encoder loaded")

texts = [doc_text(d["title"], d["text"]) for d in docs]
doc_emb = model.encode(texts, batch_size=128, convert_to_numpy=True,
                       normalize_embeddings=True, show_progress_bar=False)
log("doc embeddings", doc_emb.shape)
np.save(os.path.join(OUT, "docemb_base.npy"), doc_emb.astype(np.float16))
with open(os.path.join(OUT, "ids.json"), "w") as f:
    json.dump([d["id"] for d in docs], f)

# ---------- hard negative mining ----------
E = torch.tensor(doc_emb, dtype=torch.float32, device="cuda")
negs = {}
TOPK = 20
for s in range(0, E.shape[0], 512):
    sim = E[s:s+512] @ E.T
    for j in range(sim.shape[0]):
        i = s + j
        sim[j, i] = -2
        top = torch.topk(sim[j], TOPK).indices.tolist()
        negs[docs[i]["id"]] = [docs[t]["id"] for t in top]
with open(os.path.join(OUT, "negatives.json"), "w") as f:
    json.dump(negs, f)
log("negatives mined")

# ---------- baseline metrics on held-out synthetic queries ----------
qid = {}
qtexts = {"val": [], "train": []}
for i in idx:
    q = gen_queries[i]
    if q:
        qid[docs[i]["id"]] = q
        qtexts[split_of(i)].append((docs[i]["id"], q))

qemb = {}
for sp, items in qtexts.items():
    e = model.encode([QUERY_PROMPT + q for _, q in items], batch_size=128,
                     convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    qemb[sp] = (items, e.astype(np.float32))

def metrics(items, qe):
    S = qe @ doc_emb.astype(np.float32).T  # (nq, ndocs)
    hits1, hits10, rr = 0, 0, 0.0
    pos_of = {d: k for k, (d, _) in enumerate(items)}
    for k in range(len(items)):
        ranking = np.argsort(-S[k])[:100]
        pos = pos_of[items[k][0]]
        rank_pos = list(ranking).index(pos) + 1 if pos in ranking else 0
        if rank_pos == 1: hits1 += 1
        if rank_pos >= 1: hits10 += 1
        rr += 1.0/rank_pos if rank_pos else 0.0
    n = len(items)
    return {"n": n, "hit@1": hits1/n, "hit@10": hits10/n, "mrr@100": rr/n}

base_metrics = {sp: metrics(*qemb[sp]) for sp in qemb}
with open(os.path.join(OUT, "base_metrics.json"), "w") as f:
    json.dump(base_metrics, f, indent=1)
log("BASE METRICS", json.dumps(base_metrics, indent=1))
log("job1 done")
