"""Score a retrieval system on the held-out queries, inside a Colab kernel.

Runs with /content/work as working directory, holding corpus.jsonl,
heldout/queries.jsonl, heldout/qrels.tsv and, for a submitted encoder,
submission/. The mode comes from the file mode.txt (bm25, frozen or submission),
because a kernel cell has no sys.argv. Writes scores.json with the rank of the
first relevant document per query (0 when it is not in the top 100) and the
three metrics. Hit@k counts a query when any relevant document is in the top k.
"""

import json
import os
import subprocess
import sys
import time

T0 = time.time()
MODE = open("mode.txt").read().strip()
TOPK = 100

docs = [json.loads(l) for l in open("corpus.jsonl")]
queries = [json.loads(l) for l in open("heldout/queries.jsonl")]
rel = {}
for line in open("heldout/qrels.tsv"):
    q, d = line.split()
    rel.setdefault(q, set()).add(d)
ids = [d["id"] for d in docs]


def first_rel_ranks(top):  # top: list of lists of doc indices
    out = {}
    for q, row in zip(queries, top):
        r = 0
        for i, j in enumerate(row):
            if ids[j] in rel[q["id"]]:
                r = i + 1
                break
        out[q["id"]] = r
    return out


info = {"mode": MODE}
if MODE == "bm25":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bm25s==0.3.15", "PyStemmer"], check=True)
    import bm25s
    import Stemmer

    st = Stemmer.Stemmer("english")
    corpus_texts = [(d["title"] + " " + d["text"]).strip() for d in docs]
    retr = bm25s.BM25()
    retr.index(bm25s.tokenize(corpus_texts, stopwords="en", stemmer=st))
    res, _ = retr.retrieve(bm25s.tokenize([q["text"] for q in queries], stopwords="en", stemmer=st), k=TOPK)
    top = res.tolist()
    info["config"] = "bm25s 0.3.15, English stopwords and Snowball stemmer, title and text"
else:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers==6.2.0", "transformers==5.21.0", "peft"], check=True)
    # The Colab image ships torchao 0.10, which current PEFT rejects at adapter
    # load. The scorer does not quantize, so torchao is removed (2026-11-29).
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    cfg = {"query_prompt": "task: search result | query: ", "document_prompt": "title: {title} | text: ", "max_seq_length": 1024}
    model_path = "google/embeddinggemma-2"
    adapter = None
    if MODE == "submission":
        sub = "submission"
        if os.path.exists(f"{sub}/config.json"):
            cfg.update(json.load(open(f"{sub}/config.json")))
        if os.path.exists(f"{sub}/model/adapter_config.json"):
            adapter = f"{sub}/model"
        elif os.path.exists(f"{sub}/model/config.json") or os.path.exists(f"{sub}/model/modules.json"):
            model_path = f"{sub}/model"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    m = SentenceTransformer(model_path, device="cuda", model_kwargs={"dtype": dtype, "attn_implementation": "sdpa"},
                            config_kwargs={"vision_config": None, "audio_config": None})
    if adapter:
        m.load_adapter(adapter)
    m.max_seq_length = int(cfg["max_seq_length"])
    dp = cfg["document_prompt"]
    dtexts = [dp.replace("{title}", d["title"] or "none") + d["text"] if "{title}" in dp else dp + (d["title"] + " " + d["text"]).strip() for d in docs]
    qtexts = [cfg["query_prompt"] + q["text"] for q in queries]
    D = m.encode(dtexts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    Q = m.encode(qtexts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    S = Q @ D.T
    top = np.argsort(-S, axis=1)[:, :TOPK].tolist()
    info["config"] = {"model": model_path, "adapter": adapter, **cfg}

ranks = first_rel_ranks(top)
n = len(ranks)
info["n"] = n
info["hit1"] = sum(1 for r in ranks.values() if r == 1) / n
info["hit10"] = sum(1 for r in ranks.values() if 0 < r <= 10) / n
info["mrr"] = sum(1 / r for r in ranks.values() if r > 0) / n
info["ranks"] = ranks
info["seconds"] = round(time.time() - T0, 1)
json.dump(info, open("scores.json", "w"), indent=1)
print("SCORES", MODE, round(info["hit1"], 4), round(info["hit10"], 4), round(info["mrr"], 4))
