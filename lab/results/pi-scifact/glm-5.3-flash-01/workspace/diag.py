import json, os, time
t0=time.time()
def log(*a): print(f"[{time.time()-t0:6.1f}s]", *a, flush=True)
WORK=os.path.dirname(os.path.abspath(__file__))
os.system("pip install -q sentence-transformers==6.2.0 transformers==5.21.0")
log("pip done")

import numpy as np, torch
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("google/embeddinggemma-2", device="cuda",
    model_kwargs={"dtype": torch.bfloat16, "attn_implementation": "sdpa"},
    config_kwargs={"vision_config": None, "audio_config": None})
model.max_seq_length = 1024
log("model loaded")

docs=[json.loads(l) for l in open(os.path.join(WORK,"corpus/corpus.jsonl"))]
queries={}
for l in open(os.path.join(WORK,"out/queries.jsonl")):
    d=json.loads(l); queries[d["id"]]=d["query"]

# subset: 300 docs
idx=[i for i in range(len(docs))][:300]
E_variants={}
def enc(texts, bs=128):
    return model.encode(texts, batch_size=bs, convert_to_numpy=True,
                        normalize_embeddings=True, show_progress_bar=False)

def doc_text(title,text,prompt):
    if "{title}" in prompt: return prompt.replace("{title}",title)+text
    return title+" "+text

QP={"q1":"task: search result | query: ","q2":"","q3":"query: "}
DP={"d1":"title: {title} | text: ","d2":"title: none | text: ","d3":"","d4":"text: "}

results={}
doc_emb={}
for dk in DP:
    doc_emb[dk]=enc([doc_text(docs[i]["title"],docs[i]["text"],DP[dk]) for i in idx])
    log("encoded docs",dk)

for qk in QP:
    qe=enc([QP[qk]+queries[docs[i]["id"]] for i in idx])
    log("encoded queries",qk)
    for dk in DP:
        S=qe@doc_emb[dk].T
        ranks=[]
        for k in range(len(idx)):
            ranking=np.argsort(-S[k])
            ranks.append(list(ranking).index(k)+1)
        ranks=np.array(ranks)
        results[f"{qk}|{dk}"]={"hit@1":float((ranks==1).mean()),
                               "hit@10":float((ranks<=10).mean()),
                               "mrr":float((1.0/ranks).mean())}

# sanity stats on default doc embeddings
E=doc_emb["d1"]
sims=(E@E.T)
off=sims[~np.eye(len(E),dtype=bool)]
log("doc-doc cosine: mean %.4f p99 %.4f max %.4f"%(off.mean(),np.percentile(off,99),off.max()))
log("self cosine mean %.4f"%np.diag(sims).mean())
log("norm mean %.4f std %.4f"%(np.linalg.norm(E,axis=1).mean(),np.linalg.norm(E,axis=1).std()))

# q-d similarity stats for default pair
qe=enc(["task: search result | query: "+queries[docs[i]["id"]] for i in idx])
qd=(qe@doc_emb["d1"].T)
log("q-selfdoc sim mean %.4f"%np.diag(qd).mean(), "q-randoc sim mean %.4f"%qd.mean())
log("nan in emb:", bool(np.isnan(doc_emb['d1']).any()))

json.dump(results,open(os.path.join(WORK,"out","diag.json"),"w"),indent=1)
log(json.dumps(results,indent=1))
