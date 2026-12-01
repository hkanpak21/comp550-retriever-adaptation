import json, os, subprocess, sys, time
T0=time.time()
def log(*a): print(f"[{time.time()-T0:7.1f}s]",*a,flush=True)
def sh(c): log("RUN"," ".join(c)); subprocess.run(c,check=True)
sh([sys.executable,"-m","pip","install","-q","--upgrade","sentence-transformers==6.2.0","transformers==5.21.0","peft","accelerate","safetensors"])
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER","1")
import numpy as np, torch
torch.manual_seed(0); np.random.seed(0)
QP="task: search result | query: "
def doc_text(d): return f"title: {d['title']} | text: {d['text']}"
docs=[json.loads(l) for l in open("corpus/corpus.jsonl")]
queries={json.loads(l)["id"]:json.loads(l)["queries"] for l in open("queries.jsonl")}
rng=np.random.RandomState(42); perm=rng.permutation(len(docs)); val=set(perm[:400].tolist())
from sentence_transformers import SentenceTransformer
from peft import PeftModel
log("loading base ...")
model=SentenceTransformer("google/embeddinggemma-2",device="cuda",
    model_kwargs={"dtype":torch.bfloat16,"attn_implementation":"sdpa"},
    config_kwargs={"vision_config":None,"audio_config":None})
model.prompts={}; model.default_prompt_name=None; model.max_seq_length=1024
corpus=[doc_text(d) for d in docs]
vq=[]; vp=[]
for i,d in enumerate(docs):
    if i in val:
        for q in queries[d["id"]]:
            vq.append(QP+q); vp.append(i)
vp=np.array(vp)
def enc(t,b=128): return np.asarray(model.encode(t,batch_size=b,normalize_embeddings=True,show_progress_bar=False,convert_to_numpy=True),dtype=np.float32)
def metrics(C,Q,pos):
    hits1=hits10=0; rr=0.0; n=len(pos)
    for s in range(0,n,512):
        sim=Q[s:s+512]@C.T; p=pos[s:s+512]
        order=np.argsort(-sim,axis=1)
        for r in range(len(p)):
            rank=int(np.where(order[r]==p[r])[0][0]); hits1+=rank<1; hits10+=rank<10; rr+=1.0/(rank+1)
    return {"Hit@1":hits1/n,"Hit@10":hits10/n,"MRR":rr/n,"n":n}
C=enc(corpus); Q=enc(vq)
base=metrics(C,Q,vp); log("BASE",json.dumps(base))
# apply adapter the way the scorer is expected to
model[0].auto_model=PeftModel.from_pretrained(model[0].auto_model,"train/adapter_check")
model.prompts={}; model.default_prompt_name=None
log("adapter loaded")
C2=enc(corpus); Q2=enc(vq)
tuned=metrics(C2,Q2,vp); log("TUNED",json.dumps(tuned))
out={"base":base,"tuned":tuned,"delta_mrr":tuned["MRR"]-base["MRR"]}
json.dump(out,open("train/verify_metrics.json","w"),indent=1)
print("PAGER_DONE_VERIFY",json.dumps(out),flush=True)
