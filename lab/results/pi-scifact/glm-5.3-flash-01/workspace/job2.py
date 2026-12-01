import json, os, time, math, random
t_start=time.time()
def log(*a): print(f"[{time.time()-t_start:7.1f}s]", *a, flush=True)
os.environ["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"
WORK=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(WORK,"out"); os.makedirs(OUT,exist_ok=True)
os.system("pip install -q sentence-transformers==6.2.0 transformers==5.21.0 peft")
os.system("pip uninstall -y -q torchao")
log("pip done")
import numpy as np, torch, torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from peft import LoraConfig, get_peft_model

torch.manual_seed(0); random.seed(0); np.random.seed(0)
QUERY_PROMPT="task: search result | query: "
DOC_PROMPT="title: {title} | text: "

def doc_text(t,x,p=DOC_PROMPT):
    return p.replace("{title}",t)+x if "{title}" in p else t+" "+x

docs=[json.loads(l) for l in open(os.path.join(WORK,"corpus/corpus.jsonl"))]
idx_of={d["id"]:i for i,d in enumerate(docs)}
queries=[json.loads(l) for l in open(os.path.join(WORK,"out/queries.jsonl"))]
negs=json.load(open(os.path.join(os.path.dirname(OUT),"out/negatives.json")))
log("corpus",len(docs),"queries",len(queries))

train=[q for q in queries if q["split"]=="train" and q["query"]]
val=[q for q in queries if q["split"]=="val" and q["query"]]
log("train",len(train),"val",len(val))

model = SentenceTransformer("google/embeddinggemma-2", device="cuda",
    model_kwargs={"dtype": torch.bfloat16, "attn_implementation": "sdpa"},
    config_kwargs={"vision_config": None, "audio_config": None})
model.max_seq_length=1024
log("model loaded")

tok=model.tokenizer
def encode(texts, grad=False, bs=64, msl=1024):
    embs=[]
    for s in range(0,len(texts),bs):
        b=texts[s:s+bs]
        f=tok(b,padding=True,truncation=True,max_length=msl,return_tensors="pt")
        f={k:v.to("cuda") for k,v in f.items()}
        with torch.set_grad_enabled(grad):
            o=model[0](dict(f))
            e=model[1](o)["sentence_embedding"]
            e=F.normalize(e,dim=-1)
        embs.append(e)
    return torch.cat(embs) if len(embs)>1 else embs[0]

# ---------- build training anchors ----------
# anchors: (anchor_text, positive_doc_id, [hard_neg_ids])
anchors=[]
for q in train:
    anchors.append((QUERY_PROMPT+q["query"], q["id"]))
for q in train:
    d=docs[idx_of[q["id"]]]
    anchors.append((QUERY_PROMPT+d["title"], q["id"]))
random.shuffle(anchors)
log("anchors",len(anchors))

peft_cfg=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,bias="none",
    task_type="FEATURE_EXTRACTION",
    target_modules=["q_proj","k_proj","v_proj","o_proj"])
model[0].auto_model=get_peft_model(model[0].auto_model,peft_cfg)
log("peft wrapper type:", type(model[0].auto_model).__name__)
ntrain=sum(1 for _,p in model[0].auto_model.named_parameters() if p.requires_grad)
log("trainable tensors:",ntrain)
model[0].auto_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
log("grad ckpt on")

params=[p for p in model[0].auto_model.parameters() if p.requires_grad]
opt=torch.optim.AdamW(params,lr=3e-4)
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=600)

B=24; H=3; scale=20.0
model.train()
step=0
for ep in range(1):
    for s in range(0,len(anchors),B):
        batch=anchors[s:s+B]
        qtexts=[a[0] for a in batch]
        need=[]
        seen=set()
        for a in batch:
            pid=a[1]
            if pid not in seen: seen.add(pid); need.append(pid)
            for n in negs.get(pid,[])[:H]:
                if n not in seen: seen.add(n); need.append(n)
        dtexts=[]
        for did in need:
            d=docs[idx_of[did]]
            dtexts.append(DOC_PROMPT.replace("{title}",d["title"])+d["text"])
        A=encode(qtexts,grad=True,bs=32,msl=96)
        D=encode(dtexts,grad=True,bs=12,msl=384)
        row_of={did:j for j,did in enumerate(need)}
        targets=torch.tensor([row_of[a[1]] for a in batch],device="cuda")
        logits=A@D.T*scale
        loss=F.cross_entropy(logits,targets)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        step+=1
        if step%10==0: log(f"step {step} loss {loss.item():.4f}")
        if time.time()-t_start>600:
            log("time budget reached, stopping training early"); break
log("training done, steps",step)
model[0].auto_model.gradient_checkpointing_disable()
model.eval()

# save adapter FIRST so it survives even if eval is cut short
model[0].auto_model.save_pretrained(os.path.join(OUT,"adapter"))
log("adapter saved")
json.dump(res,open(os.path.join(OUT,"train_metrics.json"),"w"),indent=1) if False else None

# ---------- correct evaluation ----------
def metrics(items,qe,E):
    S=qe@E.T
    r1=r10=rr=0
    for k,ci in enumerate(items):
        rank=1+int((S[k]>S[k,ci]).sum())
        if rank==1: r1+=1
        if rank<=10: r10+=1
        if rank<=100: rr+=1.0/rank
    n=len(items)
    return {"n":n,"hit@1":r1/n,"hit@10":r10/n,"mrr@100":rr/n}

val_idx=[idx_of[q["id"]] for q in val]
res={}
# base
base_docs=encode([doc_text(d["title"],d["text"]) for d in docs])
base_q=encode([QUERY_PROMPT+q["query"] for q in val])
res["base"]=metrics(val_idx,base_q,base_docs)
log("base val:",res["base"])
del base_docs,base_q; torch.cuda.empty_cache()

# lora, doc prompt with title
lora_docs=encode([doc_text(d["title"],d["text"]) for d in docs])
lora_q=encode([QUERY_PROMPT+q["query"] for q in val])
res["lora_title"]=metrics(val_idx,lora_q,lora_docs)
log("lora(val) title-prompt:",res["lora_title"])

# lora, doc prompt without title
docs2=[doc_text(d["title"],d["text"],"title: none | text: ") for d in docs]
lora_docs2=encode(docs2)
res["lora_notitle"]=metrics(val_idx,lora_q,lora_docs2)
log("lora(val) notitle:",res["lora_notitle"])

json.dump(res,open(os.path.join(OUT,"train_metrics.json"),"w"),indent=1)
log("DONE")
