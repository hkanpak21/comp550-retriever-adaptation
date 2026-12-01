import os, json, random, time
from pathlib import Path

OUT = Path('/content/work/generated_queries.jsonl')
docs=[]
with open('/content/work/corpus/corpus.jsonl') as f:
    for line in f:
        docs.append(json.loads(line))

# Generated strictly from collection documents.
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
name='Qwen/Qwen2.5-1.5B-Instruct'
tok=AutoTokenizer.from_pretrained(name, padding_side='left')
model=AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, device_map='cuda', attn_implementation='sdpa')
model.eval()
prompt='''Create a short natural-language search query that a researcher might use to find the paper described below. The query should state the scientific topic, central finding, subject, method, or outcome. Do not mention "paper", "article", "study", or a title. Do not copy an exact long phrase from the abstract. Make it 5-20 words, concise and factual. Output only the query.

TITLE: {title}
ABSTRACT: {text}'''

def clean(s):
    s=s.strip().split('\n')[0].strip().strip('"')
    return ' '.join(s.split())[:350]

# One broad query and one focused query per document. Batch generation.
allp=[]
for d in docs:
    text=d['text'][:2600]
    allp.append(tok.apply_chat_template([{'role':'user','content':prompt.format(title=d['title'],text=text)}], tokenize=False, add_generation_prompt=True))

start=time.time(); B=32
with open(OUT,'w') as fo:
  for i in range(0,len(allp),B):
    batch=allp[i:i+B]
    enc=tok(batch, return_tensors='pt', padding=True, truncation=True, max_length=1024).to('cuda')
    with torch.inference_mode():
      out=model.generate(**enc, max_new_tokens=45, do_sample=True, temperature=0.65, top_p=0.9, pad_token_id=tok.eos_token_id)
    gen=out[:,enc['input_ids'].shape[1]:]
    qs=tok.batch_decode(gen,skip_special_tokens=True)
    for j,q in enumerate(qs):
      d=docs[i+j]
      q=clean(q)
      if len(q.split())<3: q=d['title'][:200]
      fo.write(json.dumps({'doc_id':d['id'],'query_id':f"{d['id']}_q0",'query':q})+'\n')
    if i%320==0: print(i,time.time()-start,flush=True)
print('DONE',len(docs),time.time()-start)
