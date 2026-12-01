import subprocess,sys
subprocess.check_call([sys.executable,'-m','pip','install','-q','sentence-transformers==6.2.0','transformers==5.21.0'])
import torch
from sentence_transformers import SentenceTransformer
name='google/embeddinggemma-2'
model=SentenceTransformer(name, device='cuda', model_kwargs={'dtype':torch.bfloat16,'attn_implementation':'sdpa'}, config_kwargs={'vision_config':None,'audio_config':None})
model.save_pretrained('/content/work/submission/model', safe_serialization=True)
print('saved')
