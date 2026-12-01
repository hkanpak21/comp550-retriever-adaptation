# Submission notes

I submit a PEFT LoRA adapter (r=16, alpha=32, dropout=0.05) for
`google/embeddinggemma-2`. It was trained on the collection only:

- Synthetic queries: Qwen2.5-3B-Instruct generated 2 natural search queries per
  abstract (title + first ~800 chars) for all 5,183 documents (10,366 queries).
- Training: MultipleNegativesRankingLoss (scale 20) with in-batch negatives plus
  2 dense-mined hard negatives per query (mined with the frozen base encoder).
  LoRA was applied to the q/k/v/o and gate/up/down projections of the last 8 of
  24 transformer layers (1.70M trainable params). max_seq_length 96, batch 16,
  AdamW lr 2e-4, 3 epochs over a 2,000-pair subset.
- Held-out validation (400 docs, 800 queries, retrieval over all 5,183 docs):
  Hit@1 0.9425, Hit@10 0.9975, MRR 0.9657.

Scoring prompts are the task defaults: query
`"task: search result | query: "`, document `"title: {title} | text: "`.
`max_seq_length` is set to 1024 so long abstracts are not truncated.

`submission/model/` contains `adapter_config.json` and
`adapter_model.safetensors` (the standard PEFT layout); it also contains the
full adapted HF state dict (`config.json` + `model.safetensors`) as a byproduct
of the in-place injection used by the installed PEFT version.
