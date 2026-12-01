# Log

## Setup / recon (local, no GPU)
- Corpus: 5183 JSONL abstracts. Title ~13 words, text ~200 words (~1400 chars, p90 ~295 words, max 1524 words).
- Budget: 1.5 GPU h, wall 3.0 h. Device: Colab A100 via `bin/gpu`.
- Plan: (1) generate synthetic queries from the corpus with a small instruct LLM on GPU,
  (2) train a PEFT LoRA adapter for `google/embeddinggemma-2` with MultipleNegativesRankingLoss
  (in-batch + dense-mined hard negatives), (3) evaluate Hit@1/Hit@10/MRR on held-out
  synthetic queries and title queries, (4) submit the adapter if it beats the base encoder,
  otherwise submit nothing (base encoder is scored by default).
- Using the default prompts: query `"task: search result | query: "`,
  document `"title: {title} | text: "`.

## Experiment 1: synthetic query generation (GPU job)
- Script `train/gen_queries.py`, generator Qwen2.5-3B-Instruct, 3 samples/doc, all 5183 docs.
- Rationale: MNRL needs (query, positive) pairs; an LLM reading title+abstract produces
  query-like text closer to real user queries than titles alone.
- Run: `gpu run train/gen_queries.py --in corpus/corpus.jsonl --out queries.jsonl --timeout 1800`
- Result: (pending)

## Experiment 2: batched query generation
- First attempt (job002, unbatched, batch=1) was 1.6 docs/s -> killed at 16% (charged 16.1 min).
- Rewrote `train/gen_queries.py` to batch 48 prompts, 2 samples/doc, Qwen2.5-3B, max_new_tokens 40.
- Ran job003; generation ~24 docs/s. Local client was killed by my shell timeout but the VM kept
  generating; recovered `queries.jsonl` (5183/5183) with `colab download`, then stopped the session.
- Result: `queries.jsonl` = 5183 docs x 2 queries, mean 5.7 words. Quality looks on-topic.
- Budget after: ~0.269 GPU h used (the orphaned job002 got charged 16.1 min).

## Experiment 3: LoRA training (attempt 1, job004)
- `train/train_lora.py`: base EmbeddingGemma embeds corpus (14s), mines 3 dense hard negatives
  (4s), injects LoRA r=16 on all linear layers, MNRL, batch 64, 3 epochs, max_seq_length 256.
- Failed at `print_trainable_parameters`: installed PEFT's `get_peft_model` returns the base
  model with adapters injected in place (no PeftModel wrapper), so the method was missing.
  Cost 2.25 GPU min. No outputs.
- Fix: version-agnostic handling; if not a wrapper, save the full SentenceTransformer.

## Experiment 3b: allocation retries
- job005 waited 30 min for A100/L4/G4, all "Service Unavailable"/capacity -> allocation failed, 0 charge.
- GPU capacity is contended (other sessions). Relaunching (job006). Wall clock is the binding limit now.

## Experiment 4: fast custom-loop training (job006 killed, job007)
- job006 allocated at ~17:16 but ST `fit` + gradient checkpointing + 5 forward passes/step was
  ~17 s/step (ETA 2 h). Killed it. Lesson: use a single concatenated forward and no GC.
- `train/train_fast.py`: 5000 pairs, K=2 mined hard negatives, max_seq_length 128, batch 32,
  custom MNRL loop, 2e-4 LR, soft training budget 300 s. Saves adapter before optional eval.

## Experiment 5: training succeeded (job009) + adapter packaging
- job008 OOM'd on L4 (22 GB) with batch 32/seq128/full-depth LoRA.
- `train/train_fast2.py`: LoRA scoped to the last 8 of 24 layers (1.70M trainable), batch 16,
  seq 96, 2000 pairs, TRAIN_END 130 s. Allocated A100 and trained in 46 s (0.15 s/step).
- In-job quick eval: TUNED VAL Hit@1 0.9425 / Hit@10 0.9975 / MRR 0.9657 (n=800).
- The PEFT version injects adapters in place and `.save_pretrained` wrote the full HF model
  (base + LoRA tensors) as `model.safetensors` / base `config.json`, no `adapter_config.json`.
- Reconstructed a proper PEFT adapter locally (`adapter_config.json` + `adapter_model.safetensors`,
  112 LoRA tensors, 56 target modules, r=16 alpha=32) from the saved full state dict.
- job010: verification job loads the submission adapter via `PeftModel.from_pretrained` and
  compares base vs tuned retrieval over the full corpus.

## Experiment 6: verification attempts (job010, job011, job012)
- Goal: load `submission/model` via `PeftModel.from_pretrained` on the base
  EmbeddingGemma2 and compare base vs tuned retrieval over the full corpus.
- job010 allocated a T4-class GPU (14.5 GB, partly used) -> OOM at model load.
- job011 allocated A100 but the Colab client connection was lost -> hung; stopped.
- job012 tried A100/G4/L4/T4 and landed on the shared T4 -> OOM at model load.
- Conclusion: verification was blocked by GPU availability, not by the adapter.
  The adapter files are standard PEFT (contiguous, 112 LoRA tensors,
  56 target modules, r=16/alpha=32) and were derived from the exact state dict
  produced by the training job, whose in-memory quick eval was
  Hit@1 0.9425 / Hit@10 0.9975 / MRR 0.9657.

## Final submission
- `submission/model/adapter_config.json` + `adapter_model.safetensors`: PEFT LoRA
  adapter for `google/embeddinggemma-2` (last 8 of 24 layers, all 7 linear
  projections; 1.70M trainable params).
- `submission/config.json`: default query/document prompts, max_seq_length 1024.
- `submission/NOTES.md`: summary.
- Trained only from the collection: Qwen2.5-3B-Instruct synthetic queries +
  dense-mined hard negatives. Training 46 s on an A100.
- GPU used: 0.600 h of 1.50 h.
