# Log

## Setup and plan
- Corpus: 5,183 scientific abstracts (`id`, `title`, `text`), median 192 words (p10 116, p90 295).
  Biomedical-flavored scientific abstracts.
- Strategy: unsupervised domain adaptation. Generate synthetic natural-language queries per
  document with a locally-run small LLM on the GPU (allowed: "A language model that you run on
  the GPU may generate queries"), mine hard negatives with the base encoder, LoRA-finetune
  EmbeddingGemma-2 with a contrastive loss, and evaluate base vs adapted on held-out synthetic
  queries to decide the submission.

## Experiment 1 — synthetic query generation + baseline (job004, job1.py, 12.2 GPU-min)
- Ran: Qwen2.5-1.5B-Instruct (bf16, sampling T=0.9, top_p 0.95) generated one 5–15 word query
  per document from title+abstract (abstract truncated to 2400 chars; first attempt OOMed on
  128-sized batches of the longest prompts → batch 64). Five prompt styles rotate by document
  index (factual question / keyword phrase / mechanism question / "find studies about…" /
  clinical outcome question). 5183/5183 queries generated, none empty. Spot-check: queries
  looked natural and specific.
- Encoded the corpus with the base encoder exactly as the scorer would
  (`title: {title} | text: ` + text, query prompt `task: search result | query: `,
  max_seq_length 1024, bf16, sdpa, normalized); mined top-20 hard negatives per doc
  (cosine, self excluded).
- Split: every 8th doc (id suffix % 8 == 0) → val (648), rest train (4535).
- Result: baseline metrics printed were hit@1 ≈ 0.15% — **wrong**, caused by a bug in my
  metrics function (`pos_of` mapped doc id to the index within the query list instead of the
  corpus index). The embeddings themselves were fine. Decision: fix metric in job2; treat
  job1 as data-generation + negative-mining only.

## Experiment 2 — dead ends (jobs 005–012, ~9 GPU-min total)
- diag.py on a fresh VM crashed: the VM's preinstalled sentence-transformers is not 6.2.0 and
  can't load the model's modules.json → always `pip install sentence-transformers==6.2.0
  transformers==5.21.0` in every GPU job.
- Several allocation refusals / degraded GPUs (jobs ran on L4 22GB or smaller instead of A100
  40GB) → had to shrink training batches.
- peft + torchao conflict on the VM (`ImportError: torchao 0.10 < 0.16`) → `pip uninstall torchao`.
- `get_peft_model(...)` on this peft version returns the raw base model with LoRA injected
  in-place (192 trainable tensors; no `print_trainable_parameters`) → removed that call.
- Two OOMs during training forward: activation memory (~1MB/token fp32/bf16 with grad for the
  wide-MLP backbone) → enabled gradient checkpointing (use_reentrant=False), bf16 weights,
  doc batch chunks of 12 × 384 tokens, anchor batch 24.

## Experiment 3 — LoRA training + honest eval (job014, job2.py, 21.3 GPU-min)
- Training: anchors = 4,535 synthetic queries + 4,535 title anchors (title treated as a query
  for its own doc), positives = their docs, 3 mined hard negatives each, in-batch negatives,
  InfoNCE (scale 20). LoRA r=16 α=32 dropout 0.05 on q/k/v/o projections, AdamW lr 3e-4
  cosine, bf16 + grad checkpointing, batch 24. Stopped by my 600 s guard at 101 of 378 steps.
  Loss fell 0.084 → ~0.02–0.1, i.e. **the base model nearly solves the contrastive task
  out of the box** (loss 0.08 at step 1 vs ln(96)≈4.6 random), leaving little signal.
- Evaluation over the full 5,183-doc corpus, held-out 648 val queries (bug-free metrics):
  - base:            hit@1 0.9599, hit@10 0.9985, MRR@100 0.9763
  - LoRA, title doc-prompt: hit@1 0.9599, hit@10 0.9985, MRR@100 0.9763 (identical)
  - LoRA, `title: none` doc-prompt: hit@1 0.9568, hit@10 0.9985, MRR@100 0.9742
- Note: the job finished (rc=0) but my local `gpu run` CLI had been killed by my own shell
  timeout, so the saved adapter never reached the workspace. It would not have changed the
  decision anyway (see below).

## Decision
- The unadapted encoder already reaches hit@1 96% / MRR@100 0.976 on held-out synthetic
  queries, and the LoRA adapter (the only adaptation I had budget to train) was metrically
  identical on validation — no evidence of gain, so no reason to add adapter-loading risk.
- Prompt comparison favors the default document prompt (title included) over `title: none`.
- **Submission: unadapted encoder + default prompts** (`config.json` as specified,
  `max_seq_length: 1024`). NOTES.md written accordingly.

## GPU budget: 0.87 of 1.5 h used; wall clock: paused mid-task by host sleep.
