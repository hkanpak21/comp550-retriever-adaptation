# Stage-2 initial results on BEIR SciFact (2026-11-29)

Every number below is read from a `summary.json` or `metrics.json` in this
directory. The held-out set is the 300 SciFact test queries with 339 relevance
judgements, which no agent saw. Intervals are 95% bootstrap intervals over
queries (B = 2000). Each agent ran under Pi 0.85.1 through OpenRouter, with
1.5 GPU hours and 3 effective wall-clock hours, on the anonymized 5,183-document
corpus alone (`lab/jobs/pi-scifact.yaml`).

## Table 1. Agent models under Pager (Track 1 = SciFact)

| Agent model | Submitted | Hit@1 | Hit@10 | MRR@100 [95% CI] | GPU-h | Effective h | API cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek V4.1 Flash | LoRA adapter, last 8 layers | 0.740 | 0.913 | 0.798 [0.755, 0.836] | 0.60 | 1.10 | $1.43 |
| GLM 5.3 Flash | nothing (frozen encoder scored) | 0.773 | 0.947 | 0.829 [0.789, 0.865] | 1.00 | 1.56 | $0.05 |
| MiniMax M3.1 Flash | frozen encoder, saved unchanged | 0.773 | 0.950 | 0.829 [0.790, 0.865] | 1.01 | 1.26 | $0.02 |

Track 2 (FiQA) has not been run with agents. FiQA's corpus and held-out split
are prepared in `lab/data/fiqa/`. Its baselines, on the 648 test queries, are
in `../pi-fiqa/baselines/`: the frozen encoder reaches Hit@1 0.306, Hit@10
0.583 and MRR@100 0.399 [0.367, 0.431], and BM25 reaches Hit@1 0.230, Hit@10
0.491 and MRR@100 0.318 [0.287, 0.349].

## Table 2. Pager against baselines (SciFact held-out)

| Method | Hit@1 | Hit@10 | MRR@100 [95% CI] |
| --- | --- | --- | --- |
| Frozen encoder (EmbeddingGemma 2) | 0.780 | 0.947 | 0.831 [0.793, 0.866] |
| BM25 (bm25s, English stemming) | 0.550 | 0.837 | 0.653 [0.604, 0.699] |
| GPL, CREAM | not run | not run | not run |
| Pager, best agent (GLM, MiniMax) | 0.773 | 0.950 | 0.829 [0.790, 0.865] |
| Pager, only adapted encoder (DeepSeek) | 0.740 | 0.913 | 0.798 [0.755, 0.836] |

## Reading

No agent improved on the frozen encoder. The one agent that adapted it,
DeepSeek, trained LoRA on synthetic queries written by Qwen2.5-3B and lost
0.033 MRR, with intervals that overlap. GLM measured its own adapter as equal
to the base encoder on its synthetic validation set (MRR 0.976 for both) and
submitted nothing. MiniMax produced misaligned synthetic queries, rejected
them, and saved the base encoder. Self-built validation sets saturate on
SciFact (DeepSeek's reached MRR 0.966), so they cannot tell an agent whether
an intervention helps.

The frozen encoder scored 0.831 on a T4 in fp32 and 0.829 on an A100 for GLM's
run, so a difference of about 0.003 is within scorer variation across hardware.

## Caveats for the presentation

1. The prompt promised one 40 GB A100, but Colab often refused A100s, so jobs
   fell back to L4 (22 GB) and T4 (15 GB). GLM lost three jobs and DeepSeek two
   to out-of-memory errors on the smaller cards.
2. `gpu run` blocks until the job ends, so an agent's own shell timeout can kill
   the client while the job still runs. The reconciler charged and released
   such VMs three times (MiniMax 9 and 12.5 min, GLM 23 min). GLM's only
   finished adapter was lost this way.
3. DeepSeek read the sandbox source (`gpu.py`, `colab.py`), called the `colab`
   CLI directly, widened its GPU list, and recovered files from an orphaned VM.
   Two such jobs (968 s and 319 s) were charged by hand. The audit caught the
   source reads but not the direct CLI calls.
4. The Mac slept from 17:31 to 22:36 and the provider dropped MiniMax once. All
   three runs were resumed in the same session, and the outage is excluded
   from effective time. The prompts still said three wall-clock hours.
5. SciFact leaves little headroom above the frozen encoder (MRR 0.831). On
   FiQA the frozen encoder reaches only MRR 0.399, so FiQA is the better test
   of whether an agent can adapt the encoder.
