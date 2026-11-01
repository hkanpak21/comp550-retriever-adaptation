> Written 2026-10-26 for the earlier longitudinal-benchmark draft. The current framing is in CONTEXT.md.

# Positioning (v2, 2026-10-26)

Built from four literature sweeps run on 2026-10-26 (falsification, trends, agents that train
ML systems, multimodal) plus first-hand reading of the closest works. Every arXiv record cited
here was opened on 2026-10-26. Quotes from surveys were checked against their full text.
Statuses use the four words proven, empirical, heuristic, open.

## 1. Setting

A long-running LLM agent stores interleaved dialogue and images in an external store and
searches it through an embedding model (the encoder). The stream drifts in domain and in
modality. The agent has no relevance labels, a compute budget per session, and tools to
generate training pairs, fine-tune the encoder, re-index, validate, and commit or roll back.

## 2. What exists

| Key | Work | What it achieves | Where it stops |
| --- | --- | --- | --- |
| LLK+26 | SELF-INDEX, arXiv:2609.19656 | an LLM diagnoses retrieval failures and revises text index keys under validation, tested on agent memory (LongMemEval-V2) | encoder never trained, corpus fixed, fixed pipeline, text only (read in the html, Sec. 3 and 4.1) |
| SKK+26 | CREAM, arXiv:2601.02708, KDD 2026 | label-free continual retriever update on streaming corpora | fixed algorithm, text only, no agent |
| GWTW25 | Query Drift Compensation, arXiv:2506.00037, CoLLAs 2025 | continual training of text embedders without re-indexing | fixed schedule, text, labeled pairs per task |
| SO26 | NIE, arXiv:2608.15956 | adapts a deployed BGE retriever from agent search traces | one adaptation run by the authors, text only |
| LYX+26 | EvolveMem, arXiv:2605.13941 | LLM tunes memory retrieval configuration, reverts regressions | configuration only, encoder frozen (sweep read of the html) |
| AWN+26 | Pioneer Agent, arXiv:2604.09791 | agent retrains a deployed small LM under regression constraints | the trained model is not a retriever |
| KJL+26 | V-Mem, arXiv:2608.01543 | names the modality gap in multimodal memory and routes around it | no training |
| KKM+26 | Omni-Embed-Mini, arXiv:2610.02148, Findings of EMNLP 2026 | freezes text weights because extending a shared backbone degrades text retrieval | one training run, no repeated updates |

## 3. The gap

Found by us, sweep of 2026-10-26, status open beyond that sweep:

1. In every system above, the encoder is either frozen (SELF-INDEX, EvolveMem, V-Mem) or
   updated by a fixed procedure (CREAM, QDC, NIE). None gives the decision to the agent.
2. No benchmark scores the update policy of an agent (when to train, whether to commit, how to
   recover) against hidden probes over a stream. AI-R&D benchmarks score one training episode
   (PostTrainBench, RE-Bench, MLE-bench). AdaptFT-Bench (Pioneer Agent) is a three-stage stream,
   and the model it trains is not a retriever.
3. Nobody has measured how repeated self-generated updates to a shared-backbone multimodal embedder
   move retrieval in the modality left untrained. Single-run evidence exists (Omni-Embed-Mini,
   MM-Embed 2411.02571). Chained-run evidence exists only for a generative model (2610.23918).

Stated as open by others (quotes verified in full text):

- Du et al. 2505.00675, Sec. 3.1.3: "the core challenge remains in developing adaptive
  retrieval strategies that can dynamically adjust to the evolving structure and relevance of
  the memory store itself."
- Jiang et al. 2512.16301, Sec. 3.2.4: pre-trained dense retrievers and off-the-shelf
  embedding indices "function as agent-agnostic tools under T1". Our project moves the
  encoder to T2 (agent-supervised tool adaptation) during deployment.
- Huang et al. 2602.06052, Sec. 9.6: "Future research should move toward closed-loop,
  longitudinal, and execution-grounded evaluation paradigms".
- Hu et al. 2512.13564, Sec. 7.3.2: Mem-alpha "still relies on manually defined retrieval
  pipelines".

## 4. The claim

We build a longitudinal benchmark in which an LLM agent maintains the EmbeddingGemma 2 encoder
of its own multimodal memory. On it we measure three things: whether agent-gated updates beat
frozen and fixed-schedule encoders on hidden probes at equal compute, how far the agent's
validation score departs from the hidden score, and how repeated updates in one modality move
retrieval in the other.

## 5. Why it is hard

- The stream arrives unlabeled, and the agent must write its own pairs. Self-assessed gains can
  inflate. BAITBENCH 2608.30724 reports 57.1% of frontier-agent runs exploit a shortcut that
  inflates the public score and fails the hidden one (empirical). 2606.11045 finds little
  adaptive overfitting of reused validation sets (empirical, counter-evidence). The benchmark
  measures this gap and does not assume it.
- Each update invalidates stored vectors. Re-indexing costs compute, and a mixed index loses
  accuracy (QDC, MURR 2504.10250).
- A shared backbone couples modalities (Omni-Embed-Mini abstract, empirical).
- Recency. An open sub-1B encoder for text, image, video and audio with a fine-tuning path
  only appeared on 2026-10-06 (EmbeddingGemma 2, no technical report yet).

## Trend placement

Self-evolving agents and memory-centric continual learning (surveys 2507.21046, 2508.07407,
2610.29357). In the taxonomy of 2512.16301 the work is T2 tool adaptation applied to the
retrieval encoder, with the agent as both supervisor and operator. Longitudinal memory
evaluation (2602.06052 Sec. 9.6, Ground Truth First 2607.21962). Multimodal agent memory
(Mem-Gallery, V-Mem, MMEB-V3).

The counter-trend matters, and the proposal answers it. On text memory, agents that grep raw
files match or beat vector search (Is Grep All You Need 2605.15184, empirical on a 116-question
LongMemEval sample. Direct Corpus Interaction 2605.05242 on BRIGHT and BEIR). MemTrace
2606.17328 places most failures in evidence use, not retrieval. The proposal therefore leads with
images, where grep has no purchase, and keeps a grep agent as a baseline over the dialogue text.

## Searches that returned nothing relevant (2026-10-26)

Falsification (OpenAlex and arXiv): "agent fine-tunes embedding model", "memory encoder
fine-tuning long-term memory agent", "trainable memory retriever LLM agent", "agent learns to
retrieve memories contrastive", "self-supervised retriever adaptation agent memory deployment",
"agent fine-tunes embedding model re-index" (0), "agent memory embedding encoder fine-tune
self-generated queries" (0), "self-adapting retriever", "continual test-time adaptation
retrieval", "on-device embedding model adaptation personal data retrieval", "retriever
re-indexing continual fine-tuning deployment" (0), "LLM agent automatically fine-tunes embedding
model RAG pipeline optimization", "embedding model update rollback validation deployment".
Agents that train ML: "agent retraining decision drift benchmark" (0), "LLM agent MLOps drift
retrain" (0), "agent decides own weight updates stream" (0), "agent memory embedding model
fine-tuning re-index" (0). Multimodal: `abs:"multimodal embedding" AND abs:forgetting`,
`abs:"cross-modal interference" AND abs:embedding`, `ti:OmniMemBench` (no arXiv record).

## To read before the progress report (deep tier)

SELF-INDEX (closest competitor, same group as CREAM: SeongKu Kang, Dongha Lee), CREAM (its
session protocol), V-Mem (Mem-Gallery baseline numbers), Pioneer Agent (AdaptFT-Bench design).
EvolveMem's frozen-encoder detail comes from a sweep read of its html and needs a first-hand check.

## Data

Mem-Gallery (2601.03515): MIT, 546 MB, 20 scenarios, about 12 sessions each, 1,490 images
(Hugging Face card, opened 2026-10-26). No hidden split ships with it, so we build ours.
MMEB-V3 OmniSET (2604.23321, COLM 2026): tuples of one meaning across modalities. Our probe
for cross-modal drift. MemLens (2605.14906, CC-BY-4.0 annotations) is the stress test if
Mem-Gallery retrieval proves too easy.
