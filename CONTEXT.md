# comp550-retriever-adaptation

COMP550 Trending Topics in Deep Learning (Aykut Erdem), Fall 2026. Started 2026-10-26.
The proposal follows Serkan's framing of 2026-10-30, with the Yargıtay pilot added on 2026-11-01.

## What this is

An LLM agent works in a tool sandbox under a compute budget. It inspects unlabeled
data, chooses an adaptation intervention (pair synthesis, contrastive tuning of
EmbeddingGemma 2, re-indexing, lexical–dense fusion), scores candidates on a
validation set it builds, and commits or rolls back. Two tracks: Turkish Supreme
Court decisions (text) and Mem-Gallery (multimodal conversational memory).

## The claim

An LLM agent that diagnoses retrieval failures and adapts its own encoder under a
compute budget beats frozen encoders and fixed-schedule adaptation at equal compute,
and its self-built validation tracks held-out performance. Status: pending.

## Deadlines

From the course page, https://aykuterdem.github.io/classes/comp550.f26/project.html.
The page is inconsistent on some dates; confirm with the instructor.

| Item | Due | Limit |
| --- | --- | --- |
| Proposal | 2026-11-01 | 1–2 pages incl. references, `lib/proposal/` |
| Progress presentation | 2026-12-01 to 12-03 | |
| Progress report | 2026-12-06 (page also says 11-28) | 4–6 pages excl. bibliography, needs a baseline |
| Final presentation | 2027-01-12 to 01-14 | |
| Final report | 2027-01-17, no late submission | 8 pages excl. acknowledgements and references, `paper/` |

## People

| Handle | Name | Role |
| --- | --- | --- |
| serkan | Serkan Hamdi Güğül | first author, equal contribution, GitHub shamdiggl |
| halil | Halil İbrahim Kanpak | equal contribution, GitHub hkanpak21 |

## Terminology ledger

| Term | Means | Never called |
| --- | --- | --- |
| encoder | the embedding model that indexes the store, EmbeddingGemma 2 | retriever model, embedder |
| Pager | the system: the agent with its sandbox, named after the virtual-memory pager (title since 2026-11-01) | runtime, ARA |
| agent | the LLM that calls the sandbox tools; in all writing, "Claude Code agent", never a model name | controller model name |
| sandbox | the tool environment the agent acts through | harness |
| intervention | one adaptation step the agent can choose | strategy, action |
| Track 1 | 100,000 Yargıtay decisions, 196 dev and 197 held-out questions | legal benchmark |
| Track 2 | Mem-Gallery, 20 scenarios, 1,490 images | multimodal benchmark |
| development set | the 196 Track 1 questions that guided the pilot agent | test set |
| held-out set | the 197 Track 1 questions, scored once after a run stops | dev |

## Pilot (Track 1)

Record: `lab/results/yargitay-pilot/`. Runs live in `~/Documents/NM/RESEARCH/playground/yargitay-gemma/agent/`.
Proposal reports four rows, two decimals, development set only. Ruling of 2026-11-01:
the proposal names no model, gives no training details and shows only the final
state of the dense-only lineage and of the free-architecture run.

## Baselines

Every results table compares Pager with these, at equal GPU-hours where the
baseline trains:

- the frozen encoder;
- BM25;
- GPL and CREAM on a fixed schedule;
- a fine-tuned encoder, EmbeddingGemma 2 fine-tuned by a fixed recipe that no
  agent chooses. Added 2026-12-01 at Halil's request. Its training data and
  recipe are open: the benchmark's own training split (SciFact and FiQA ship
  one) or synthetic queries from the corpus.

None of the training baselines has been run.

## Current state

Proposal at 2 pages, built from `lib/numbers.csv`. `paper/` holds an empty
report-template scaffold. No held-out score has been taken for any agent run.
The positioning in `lib/literature/positioning.md` predates the current framing.

Stage 2, 2026-11-29: Pi agents (DeepSeek V4.1 Flash, GLM 5.3 Flash, MiniMax
M3.1 Flash) ran on BEIR SciFact with 1.5 GPU-hours each, through
`lab/src/pager_pi/`. None beat the frozen encoder (MRR 0.83 held-out). Tables
and caveats in `lab/results/pi-scifact/tables.md`. FiQA baselines are scored,
and FiQA agent runs are pending.
