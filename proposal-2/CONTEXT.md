# COMP550 project: agent-maintained storage

Course project for COMP550 Trending Topics in Deep Learning (Aykut Erdem, Fall 2026).
Proposal due 2026-11-01, progress presentations 2026-12-01 to 12-03, progress report
2026-12-06, final presentations 2027-01-12 to 01-14, final report 2027-01-17 (the course
page prints the January dates without a consistent year, and also says "November 28" once
for the progress report; confirm with the instructor).

Authors: Halil İbrahim Kanpak and Serkan Hamdi Güğül.

Build: `make` builds proposal.pdf, prints its page count and removes the LaTeX intermediates.
`make distclean` also removes the PDF. The proposal must stay at 2 pages including references.

## Claim (Halil's wording, 2026-10-26)

An agent is a computing machine. The model is the compute layer, the context is the memory
layer, everything outside is the storage layer. An agent that computes and maintains its
own storage layer gains in long-term memory. The proposal narrows "maintains its storage
layer" to "fine-tunes, re-indexes, evaluates and rolls back its own embedding model".

## Claim (v2, after the sweep of 2026-10-26)

We build a longitudinal benchmark in which an LLM agent maintains the EmbeddingGemma 2 encoder
of its own multimodal memory. On it we measure three things: whether agent-gated updates beat
frozen and fixed-schedule encoders on hidden probes at equal compute, how far the agent's
validation score departs from the hidden score, and how repeated updates in one modality move
retrieval in the other. Positioning and evidence: notes/positioning.md. The v1 draft is
notes/proposal-v1.tex.

## Terms (one name per thing)

| Term | Meaning |
| --- | --- |
| compute layer | the LLM |
| memory layer | the context window |
| storage layer | every external store, with its vector index |
| encoder | the embedding model that indexes the storage layer (EmbeddingGemma 2) |
| item | one stored unit: a chat turn, a passage, an image |
| session | one step of the stream, in which new items arrive |
| probe | a hidden question whose answer lies in items of sessions 1..t |
| validation set | the questions the agent builds itself to score its encoder |
| re-index | recompute the vectors of stored items under a new encoder checkpoint |
| fault | an injected event: domain or modality shift, corrupted checkpoint, half-finished re-index, contradicting items |
| coherent | committed updates rarely lower the probe score, validation score correlates with probe score, agent recovers from each fault |

## Decisions in the draft (Halil to confirm)

1. Encoder is EmbeddingGemma 2 (google/embeddinggemma-2, released 2026-10-06, 740M
   parameters, text + image + video + audio, 768-d). EmbeddingGemma 1 (308M) is text only,
   so the multimodality argument needs version 2.
2. Scope is one multimodal stream built from Mem-Gallery (dialogue text and images). The separate
   LongMemEval text track was dropped in v2. A grep agent over the dialogue text covers the
   text-search counter-trend. Audio and video are left out.
3. "Self-healing" is written as repair after injected faults, so that it is measurable.
4. The agent LLM is not named. Open choice between an API agent and an open model served on VALAR.
5. Both authors carry the Koç Computer Engineering affiliation, without an equal-contribution mark.
6. Corresponding author is Halil İbrahim Kanpak, and the email is still a placeholder (EMAIL@ku.edu.tr).
