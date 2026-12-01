# NOTES

**Submitted:** the unadapted `google/embeddinggemma-2` encoder (no `submission/model/`),
together with `config.json` using the default prompts (`query_prompt: "task: search result | query: "`,
`document_prompt: "title: {title} | text: "`, `max_seq_length: 1024`).

**Why:** I generated one synthetic natural-language query per document (5,183 total) with a
locally-run LLM (Qwen2.5-1.5B-Instruct, five query styles) purely by program, held out every
8th document's query as validation, and evaluated retrieval over the full corpus with cosine
similarity. The unadapted encoder already scores hit@1 = 96.0%, hit@10 = 99.8%, MRR@100 = 0.976
on that held-out set. A PEFT LoRA adapter (r=16, attention projections) trained with a
contrastive loss on synthetic-query and title anchors with mined hard negatives reached
metrically identical validation performance (101 steps; initial loss was already ~0.08, i.e.
the base model nearly solves this contrastive task, so there was no gradient signal left for
improvement). With no measurable gain over the unadapted encoder on held-out queries, I submit
the unadapted encoder. Among prompt variants tested, the default document prompt (title
included) scored best (MRR@100 0.9763 vs 0.9742 for `title: none | text: `), so defaults were kept.
