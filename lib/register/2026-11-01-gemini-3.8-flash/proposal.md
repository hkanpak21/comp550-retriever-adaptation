| id | original (verbatim) | class or rule | proposed rewrite (LaTeX) | words before -> after |
| --- | --- | --- | --- | --- |
| [evaluation.tex:12] | We compare against (1) frozen EmbeddingGemma~2, (2) BM25 \citep{RZ09}, (3) GPL and CREAM on fixed schedules at equal compute, (4) V-Mem modality routing on Track~2, and (5) the final pilot pipeline (fusion and reranker), re-run without the agent. | Rule 5 | We compare against (1) frozen EmbeddingGemma~2, (2) BM25 \citep{RZ09}, (3) fixed-schedule GPL and CREAM at equal compute, (4) Track~2 V-Mem modality routing, and (5) the pilot pipeline without the agent. | 38 -> 29 |
| [evaluation.tex:22] | The agent gated its commits on these development questions, so the scores are optimistic. | bench talk (`so-conjunction`), Rule 2 | The agent gated its commits on the development set, making the scores optimistic. | 14 -> 13 |
| [intro.tex:5] | On specialized corpora, frozen dense encoders group documents by topic rather than by the facts that decide relevance, so lexical search \citep{RZ09} matches or beats them (Section~\ref{sec:evaluation}). | bench talk (`so-conjunction`), dramatic contrast, Rule 2 | On specialized corpora, frozen encoders group documents by topic rather than query relevance, and lexical search \citep{RZ09} matches them (Section~\ref{sec:evaluation}). | 26 -> 21 |
| [title] | Autonomous Retriever Adaptation: An Agentic Runtime for Compute-Bounded Representation Maintenance | Rule 6, elegant variation, coined term | Autonomous Encoder Adaptation under a Compute Budget | 11 -> 7 |
| [evaluation.tex:20] | In a pilot on Track~1, a Claude Code agent restricted to dense search raised development-set MRR from \PilotFrozenMrr for the frozen encoder to \PilotEncoderMrr, level with BM25 at \PilotBmMrr. % claim: pilot-encoder-updates-reach-bm25 | Rule 12, Rule 2, bench talk | In a pilot on Track~1, an agent restricted to encoder tuning raised development-set MRR from \PilotFrozenMrr for the frozen encoder to \PilotEncoderMrr, matching BM25 at \PilotBmMrr. % claim: pilot-encoder-updates-reach-bm25 | 28 -> 26 |
| [evaluation.tex:21] | Free to choose the architecture, it built a lexical--dense hybrid with a learned reranker and reached \PilotFreeMrr. % claim: pilot-free-architecture-passes-bm25 | personification, flourish | Without architectural constraints, the agent built a lexical--dense hybrid with a learned reranker and reached \PilotFreeMrr. % claim: pilot-free-architecture-passes-bm25 | 17 -> 16 |
| [work-plan.tex:12] | M4 & Track 2 runs \& ablations (else Track 1 only) & 12/27/26 \\ | defensive framing, Rule 12 | M4 & Track 2 runs \& ablations & 12/27/26 \\ | 10 -> 6 |
| [related-work.tex:16] | We know of no work in which an agent fine-tunes a shared text--image encoder such as EmbeddingGemma~2 \citep{Goo26}. | defensive framing, Rule 9 | No prior work evaluates an agent fine-tuning a shared text--image encoder such as EmbeddingGemma~2 \citep{Goo26}. | 18 -> 16 |
| [intro.tex:4] | The agent searches this storage through an embedding model (the \emph{encoder}), which current agents keep frozen and independent of the agent \citep{DHZ+25}. | elegant variation, Rule 2, restatement | The agent searches this storage through an encoder, which current systems keep frozen \citep{DHZ+25}. | 22 -> 14 |
| [method.tex:14] | Generation, training and encoding draw from one GPU-hour budget for the agent and the baselines alike, and we report the LLM tokens of the agent apart. | unnatural English, bench talk | Generation, training and encoding share one GPU-hour budget across the agent and baselines, and we report agent token counts separately. | 24 -> 20 |
| [intro.tex:9] | In a tool sandbox, the agent inspects unlabeled data, selects interventions, scores candidate checkpoints on a self-generated validation set, and commits or rolls back each update within a compute budget. | Rule 2 | In a sandbox, the agent inspects unlabeled data, selects interventions, scores candidate checkpoints on a self-generated validation set, and commits or rolls back each update within a compute budget. | 26 -> 25 |
| [method.tex:4] | In a tool sandbox, the agent inspects incoming data and selects among these interventions: | Rule 2 | In a sandbox, the agent inspects incoming data and selects among these interventions: | 14 -> 13 |
| [related-work.tex:3] | \paragraph{Unsupervised Retriever Adaptation.} | Rule 2 | \paragraph{Unsupervised Encoder Adaptation.} | 3 -> 3 |
| [related-work.tex:5] | NIE \citep{SO26} adapts a deployed retriever from the search traces of an agent. | Rule 2 | NIE \citep{SO26} adapts a deployed encoder from the search traces of an agent. | 12 -> 12 |
| [work-plan.tex:9] | M1 & Benchmark packaging \& held-out test setup & 11/08/26 \\ | Rule 2 | M1 & Benchmark packaging \& held-out set setup & 11/08/26 \\ | 7 -> 7 |
| [evaluation.tex:7] | \item \textbf{Track 1 (Specialized Legal Text):} 100,000 Turkish Supreme Court (\emph{Yarg\i tay}) decisions, with \TrackOneDevQuestions development and \TrackOneHeldoutQuestions held-out queries. | Rule 2 | \item \textbf{Track 1 (Specialized Legal Text):} 100,000 Turkish Supreme Court (\emph{Yarg\i tay}) decisions, with \TrackOneDevQuestions development-set and \TrackOneHeldoutQuestions held-out-set queries. | 17 -> 17 |
| [abstract:1] | Long-horizon LLM agents keep memory in external vector stores but search them with frozen pre-trained encoders, which degrade under domain shift and the modality gap. | Rule 2, Rule 1 | Long-horizon agents keep memory in external vector stores but search them with frozen encoders, which degrade under domain shift and the modality gap. | 22 -> 21 |
| [abstract:2] | We build a runtime and a benchmark in which an LLM agent diagnoses retrieval failures and adapts its own encoder under a compute budget. | Rule 2 | We build a runtime and a benchmark in which an agent diagnoses retrieval failures and adapts its own encoder under a compute budget. | 21 -> 20 |
| [abstract:3] | The agent chooses each intervention and commits an update only when its self-generated validation set improves. | unnatural English | The agent chooses each intervention and commits an update only when its validation score improves. | 17 -> 15 |
| [related-work.tex:6] | None of them diagnoses why retrieval fails or chooses among interventions. | drumbeat (`pronoun-stub`), dramatic contrast | These methods neither diagnose retrieval failures nor select interventions. | 11 -> 9 |
| [intro.tex:11] | At equal compute, the agent beats frozen encoders and fixed-schedule adaptation on held-out queries, and its validation decisions agree with the held-out changes they predict. | bench talk, Rule 2, clause stacking | At equal compute, the agent outperforms frozen encoders and fixed-schedule adaptation on the held-out set, and its validation decisions match held-out outcomes. | 24 -> 22 |
| [related-work.tex:12] | A recent survey names retrieval that adapts to the evolving memory store as open \citep{DHZ+25}. | unnatural English, Rule 2 | A recent survey identifies encoder adaptation for evolving memory stores as open \citep{DHZ+25}. | 16 -> 14 |
| [related-work.tex:11] | Pioneer Agent \citep{AWN+26} retrains a deployed model that does not retrieve. | dramatic contrast (`neg-tail`) | Pioneer Agent \citep{AWN+26} retrains deployed non-retrieval models. | 10 -> 7 |
| [related-work.tex:20] | We therefore measure whether the validation decisions of the agent agree with its held-out scores. | clause stacking | We therefore measure whether agent validation decisions agree with held-out scores. | 15 -> 11 |
| [evaluation.tex:16] | For every commit or rollback, we record whether the sign of the validation change of the agent matches the held-out change. | clause stacking | For every commit or rollback, we record whether the sign of the agent's validation change matches the held-out change. | 21 -> 20 |
| [intro.tex:10] | On specialized text and on multimodal conversational memory, we test two hypotheses. | withheld list | We test two hypotheses across specialized text and multimodal conversational memory. | 12 -> 11 |
| [method.tex:11] | \item \textbf{Hybrid Rank Fusion:} Fuses BM25 with dense ranks, optionally followed by a learned reranker. | Rule 7 | \item \textbf{Hybrid Rank Fusion:} Fusion of BM25 with dense ranks, optionally followed by a learned reranker. | 13 -> 13 |
| [method.tex:12] | \item \textbf{Gated Commit:} Keeps validated gains and reverts the rest. | Rule 7, bench talk | \item \textbf{Gated Commit:} Retention of validated gains and rollback of regressions. | 9 -> 9 |
| [related-work.tex:10] | Both keep the encoder frozen. | drumbeat (`pronoun-stub`) | Both methods keep encoders frozen. | 5 -> 5 |

### Kept Unchanged
- [abstract:4]
- [intro.tex:1]
- [intro.tex:3]
- [intro.tex:6]
- [intro.tex:8]
- [related-work.tex:1]
- [related-work.tex:4]
- [related-work.tex:8]
- [related-work.tex:9]
- [related-work.tex:14]
- [related-work.tex:15]
- [related-work.tex:18]
- [related-work.tex:19]
- [method.tex:1]
- [method.tex:3]
- [method.tex:6]
- [method.tex:7]
- [method.tex:8]
- [method.tex:9]
- [method.tex:10]
- [evaluation.tex:1]
- [evaluation.tex:4]
- [evaluation.tex:5]
- [evaluation.tex:8]
- [evaluation.tex:11]
- [evaluation.tex:14]
- [evaluation.tex:15]
- [evaluation.tex:17]
- [evaluation.tex:19]
- [work-plan.tex:1]
- [work-plan.tex:7]
- [work-plan.tex:10]
- [work-plan.tex:11]
- [work-plan.tex:13]
- [work-plan.tex:14]

### Recurring Patterns
1. Fixed-term drift: substituting "retriever" or "dense search" for encoder, "tool sandbox" for sandbox, "LLM agent" for agent, and "held-out test" or "development questions" for dataset splits.
2. Informal lab phrasing: using "so" as a conjunction alongside bench-talk verbs ("beats", "apart", "level with").
3. Workshop leakage and defensive framing: exposing implementation tools ("Claude Code agent"), contingency notes ("else Track 1 only"), and apologetic hedges ("We know of no work").
4. Anthropomorphism and dramatic contrast: assigning agency to experimental code ("Free to choose the architecture, it built...") and structuring claims around negative tails ("rather than", "None of them", "that does not retrieve").
5. Structural irregularities: exceeding the 30-word limit in baseline listings, non-parallel verb phrases across bullet items, and colon punctuation outside lists.
