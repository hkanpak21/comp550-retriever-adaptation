| id | original (verbatim) | class or rule | proposed rewrite (LaTeX) | words before -> after |
| --- | --- | --- | --- | --- |
| related-work.tex:10 | SELF-INDEX \citep{LLK+26} lets an LLM diagnose retrieval failures and revise document index keys under validation, and EvolveMem \citep{LYX+26} tunes the retrieval configuration of an agent memory and reverts changes that regress. | Rule 5 (exceeds 30 words; two distinct claims), unnatural English (`lets an LLM diagnose`) | SELF-INDEX \citep{LLK+26} diagnoses retrieval failures and revises document index keys under validation. EvolveMem \citep{LYX+26} tunes retrieval configurations and reverts regressing changes. | 32 -> 21 |
| intro.tex:10 | Results on it bear on whether an agent can maintain the components it depends on without human tuning, and on whether its own validation can be trusted to gate such changes \citep{PAE+26}. | flourish / vague importance claim (`bear on whether`, `trusted`), unnatural English (vague pronoun `Results on it`) | The setting tests whether an agent can maintain its components without human tuning and whether internal validation reliably gates updates \citep{PAE+26}. | 28 -> 20 |
| intro.tex:5 | On specialized corpora, frozen dense encoders group documents by topic rather than by the facts that decide relevance, and lexical search \citep{RZ09} matches or beats them (Section~\ref{sec:evaluation}). | bench talk (`beats`), elegant variation (`dense encoders` vs fixed term `encoder`), wordiness | On specialized corpora, frozen encoders group documents by topic rather than relevance, and lexical search \citep{RZ09} matches or outperforms them (Section~\ref{sec:evaluation}). | 26 -> 21 |
| related-work.tex:15 | None of the models these agents train serves as the retriever of the agent. | states gap outright (violates pattern ending on what prior work keeps fixed), elegant variation (`retriever` vs fixed term `encoder`), unnatural English (`these agents train ... of the agent`) | In both systems, the agent's own encoder remains fixed. | 14 -> 9 |
| related-work.tex:5 | CREAM \citep{SKK+26} updates a retriever on a streaming corpus with soft memory buffers, and Query Drift Compensation \citep{GWTW25} keeps an updated encoder compatible with vectors indexed earlier, which avoids re-indexing. | Rule 5 (at 30-word limit), elegant variation (`retriever` and `encoder` in one sentence), clause stacking (`which avoids re-indexing`) | CREAM \citep{SKK+26} updates an encoder on a streaming corpus with soft memory buffers, and Query Drift Compensation \citep{GWTW25} preserves vector compatibility to avoid re-indexing. | 30 -> 24 |
| related-work.tex:11 | Both leave the encoder as it was. | bench talk / unnatural English (`leave the encoder as it was`) | Both keep the encoder frozen. | 7 -> 5 |
| intro.tex:13 | Like the pager of virtual memory, it reorganizes storage while the agent computes. | flourish (metaphor / figure of speech; Rule 1 and Rule 12) | Pager reorganizes memory representations while the agent computes. | 12 -> 8 |
| abstract:2 | We build Pager, an agent that diagnoses retrieval failures and adapts its own encoder under a compute budget, and a benchmark that scores it. | bench talk (`build`, `scores it`), unnatural English (coordination) | We introduce Pager, an agent that diagnoses retrieval failures and adapts its own encoder under a compute budget, and a benchmark to evaluate it. | 24 -> 23 |
| abstract:3 | Pager chooses each intervention and commits an update only when its self-generated validation set improves. | unnatural English / category error (`validation set improves`) | Pager selects each intervention and commits an update only when its self-generated validation score improves. | 15 -> 15 |
| intro.tex:6 | In multimodal agent memory, the modality gap places query embeddings closer to stored dialogue text than to the images that answer them \citep{KJL+26,HLS+26}. | personification (`modality gap places`) | In multimodal agent memory, the modality gap leaves query embeddings closer to stored dialogue text than to the images that answer them \citep{KJL+26,HLS+26}. | 22 -> 22 |
| related-work.tex:4 | GPL \citep{WTRG22} and Promptagator \citep{DZM+23} train a dense retriever on queries that a language model writes for unlabeled documents. | elegant variation / fixed term rule (`dense retriever` vs fixed term `encoder`) | GPL \citep{WTRG22} and Promptagator \citep{DZM+23} train an encoder on queries that a language model writes for unlabeled documents. | 18 -> 18 |
| related-work.tex:6 | MURR \citep{YTL+25} updates a retriever over a document stream with regularized replay. | elegant variation / fixed term rule (`retriever` vs fixed term `encoder`) | MURR \citep{YTL+25} updates an encoder over a document stream with regularized replay. | 12 -> 12 |
| related-work.tex:3 | \paragraph{Retriever Adaptation without Labels.} | elegant variation / fixed term rule (`Retriever` vs fixed term `Encoder`) | \paragraph{Encoder Adaptation without Labels.} | 4 -> 4 |
| intro.tex:15 | We test two hypotheses on specialized text and on multimodal conversational memory. | withheld list (`two hypotheses` announces a count held back for the next sentence) | We evaluate both hypotheses across specialized text and multimodal conversational memory. | 12 -> 11 |
| abstract:1 | Long-horizon LLM agents keep memory in external vector stores but search them with frozen pre-trained encoders, which degrade under domain shift and the modality gap. | Rule 1 / Rule 2 (`pre-trained encoders` is redundant with `frozen`; fixed term is `encoder`) | Long-horizon LLM agents keep memory in external vector stores but search them with frozen encoders, which degrade under domain shift and the modality gap. | 24 -> 23 |
| intro.tex:4 | The agent searches this storage through an embedding model (the \emph{encoder}), which agent memory systems keep frozen \citep{PWL+23,XLM+25}. | unnatural English (clumsy repetition of `agent`) | The agent searches this storage through an embedding model (the \emph{encoder}), which existing systems keep frozen \citep{PWL+23,XLM+25}. | 18 -> 17 |
| related-work.tex:20 | Extending a shared backbone to new modalities can degrade its text retrieval, and Omni-Embed-Mini \citep{KKM+26} freezes its text weights to avoid this. | Rule 1 / pointing-back pronoun (`to avoid this`) | Extending a shared backbone to new modalities can degrade text retrieval, and Omni-Embed-Mini \citep{KKM+26} freezes text weights to prevent degradation. | 21 -> 20 |

### Kept Unchanged
- [title]
- [abstract:4]
- [intro.tex:1]
- [intro.tex:3]
- [intro.tex:8]
- [intro.tex:9]
- [intro.tex:12]
- [intro.tex:14]
- [intro.tex:16]
- [related-work.tex:1]
- [related-work.tex:7]
- [related-work.tex:9]
- [related-work.tex:13]
- [related-work.tex:14]
- [related-work.tex:17]
- [related-work.tex:18]
- [related-work.tex:19]
- [related-work.tex:22]
- [related-work.tex:23]

### Remaining Machine-Written Patterns
1. The related-work subsection ends on an isolated single-sentence paragraph (\paragraph{Self-Validation \& Agent Reward Hacking.}) that reports an empirical statistic without stating what prior systems keep fixed.
2. In intro.tex:15, "specialized text" and "multimodal conversational memory" still fail to explicitly introduce the paper's fixed track labels ("Track 1" and "Track 2").
3. The phrase "self-generated validation set" (abstract:3, intro.tex:14) diverges from the fixed term "development set" used in abstract:4, though it accurately describes the runtime generator.
