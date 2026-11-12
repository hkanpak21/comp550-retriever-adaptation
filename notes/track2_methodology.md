# Methodology: Track 2 Multimodal Conversational Memory Adaptation (Mem-Gallery)

This document formalizes the problem setting, latent representation geometry, contrastive adaptation objectives, batching dynamics, evaluation metrics, and experimental protocol for **Track 2 (Multimodal Conversational Memory Retrieval)** in project **Pager**.

---

## 1. Problem Formulation

Let a long-horizon multimodal conversational agent accumulate episodic memory across multiple dialogue sessions. We define the episodic memory pool $M$ as a heterogeneous corpus comprising $N$ discrete searchable memory units:

$$M = \{ u_1, u_2, \dots, u_N \}$$

Each memory unit $u_i = \langle m_i, c_i, s_i, t_i \rangle$ is characterized by:
1. **Modality** $m_i \in \{ \text{text}, \text{image} \}$.
2. **Content** $c_i$:
   - For $m_i = \text{text}$: an utterance exchange $c_i = \langle \text{user}, \text{assistant} \rangle$ representing a single dialogue round.
   - For $m_i = \text{image}$: an image asset $c_i \in \mathbb{R}^{H \times W \times 3}$ accompanied by an optional ground-truth caption.
3. **Scenario Context** $s_i \in \mathcal{S}$ (identifying the conversational domain, e.g., *AI Robotics*, *Botany*, *Art & Culture*).
4. **Temporal Stamp** $t_i$ (session index and chronological date).

### 1.1 The Multimodal Retrieval Task
Given an evaluation query $q = \langle c_q, m_q, s_q \rangle$ (where query content $c_q$ may be text-only, or multimodal containing a probe image and accompanying text), the objective is to retrieve the target evidence unit $u^* \in M$ that contains the information necessary to resolve the query:

$$u^* = \arg\max_{u \in M} \text{Score}(q, u)$$

Under **Approach 1 (Full In-Domain Memory Store)**, the retrieval pool spans all 20 scenarios simultaneously:
- **Total searchable units**: $|M| = 4{,}965$ units (3,962 text rounds + 1,003 stored images).
- **Probes**: A held-out evaluation set $\mathcal{Q}_{\text{single}}$ containing 579 unambiguous single-target queries ($|\text{clue}| = 1$), alongside the full multi-clue suite $\mathcal{Q}_{\text{all}}$ of 1,711 queries.

---

## 2. Representation Geometry & The Modality Gap

We map all queries $q$ and memory units $u$ into a unified, metric latent space $\mathbb{R}^d$ ($d=768$) using a dual-encoder $f_\theta$:

$$\mathbf{z}_q = \frac{f_\theta(q)}{\|f_\theta(q)\|_2}, \quad \mathbf{z}_u = \frac{f_\theta(u)}{\|f_\theta(u)\|_2}$$

Retrieval scoring is defined via the inner product (cosine similarity on the unit hypersphere $\mathbb{S}^{d-1}$):

$$\text{sim}(q, u) = \mathbf{z}_q^\top \mathbf{z}_u = \cos \angle(\mathbf{z}_q, \mathbf{z}_u)$$

### 2.1 The Cross-Modal Modality Gap
In multimodal foundation models (such as frozen `EmbeddingGemma 2`), representations of different modalities inevitably suffer from the **Modality Gap**:
1. **Geometric Separation**: Text embeddings $\mathcal{Z}_{\text{text}}$ and image embeddings $\mathcal{Z}_{\text{img}}$ concentrate in distinct, mutually orthogonal cones on $\mathbb{S}^{d-1}$, separated by a non-zero displacement vector:
   $$\mathbf{\delta}_{\text{gap}} = \mathbb{E}_{u \in M_{\text{img}}} [\mathbf{z}_u] - \mathbb{E}_{u \in M_{\text{text}}} [\mathbf{z}_u] \neq \mathbf{0}$$
2. **Retrieval Degradation**: Because intra-modal similarity systematically dominates cross-modal similarity:
   $$\text{sim}(q_{\text{text}}, u_{\text{text}}) \gg \text{sim}(q_{\text{text}}, u_{\text{img}})$$
   Text-to-image queries (e.g. Visual Search `VS`) suffer high false-positive rates when competing in a mixed memory store against dialogue text units.
3. **Adaptation Target**: The primary objective of parameter adaptation in Track 2 is to align the manifold cones, minimizing $\|\mathbf{\delta}_{\text{gap}}\|$ while preserving fine-grained discriminative power.

---

## 3. Contrastive Fine-Tuning Objective (InfoNCE)

To adapt the frozen encoder $f_\theta$ without full parameter degradation, we parameterize low-rank adapters (LoRA) $\Delta \theta$ on the multi-head attention projection layers ($W_q, W_k, W_v, W_o$) and train under a symmetric **InfoNCE** (Information Noise-Contrastive Estimation) objective.

### 3.1 Symmetric InfoNCE Loss
For a mini-batch of $B$ query-target pairs $\{ (q_i, d_i^+) \}_{i=1}^B$, the query-to-document contrastive loss is formulated as:

$$\mathcal{L}_{q \to d} = - \frac{1}{B} \sum_{i=1}^B \log \frac{\exp(\mathbf{z}_{q_i}^\top \mathbf{z}_{d_i^+} / \tau)}{\sum_{j=1}^B \exp(\mathbf{z}_{q_i}^\top \mathbf{z}_{d_j^+} / \tau) + \sum_{k=1}^K \exp(\mathbf{z}_{q_i}^\top \mathbf{z}_{m_k} / \tau)}$$

where:
- $\tau > 0$ is a scalar temperature parameter (default $\tau = 0.05$) sharpening the prediction distribution.
- $\{ \mathbf{z}_{d_j^+} \}_{j \neq i}$ are the in-batch negative representations.
- $\{ \mathbf{z}_{m_k} \}_{k=1}^K$ are optional external negative representations stored in a decoupled memory queue.

To ensure bidirectional consistency between the query tower and memory tower, we minimize the symmetric objective:

$$\mathcal{L}_{\text{sym}} = \frac{1}{2} \left( \mathcal{L}_{q \to d} + \mathcal{L}_{d \to q} \right)$$

---

## 4. Batch Dynamics & Negative Sampling Strategies

In contrastive representation learning, InfoNCE bounds the mutual information between query and relevant document:

$$I(q; d^+) \ge \log(N_{\text{neg}} + 1) - \mathcal{L}_{\text{InfoNCE}}$$

Hence, maximizing the cardinality of negatives $N_{\text{neg}}$ is mathematically essential to avoid representation collapse and establish fine discriminative boundaries.

### 4.1 Physical High-Capacity Batching on 48GB VRAM
Prior literature often constrains batch sizes to $B \in [16, 32]$ due to GPU memory limitations. By deploying on **NVIDIA L40S (48GB)** or **A40 (48GB)** nodes on VALAR:
- Model weights: 740M parameters loaded in `bfloat16` ($\approx 1.5$ GB VRAM).
- LoRA adapters: Rank $r=16$, $\alpha=32$ across attention projections ($< 1\%$ trainable parameters).
- **Physical Batch Capacity**: Permits training with physical batch sizes of **$B = 96$ to $128$ pairs** per step entirely within GPU memory, generating $95$ to $127$ active negatives per forward pass.

### 4.2 Decoupled MoCo-Style Negative Embedding Queue
For scaling to $N_{\text{neg}} \ge 1{,}024$ without proportional activation memory consumption, we implement a FIFO (First-In, First-Out) circular memory buffer:
1. Normalized document embeddings from preceding mini-batches are enqueued into a detached tensor $\mathbf{M}_{\text{queue}} \in \mathbb{R}^{K \times d}$ ($K = 1{,}024$).
2. During each forward pass, the negative denominator includes both in-batch negatives and queue negatives.
3. Oldest entries are progressively overwritten. Because LoRA weight updates per step are localized ($\Delta \theta$ is smooth), representations in the queue remain valid proxies for the negative distribution.

### 4.3 In-Domain Hard Negative Mining
A naïve cross-entropy loss over a random pool permits the model to exploit coarse topic separation (e.g., distinguishing a robotics query from a baking image is trivial). To force fine-grained reasoning:
- Batches are sampled to include distractors from the **same scenario** $s_i$.
- Same-session and same-speaker text rounds force the encoder to ground on semantic subtleties rather than domain vocabulary artifacts.

---

## 5. Evaluation Protocol & Metrics

Retrieval effectiveness is measured over the complete memory corpus ($|M| = 4{,}965$) without scenario pre-filtering:

1. **Hit@K (Top-K Accuracy)**:
   $$\text{Hit@}K = \frac{1}{|\mathcal{Q}|} \sum_{q \in \mathcal{Q}} \mathbb{I}(\text{rank}(u_q^*) \le K)$$
   Computed for $K \in \{1, 5, 10, 20\}$.

2. **Mean Reciprocal Rank (MRR)**:
   $$\text{MRR} = \frac{1}{|\mathcal{Q}|} \sum_{q \in \mathcal{Q}} \frac{1}{\text{rank}(u_q^*)}$$

### 5.1 Subtask Taxonomy Breakdown
Results are disaggregated across:
- **VS (Visual Search)**: Text query targeting stored image asset ($m_q = \text{text}, m_{u^*} = \text{image}$). Directly measures cross-modal alignment across the modality gap.
- **FR (Factual Retrieval)**: Single-hop factual questions targeting specific dialogue rounds ($m_q = \text{text}, m_{u^*} = \text{text}$).
- **MR (Memory Recall)**: Multi-utterance conceptual recall.
- **TR (Temporal Reasoning)**: Time-anchored queries requiring date/session ordering.
- **CD (Cross-Dialogue Reasoning)**: Inquiries spanning multiple distinct dialogue sessions.
- **TTL (Targeted Visual Question)**: Multimodal queries containing an input probe image ($m_q = \text{multimodal}$).

---

## 6. VALAR Cluster Infrastructure & Remote Execution

### 6.1 Slurm Configuration
- **Partition**: `ai` (strictly enforced).
- **GPU Resource**: 1x NVIDIA Ampere A40 (48GB) or Lovelace L40S (48GB).
- **GRES**: `#SBATCH -p ai --gres=gpu:1 --exclude=ai[01-14]` (excluding 16GB T4s and 32GB V100s to guarantee 48GB VRAM allocation).
- **CPUs & Memory**: 8 cores, 32GB host RAM.

### 6.2 Compute Node Storage Lifecycle
To prevent BeeGFS network contention and observe cluster I/O best practices:
1. **Pre-caching**: Model weights (`google/embeddinggemma-2`) pre-downloaded on the login node into `~/projects/pager/models/embeddinggemma-2`.
2. **Staging**: Input corpus and images staged to high-speed NVMe scratch `/scratch/$USER/$SLURM_JOB_ID/`.
3. **Execution**: Vector indexing and scoring execute against NVMe scratch storage (+60 GB/s throughput).
4. **Persist & Purge**: Resulting JSON metrics and embedding arrays are copied to `~/projects/pager/results/`, followed by complete scratch removal.

