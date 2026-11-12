# Track 2: Frozen EmbeddingGemma 2 Baseline Results on Mem-Gallery

**Topic Stem**: `memgallery-frozen`  
**Model**: `google/embeddinggemma-2` (740M total parameters, 768-D shared latent space)  
**Precision**: `bfloat16`  
**Execution Environment**: VALAR HPC Cluster (Node `ai02`, Tesla T4 GPU, Job ID `1992862`)  
**Evaluation Date**: 2026-11-12  
**Dataset**: Mem-Gallery (Approach 1: Full In-Domain Search Space)  

---

## 1. Executive Summary

We evaluated out-of-the-box, frozen `EmbeddingGemma 2` on the unified Mem-Gallery conversational memory store. 

The benchmark database holds **4,965 searchable units** (3,962 text dialogue rounds and 1,003 image assets) across 20 longitudinal user scenarios. The evaluation suite consists of **579 unambiguous single-target queries** ($|\text{clue}| = 1$).

### Key Empirical Finding: The Modality Gap Collapse
The results provide stark empirical verification of the **Cross-Modal Modality Gap**:
* **When the target memory is a text dialogue turn**: Frozen `EmbeddingGemma 2` achieves **0.4862 MRR** and **74.07% Hit@10**.
* **When the target memory is a stored image**: Performance drops precipitously to **0.0172 MRR** and **0.00% Hit@1** (only 4.48% Hit@10).

In a unified heterogeneous memory store, text-to-text cosine similarities systematically overpower text-to-image similarities, causing stored images to be completely buried by irrelevant text dialogue snippets.

---

## 2. Overall Benchmark Results

| Metric | Overall ($n=579$) | Target = Text ($n=378$) | Target = Image ($n=201$) | Modality Gap ($\Delta$) |
| :--- | :---: | :---: | :---: | :---: |
| **Hit@1** | **23.49%** | 35.98% | **0.00%** | $-35.98\%$ |
| **Hit@5** | **42.49%** | 64.55% | **1.00%** | $-63.55\%$ |
| **Hit@10** | **49.91%** | 74.07% | **4.48%** | $-69.59\%$ |
| **Hit@20** | **55.27%** | 79.37% | **9.95%** | $-69.42\%$ |
| **MRR** | **0.3234** | **0.4862** | **0.0172** | **$-0.4690$** |

*Note: In all metrics, the 3,962 text units and 1,003 image units compete directly for the Top-$K$ ranking positions.*

---

## 3. Breakdown by Subtask Reasoning Type (`point`)

The 579 single-target evaluation probes span 8 distinct memory capabilities:

| Subtask Code | Subtask Description | Target Modality | Probe Count ($n$) | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MR** | Multi-Entity Reasoning | Text | 99 | 53.54% | 83.84% | 89.90% | 93.94% | **0.6718** |
| **FR** | Factual Retrieval | Text | 118 | 38.98% | 72.88% | 84.75% | 92.37% | **0.5367** |
| **TR** | Temporal Reasoning | Text | 49 | 32.65% | 53.06% | 59.18% | 67.35% | **0.4196** |
| **CD** | Conflict Detection | Text | 39 | 28.21% | 53.85% | 61.54% | 66.67% | **0.3923** |
| **KR** | Knowledge Resolution | Text | 24 | 16.67% | 62.50% | 83.33% | 83.33% | **0.3664** |
| **VR** | Visual-Centric Reasoning | Mixed | 47 | 12.77% | 23.40% | 34.04% | 38.30% | **0.1850** |
| **TTL** | Test-Time Learning | Visual | 18 | 0.00% | 11.11% | 22.22% | 22.22% | **0.0674** |
| **VS** | Visual Search | Image | 185 | **0.00%** | **1.08%** | **3.78%** | **9.19%** | **0.0155** |

---

## 4. Breakdown by Query Input Modality

| Query Modality | Description | Count ($n$) | Hit@1 | Hit@5 | Hit@10 | MRR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Text-Only Query** | Standard text string | 512 | 26.56% | 46.29% | 53.71% | **0.3542** |
| **Multimodal Query** | Text + attached `question_image` | 67 | 0.00% | 13.43% | 20.90% | **0.0883** |

* Observations:
  * When queries contain an attached image at test time (e.g., *"Is the dog in this photo the same breed as Amy's pet?"*), the joint representation struggle increases, yielding 0.0% Hit@1 and only 0.0883 MRR under frozen weights.

---

## 5. Artifact & Manifest Record

* **Execution Script**: `lab/jobs/memgallery_frozen_eval.py`
* **Slurm Job Script**: `lab/jobs/valar_eval_frozen.sh`
* **Raw JSON Metrics**: [`lab/results/memgallery-frozen/results.json`](file:///Users/hamdi/Research/Other/COMP550/comp550-retriever-adaptation/lab/results/memgallery-frozen/results.json)
* **Cluster Embedding Arrays** (persisted on VALAR at `~/projects/pager/results/frozen_eval/`):
  * `corpus_embeddings.npy` (4,965 $\times$ 768 float32 array, 15.3 MB)
  * `query_embeddings.npy` (579 $\times$ 768 float32 array, 1.7 MB)

---

## 6. Scientific Implications for Pager

1. **Failure Diagnosis**:
   Out-of-the-box dual encoders fail when indexing multimodal memory stores not because the vision backbone cannot understand images, but because **cosine similarity distributions between modalities are severely uncalibrated**.
2. **Target for Pager's Autonomous Adaptation**:
   In Track 2, Pager's agent loop must:
   - Diagnose the 0.0% Hit@1 failure on visual queries.
   - Synthesize dialogue-conditioned visual query pairs (`synthesize_visual_pairs`).
   - Contrastively adapt the vision projection / attention layers (`fine_tune_contrastive.py`) under InfoNCE loss.
   - Prove that closing the visual gap (raising Visual Search MRR from 0.0155 toward 0.50+) does not catastrophically degrade Factual Retrieval text scores (measured via MMEB-V3 OmniSET drift).

