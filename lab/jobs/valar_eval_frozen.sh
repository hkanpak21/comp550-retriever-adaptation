#!/bin/bash
#SBATCH --job-name=pager_frozen_eval
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/logs/%x_%j.out
#SBATCH --error=/home/%u/logs/%x_%j.err

set -e

echo "=== VALAR SLURM JOB ${SLURM_JOB_ID} STARTING ==="
echo "Host node: $(hostname)"
echo "Assigned GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo 'N/A')"
echo "Start time: $(date)"

# 1. Environment Activation
source /home/${USER}/projects/pager/.venv/bin/activate
echo "Using Python: $(which python)"

# Enforce offline mode on compute nodes
export HF_HOME="/scratch/${USER}/.cache/huggingface"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 2. NVMe Scratch Staging (+60GB/s)
SCRATCH_DIR="/scratch/${USER}/${SLURM_JOB_ID}"
mkdir -p "${SCRATCH_DIR}/output"
mkdir -p "/home/${USER}/logs"
mkdir -p "/home/${USER}/projects/pager/results/frozen_eval"

echo "Staging packaged dataset to NVMe scratch: ${SCRATCH_DIR}"
cp -rL /home/${USER}/projects/pager/data/mem_gallery "${SCRATCH_DIR}/"

# 3. Execute Frozen Baseline Evaluation
echo "Running frozen EmbeddingGemma 2 retrieval evaluation..."
cd /home/${USER}/projects/pager

python lab/jobs/memgallery_frozen_eval.py \
    --model_name_or_path /home/${USER}/projects/pager/models/embeddinggemma-2 \
    --data_dir "${SCRATCH_DIR}/mem_gallery" \
    --output_dir "${SCRATCH_DIR}/output" \
    --device cuda \
    --batch_size 32 \
    --image_batch_size 8

# 4. Save Artifacts & Purge Scratch
echo "Persisting evaluation artifacts to persistent home storage..."
cp -r "${SCRATCH_DIR}/output/"* /home/${USER}/projects/pager/results/frozen_eval/

echo "Purging temporary scratch space..."
rm -rf "${SCRATCH_DIR}"

echo "=== JOB ${SLURM_JOB_ID} COMPLETED SUCCESSFULLY AT $(date) ==="
