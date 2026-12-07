#!/bin/bash
#SBATCH --job-name=pager_t2
#SBATCH --partition=avg,ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --exclude=ai[01-14]
#SBATCH --time=06:00:00
#SBATCH --output=/home/%u/logs/%x_%j.out
#SBATCH --error=/home/%u/logs/%x_%j.err

set -euo pipefail

CONFIG_ARG="${1:-${PAGER_CONFIG:-../jobs/track2-memgallery-qwen4-35b.yaml}}"
CONFIG_TAG="$(basename "${CONFIG_ARG}" .yaml)"

mkdir -p "/home/${USER}/logs"
SCRATCH_DIR="/scratch/${USER}/${SLURM_JOB_ID}"
RUN_SCRATCH="${SCRATCH_DIR}/run_out"
DEST_DIR="/home/${USER}/projects/pager/results/${CONFIG_TAG}-${SLURM_JOB_ID}"
mkdir -p "${RUN_SCRATCH}"

save_and_cleanup() {
    if [[ -d "${RUN_SCRATCH}/run" ]]; then
        mkdir -p "${DEST_DIR}"
        cp -r "${RUN_SCRATCH}/run/"* "${DEST_DIR}/" 2>/dev/null || true
        echo "Saved run outputs to ${DEST_DIR}"
    fi
    rm -rf "${SCRATCH_DIR}"
}
trap save_and_cleanup EXIT

echo "=== Job ${SLURM_JOB_ID} starting on $(hostname) at $(date) ==="
nvidia-smi

set -a
source "/home/${USER}/projects/pager/.env.local"
set +a

export PAGER_BACKEND_MODE="real"
export PAGER_MAX_SYNTH_PAIRS="${PAGER_MAX_SYNTH_PAIRS:-50000}"
export PAGER_DECODER_TEXT_BATCH="${PAGER_DECODER_TEXT_BATCH:-32}"
export PAGER_DECODER_IMG_BATCH="${PAGER_DECODER_IMG_BATCH:-12}"
export PAGER_DECODER_MAX_TOKENS="${PAGER_DECODER_MAX_TOKENS:-48}"
export PAGER_ENCODER_MODEL="/home/${USER}/projects/pager/models/embeddinggemma-2"
export PAGER_DECODER_MODEL="/home/${USER}/projects/pager/models/qwen3-vl-8b-instruct"
export HF_HOME="${SCRATCH_DIR}/hf_cache"
export PYTHONUTF8=1
export LC_ALL=C.UTF-8
export PYTHONUNBUFFERED=1

echo "Staging Mem-Gallery dataset to ${SCRATCH_DIR}/data/mem_gallery..."
mkdir -p "${SCRATCH_DIR}/data"
rsync -aL "/home/${USER}/projects/pager/lab/data/mem_gallery/" "${SCRATCH_DIR}/data/mem_gallery/"

mkdir -p "${SCRATCH_DIR}/lab"
cp -r "/home/${USER}/projects/pager/lab/src" "${SCRATCH_DIR}/lab/src"
cp -r "/home/${USER}/projects/pager/lab/jobs" "${SCRATCH_DIR}/lab/jobs"
ln -sfn "${SCRATCH_DIR}/data" "${SCRATCH_DIR}/lab/data"

cd "${SCRATCH_DIR}/lab/src"
echo "=== Running Pager (config=${CONFIG_ARG}) ==="
/home/${USER}/projects/pager/.venv/bin/python -m pager \
    --config "${CONFIG_ARG}" \
    --run-dir "${RUN_SCRATCH}/run"

if [[ -f "${RUN_SCRATCH}/run/outcome.json" ]]; then
    echo "=== Scoring submitted checkpoint on heldout_single.jsonl ==="
    /home/${USER}/projects/pager/.venv/bin/python ../jobs/score_pager_submission.py \
        --run-dir "${RUN_SCRATCH}/run" \
        --data-dir "${SCRATCH_DIR}/data/mem_gallery"
fi

echo "=== Job finished at $(date) ==="
