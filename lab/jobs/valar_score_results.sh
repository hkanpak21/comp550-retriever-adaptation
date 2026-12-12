#!/bin/bash
#SBATCH --job-name=pager_score_all
#SBATCH --partition=avg,ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --exclude=ai[01-14]
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/logs/%x_%j.out
#SBATCH --error=/home/%u/logs/%x_%j.err

set -euo pipefail

mkdir -p "/home/${USER}/logs"
SCRATCH_DIR="/scratch/${USER}/${SLURM_JOB_ID}"
mkdir -p "${SCRATCH_DIR}/data"
rsync -aL "/home/${USER}/projects/pager/lab/data/mem_gallery/" "${SCRATCH_DIR}/data/mem_gallery/"

export PAGER_BACKEND_MODE="real"
export PAGER_ENCODER_MODEL="/home/${USER}/projects/pager/models/embeddinggemma-2"
export PYTHONUTF8=1
export LC_ALL=C.UTF-8
export PYTHONUNBUFFERED=1

cd "/home/${USER}/projects/pager/lab/src"

for RUN_DIR in "$@"; do
    echo "=== Scoring submitted checkpoint in ${RUN_DIR} ==="
    /home/${USER}/projects/pager/.venv/bin/python ../jobs/score_pager_submission.py \
        --run-dir "${RUN_DIR}" \
        --data-dir "${SCRATCH_DIR}/data/mem_gallery"

    for CKPT_DIR in "${RUN_DIR}/artifacts"/ckpt-*; do
        if [[ -d "${CKPT_DIR}" ]]; then
            CKPT_ID="$(basename "${CKPT_DIR}")"
            echo "=== Scoring ${RUN_DIR} [${CKPT_ID}] ==="
            /home/${USER}/projects/pager/.venv/bin/python ../jobs/score_pager_submission.py \
                --run-dir "${RUN_DIR}" \
                --data-dir "${SCRATCH_DIR}/data/mem_gallery" \
                --checkpoint "${CKPT_ID}" \
                --output-name "heldout_score_${CKPT_ID}.json"
        fi
    done
done

rm -rf "${SCRATCH_DIR}"
echo "=== Done at $(date) ==="
