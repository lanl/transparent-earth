#!/bin/bash
#SBATCH --job-name=te-paper-prepare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --mem-per-gpu=400G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-paper-prepare-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH="$PWD" UV_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
config=${1:?Pass a materialized training config}
uv run --no-sync python scripts/prepare_training_data.py --config "$config" --device cuda --offline
