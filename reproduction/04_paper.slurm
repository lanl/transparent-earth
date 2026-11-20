#!/bin/bash
#SBATCH --job-name=te-paper-results
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=104
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:8
#SBATCH --mem-per-gpu=220G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-paper-results-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH="$PWD" CARTOPY_DATA_DIR="$PWD/data/cartopy"
export UV_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
uv run --no-sync python paper_scripts/run_full_test.py --devices 0,1,2,3,4,5,6,7 "$@"
