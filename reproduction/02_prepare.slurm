#!/bin/bash
#SBATCH --job-name=te-paper-prepare
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=104
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:8
#SBATCH --mem-per-gpu=220G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-paper-prepare-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH="$PWD" UV_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Build the shared base caches first. Subsequent configs can reuse valid artifacts.
for config in configs/bigbase5/v06_4node_materialized.yaml \
              configs/bigbase5/v06_force_cv/*_materialized.yaml \
              configs/single_modality/v01/*_materialized.yaml \
              configs/multimodal_single_target/bigbase5_v06/*_materialized.yaml \
              configs/bigbase5/v{08,09,10}*_materialized.yaml; do
    uv run --no-sync python scripts/prepare_training_data.py --config "$config" --device cuda --offline
done
