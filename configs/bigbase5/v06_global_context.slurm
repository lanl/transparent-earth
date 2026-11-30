#!/bin/bash
#SBATCH --job-name=ten-global-context-2n
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=104
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:8
#SBATCH --mem-per-gpu=220G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-global-context-2node-%j.log
#SBATCH --error=slurm-global-context-2node-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
exec bash configs/bigbase5/v06_2node.slurm configs/bigbase5/v06_global_context.yaml
