#!/bin/bash
#SBATCH --job-name=ten-single-v01-force_lithology
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=104
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:8
#SBATCH --mem-per-gpu=220G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-single-v01-force_lithology-%j.log
#SBATCH --error=slurm-single-v01-force_lithology-%j.log

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

CONFIG="configs/single_modality/v01/force_lithology_materialized.yaml"
WEIGHT_DECAY="1e-2"
TABLE_CACHE="data/table_cache/single-modality-v01-force_lithology.joblib"
TEXT_CACHE="modality_catalog/cache/bigbase5-v05-no-prefix/embeddinggemma-2.npz"
CATEGORY_CACHE="modality_catalog/cache/bigbase5-v05-no-prefix/embeddinggemma-2-categories.npz"
ROW_CACHE="modality_catalog/cache/single-modality-v01-force_lithology/embeddinggemma-2-row-metadata.npz"
SOURCE_PARQUETS=("data/benchmarks/bigbase2/force_lithology_trainval.parquet")

if [[ ! -f "${CONFIG}" ]]; then
    echo "Missing config: ${CONFIG}" >&2
    exit 1
fi
for PARQUET in "${SOURCE_PARQUETS[@]}"; do
    if [[ ! -f "${PARQUET}" ]]; then
        echo "Missing target Parquet: ${PARQUET}" >&2
        echo "Prepare the source Parquet before submitting this job." >&2
        exit 1
    fi
done
for REQUIRED_CACHE in "${TABLE_CACHE}" "${TEXT_CACHE}" "${CATEGORY_CACHE}" "${ROW_CACHE}"; do
    if [[ ! -f "${REQUIRED_CACHE}" ]]; then
        echo "Missing single-modality cache: ${REQUIRED_CACHE}" >&2
        echo "Build the caches on a high-memory compute node with:" >&2
        echo "  bash scripts/prepare_single_modality_v01.sh force_lithology" >&2
        exit 1
    fi
done

echo "Job ID:             ${SLURM_JOB_ID}"
echo "Allocated nodes:    ${SLURM_JOB_NODELIST}"
echo "Node count:         ${SLURM_NNODES}"
echo "Start time:         $(date)"
echo "Working directory:  $(pwd)"
echo "Config:             ${CONFIG}"
echo "Compile mode:       default"
echo "Table arrays:       shared mmap (no full rank-local copies)"
echo "Spatial indexes:    one exact float64 set per node"
echo "Global batch:       256"
world_size=$((SLURM_NNODES * 8))
echo "DDP world size:     ${world_size}"
echo "Batch per GPU:      $((256 / world_size))"
echo "Weight decay:       ${WEIGHT_DECAY}"
echo "Memory per node:    1760G requested (220G per GPU)"
echo "Target dropout:     45% for the single target"
echo "Target modality:    force_lithology; same-modality context only"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

WORK_DIR="${SLURM_SUBMIT_DIR}"
MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | sed -n '1p')"
MASTER_PORT=29500
export MASTER_ADDR MASTER_PORT CONFIG WORK_DIR

echo "Rendezvous:         ${MASTER_ADDR}:${MASTER_PORT}"

# Start one torchrun controller per node; local rank zero also launches that
# node's shared spatial-index service before dataset construction.
srun \
    --nodes="${SLURM_NNODES}" \
    --ntasks="${SLURM_NNODES}" \
    --ntasks-per-node=1 \
    --kill-on-bad-exit=1 \
    /usr/bin/bash -lc '
        set -euo pipefail

        cd "${WORK_DIR}"

        JOB_TMP="/tmp/ten-${USER}/${SLURM_JOB_ID}"
        CACHE_ROOT="${JOB_TMP}/compiler-cache"
        mkdir -p \
            "${CACHE_ROOT}/triton" \
            "${CACHE_ROOT}/torchinductor" \
            "${CACHE_ROOT}/cuda" \
            "${JOB_TMP}"
        export TRITON_CACHE_DIR="${CACHE_ROOT}/triton"
        export TORCHINDUCTOR_CACHE_DIR="${CACHE_ROOT}/torchinductor"
        export CUDA_CACHE_PATH="${CACHE_ROOT}/cuda"
        export TMPDIR="${JOB_TMP}"

        echo "Node ${SLURM_NODEID}/${SLURM_NNODES}: $(hostname)"
        echo "Visible GPUs: ${CUDA_VISIBLE_DEVICES:-unknown}"
        nvidia-smi

        uv run --no-sync python -m torch.distributed.run \
            --nnodes="${SLURM_NNODES}" \
            --nproc-per-node=8 \
            --node-rank="${SLURM_NODEID}" \
            --master-addr="${MASTER_ADDR}" \
            --master-port="${MASTER_PORT}" \
            train.py \
            --config "${CONFIG}"
    '

echo "Finished successfully at: $(date)"
