#!/bin/bash
#SBATCH --job-name=ten-bb5-v09-v06-uniform-4n
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=104
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:8
#SBATCH --mem-per-gpu=220G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-bigbase5-v09_4node_v06_ablation_uniform_query_sampling-%j.log
#SBATCH --error=slurm-bigbase5-v09_4node_v06_ablation_uniform_query_sampling-%j.log

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

CONFIG="configs/bigbase5/v09_4node_v06_ablation_uniform_query_sampling_materialized.yaml"
WEIGHT_DECAY="1e-2"
TABLE_CACHE="data/table_cache/bigbase5-v06-no-geolink-lithology.joblib"
TEXT_CACHE="modality_catalog/cache/bigbase5-v05-no-prefix/embeddinggemma-2.npz"
CATEGORY_CACHE="modality_catalog/cache/bigbase5-v05-no-prefix/embeddinggemma-2-categories.npz"
ROW_CACHE="modality_catalog/cache/bigbase5-v06-no-geolink-lithology/embeddinggemma-2-row-metadata.npz"
WORKSHOP_PARQUETS=(
    "data/parquet/swot_workshop_bathymetry_AI_ready.parquet"
    "data/parquet/swot_workshop_low_pass_topography_AI_ready.parquet"
    "data/parquet/swot_workshop_gravity_anomaly_AI_ready.parquet"
    "data/parquet/swot_workshop_band_pass_gravity_AI_ready.parquet"
    "data/parquet/swot_workshop_vertical_gravity_gradient_AI_ready.parquet"
    "data/parquet/swot_workshop_band_pass_vertical_gravity_gradient_AI_ready.parquet"
    "data/parquet/swot_workshop_east_vertical_deflection_AI_ready.parquet"
    "data/parquet/swot_workshop_north_vertical_deflection_AI_ready.parquet"
)

if [[ ! -f "${CONFIG}" ]]; then
    echo "Missing config: ${CONFIG}" >&2
    exit 1
fi
for PARQUET in "${WORKSHOP_PARQUETS[@]}"; do
    if [[ ! -f "${PARQUET}" ]]; then
        echo "Missing SWOT workshop Parquet: ${PARQUET}" >&2
        echo "Prepare the public release before submitting this job." >&2
        exit 1
    fi
done
for REQUIRED_CACHE in "${TABLE_CACHE}" "${TEXT_CACHE}" "${CATEGORY_CACHE}" "${ROW_CACHE}"; do
    if [[ ! -f "${REQUIRED_CACHE}" ]]; then
        echo "Missing shared V06 cache for V09 ablation: ${REQUIRED_CACHE}" >&2
        echo "Build the caches on a high-memory compute node with:" >&2
        echo "  uv run python scripts/prepare_training_data.py --config configs/bigbase5/v09_4node_v06_ablation_uniform_query_sampling_materialized.yaml --device cuda --offline" >&2
        exit 1
    fi
done

echo "Job ID:             ${SLURM_JOB_ID}"
echo "Allocated nodes:    ${SLURM_JOB_NODELIST}"
echo "Node count:         ${SLURM_NNODES}"
echo "Start time:         $(date)"
echo "Working directory:  $(pwd)"
echo "Config:             ${CONFIG}"
echo "Experiment:         V09 ablation of V06; adaptive query sampling disabled; uniform modality query sampling"
echo "Query weight alpha: 0 (dataset-size weighting disabled)"
echo "Compile mode:       default"
echo "Table arrays:       shared mmap (no full rank-local copies)"
echo "Spatial indexes:    one exact float64 set per node"
echo "Global batch:       256"
world_size=$((SLURM_NNODES * 8))
echo "DDP world size:     ${world_size}"
echo "Batch per GPU:      $((256 / world_size))"
echo "Weight decay:       ${WEIGHT_DECAY}"
echo "Memory per node:    1760G requested (220G per GPU)"
echo "Target dropout:     45% for every modality"
echo "Workshop data:      training soundings plus seven released feature grids"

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
