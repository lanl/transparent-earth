#!/usr/bin/env bash
# Print final job IDs joined by colons for the evaluation job's dependency.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD" UV_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
prep_ids=${1:-}
prep_ids=${prep_ids%%;*}
if [[ $# != 1 || ! $prep_ids =~ ^[0-9]+(:[0-9]+)*$ ]]; then
    echo "Usage: $0 PREPARATION_JOB_IDS" >&2
    exit 2
fi
final_jobs=()
for launcher in configs/bigbase5/v06_2node.slurm \
                configs/bigbase5/v06_force_cv/*.slurm \
                configs/single_modality/v01/*.slurm \
                configs/multimodal_single_target/bigbase5_v06/*.slurm \
                configs/bigbase5/v06_global_context.slurm \
                configs/bigbase5/v10*.slurm; do
    dependency="afterok:$prep_ids"
    for segment in 1 2 3 4; do
        job=$(sbatch --parsable --nodes=2 --kill-on-invalid-dep=yes \
                     --dependency="$dependency" "$launcher")
        job_id=${job%%;*}
        echo "$launcher allocation $segment: $job_id" >&2
        dependency="afterok:$prep_ids,afterany:$job_id"
    done
    final_jobs+=("$job_id")
done
(IFS=:; echo "${final_jobs[*]}")
