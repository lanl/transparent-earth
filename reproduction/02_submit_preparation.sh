#!/usr/bin/env bash
# Print the ten preparation job IDs in Slurm dependency format.
set -euo pipefail
cd "$(dirname "$0")/.."

base=configs/bigbase5/v06_4node_materialized.yaml
job=$(sbatch --parsable reproduction/02_prepare.slurm "$base")
base_id=${job%%;*}
echo "$base: $base_id" >&2
jobs=("$base_id")

# The base job builds the shared embeddings. Each remaining job builds its own table.
for config in configs/bigbase5/v06_force_cv/*_materialized.yaml \
              configs/bigbase5/v10*_materialized.yaml \
              configs/single_modality/v01/*_materialized.yaml; do
    job=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="afterok:$base_id" \
                 reproduction/02_prepare.slurm "$config")
    job_id=${job%%;*}
    echo "$config: $job_id" >&2
    jobs+=("$job_id")
done
(IFS=:; echo "${jobs[*]}")
