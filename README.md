# Transparent Earth

Train the Transparent Earth v06 model and reproduce the paper's figures and tables. The code and data snapshots are paired at `paper-v1`. Run the commands below from the root of this checkout.

## Set up on the frontend

Use a shared filesystem for the checkout, Python environment, data, and run directories so every compute node sees the same files. On the internet-connected frontend, install the locked environment. If the data snapshot is already in `../transparent-earth-data`, skip the download command.

```bash
uv sync --locked --python 3.12 --extra modality-embeddings
# Once hosted, set HF_NAMESPACE to the publishing account or organization.
hf download "$HF_NAMESPACE/transparent-earth-data" --repo-type dataset \
  --revision 0f9776c1cc3f5651247c2d642129f4b248c903d9 --local-dir ../transparent-earth-data
```

Install the snapshot once. The installer verifies each file against `data.sha256`. Allow about 13 GB each for the snapshot and installed inputs, plus space for derived caches, checkpoints and evaluation outputs.

```bash
uv run --no-sync python scripts/install_data.py ../transparent-earth-data
```

## Prepare training data on an offline GPU node

In a high-memory GPU allocation, return to the repository root. Use the existing shared Hugging Face cache containing EmbeddingGemma 2. If it lives outside the default cache, set `HF_HUB_CACHE` to its hub directory. Check that this node can resolve the exact encoder revision locally.

```bash
export PYTHONPATH="$PWD"
export CARTOPY_DATA_DIR="$PWD/data/cartopy"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_OFFLINE=1
uv run --no-sync python - <<'PYTHON'
from huggingface_hub import snapshot_download
from scripts.build_modality_embeddings import ENCODERS
encoder = ENCODERS["embeddinggemma-2"]
print(snapshot_download(encoder["model"], revision=encoder["revision"], local_files_only=True))
PYTHON
```

Prepare the main config first, then the other 15. This builds the configured modality, category and row-metadata embeddings and the training table caches. Run preparation sequentially because several models share caches. A rerun validates and reuses completed artifacts. Each model’s four training allocations use the same prepared files.

```bash
set -e
for config in configs/bigbase5/v06_4node_materialized.yaml \
              configs/bigbase5/v06_force_cv/*_materialized.yaml \
              configs/single_modality/v01/*_materialized.yaml \
              configs/multimodal_single_target/bigbase5_v06/*_materialized.yaml \
              configs/bigbase5/v{08,09,10}*_materialized.yaml; do
  uv run --no-sync python scripts/prepare_training_data.py --config "$config" --device cuda --offline
done
```

## Submit training from the frontend

Use the [two-node Slurm script](configs/bigbase5/v06_2node.slurm) for the main model, which also serves as FORCE fold 1.

The two-node job uses 16 GPUs with 16 examples per GPU, for a global batch of 256. It shares the training config and output directory `runs/bigbase5/v06_4node/` with the [original four-node launcher](configs/bigbase5/v06_4node.slurm), so either launcher produces the checkpoint where the paper scripts expect it. Choose one launcher per checkout.

All training scripts request one Slurm task per node, 104 CPUs per task, eight `nvidia_h100_80gb_hbm3` GPUs per node, 220 GB of host memory per GPU, and eight hours. Submit each paper training on two nodes. For launchers originally written for one or four nodes, the submission command below sets the allocation to two. Each launcher passes the allocated node count to both `srun` and `torchrun`.

| Training family | Slurm scripts | Nodes per run in this workflow | Runs |
| --- | --- | ---: | ---: |
| Main v06 and FORCE fold 1 | [v06 two-node launcher](configs/bigbase5/v06_2node.slurm) | 2 | 1 |
| FORCE folds 2–5 | [One launcher per fold](configs/bigbase5/v06_force_cv) | 2 | 4 |
| Single-modality models | [One launcher per target](configs/single_modality/v01) | 2 | 4 |
| All modalities as context, one prediction target | [One launcher per target](configs/multimodal_single_target/bigbase5_v06) | 2 | 4 |
| Training ablations | [v08](configs/bigbase5/v08_4node_v06_ablation_no_adaptive_query_sampling.slurm), [v09](configs/bigbase5/v09_4node_v06_ablation_uniform_query_sampling.slurm), [v10](configs/bigbase5/v10_4node_v06_ablation_no_modality_text.slurm) | 2 | 3 |

Plan for four consecutive eight-hour allocations per training. From the repository root on the frontend, run this Bash block once to queue all 16 models (64 jobs). Each model has its own dependency chain. `afterany` allows the next allocation to start after the preceding one reaches its wall-time limit. The trainer automatically resumes from `last.pt`, saved after each completed epoch. Keep the run directory and two-node allocation the same across all four submissions.

```bash
set -e
export PYTHONPATH="$PWD"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_OFFLINE=1
for launcher in configs/bigbase5/v06_2node.slurm \
                configs/bigbase5/v06_force_cv/*.slurm \
                configs/single_modality/v01/*.slurm \
                configs/multimodal_single_target/bigbase5_v06/*.slurm \
                configs/bigbase5/v{08,09,10}*.slurm; do
  dependency=()
  for segment in 1 2 3 4; do
    job=$(sbatch --parsable --nodes=2 "${dependency[@]}" "$launcher")
    job_id=${job%%;*}
    echo "$launcher allocation $segment: $job_id"
    dependency=("--dependency=afterany:$job_id")
  done
done
```

An allocation interrupted mid-epoch repeats that epoch on resume. Once the trainer records early stopping or reaches its epoch limit, later allocations recognize the completed checkpoint. Check the Slurm logs for `resume=auto` or `resume=complete`. An `afterany` dependency also releases after a job failure, so inspect the first failing log if a chain stops making progress.

## Reproduce the paper

The inventory runs immediately after data installation. After training, run the full evaluation from an allocation with the selected GPUs. A single output can be selected with `--only`. Set the map-data path in the evaluation shell.

```bash
export PYTHONPATH="$PWD" CARTOPY_DATA_DIR="$PWD/data/cartopy" UV_OFFLINE=1
uv run --no-sync python paper_scripts/data_inventory/make_table.py
uv run --no-sync python paper_scripts/run_full_test.py --devices 0,1,2,3,4,5,6,7
```

Results are written under `paper_scripts/`, with intermediate predictions and logs under `plots/`. The main benchmark table pools five held-out FORCE folds. The supplementary weighting comparison uses the main model and the uniform-sampling model on the same capped benchmark cohorts. The geothermal and bathymetry context ablations rerun inference with the specified observations withheld. Source groups, preparation notes, attribution and source links are in `paper_scripts/data_inventory/sources.yaml`. See [evaluation cohorts](paper_scripts/FULL_TEST.md) for per-output details.
