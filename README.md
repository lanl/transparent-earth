# Transparent Earth

Train the Transparent Earth v06 model and reproduce the paper's figures and tables. The code and data snapshots are paired at `paper-v1`. Run the commands below from the root of this checkout.

## Install the environment and data

Use Python 3.12 and the committed uv lockfile. Preparation uses the pinned `google/embeddinggemma-2` encoder. Its Hugging Face revision is recorded in `scripts/build_modality_embeddings.py`. The first preparation needs access to that snapshot or a populated Hugging Face model cache.

```bash
uv sync --locked --python 3.12 --extra modality-embeddings
export PYTHONPATH="$PWD"
export CARTOPY_DATA_DIR="$PWD/data/cartopy"
uv run --no-sync python scripts/install_data.py ../transparent-earth-data
```

The data revision is `0f9776c1cc3f5651247c2d642129f4b248c903d9`. Once hosted, the equivalent download using the Hugging Face CLI is

```bash
hf download "$HF_NAMESPACE/transparent-earth-data" --repo-type dataset \
  --revision 0f9776c1cc3f5651247c2d642129f4b248c903d9 --local-dir ../transparent-earth-data
```

Set `HF_NAMESPACE` to the publishing account or organization. The installer checks each file against `data.sha256`. Allow about 13 GB each for the downloaded snapshot and installed inputs, plus space for training caches, checkpoints and evaluation outputs.

## Train

Use the [two-node Slurm script](configs/bigbase5/v06_2node.slurm) for the main v06 model. This checkpoint also serves as FORCE fold 1. From the repository root, prepare the data in a high-memory allocation with a GPU, then submit the training job. Add `--dry-run` to preview preparation or `--offline` if the encoder is already cached.

```bash
base=configs/bigbase5/v06_4node_materialized.yaml
uv run --no-sync python scripts/prepare_training_data.py --config "$base" --device cuda
sbatch configs/bigbase5/v06_2node.slurm
```

The two-node job uses 16 GPUs with 16 examples per GPU, for a global batch of 256. It shares the training config and output directory `runs/bigbase5/v06_4node/` with the [original four-node launcher](configs/bigbase5/v06_4node.slurm), so either launcher produces the checkpoint where the paper scripts expect it. Choose one launcher per checkout.

All training scripts request one Slurm task per node, 104 CPUs per task, eight `nvidia_h100_80gb_hbm3` GPUs per node, 220 GB of host memory per GPU, and eight hours. Submit each paper training on two nodes. For launchers originally written for one or four nodes, the submission command below sets the allocation to two. Each launcher passes the allocated node count to both `srun` and `torchrun`.

| Training family | Slurm scripts | Nodes per run in this workflow | Runs |
| --- | --- | ---: | ---: |
| Main v06 and FORCE fold 1 | [v06 two-node launcher](configs/bigbase5/v06_2node.slurm) | 2 | 1 |
| FORCE folds 2–5 | [One launcher per fold](configs/bigbase5/v06_force_cv) | 2 | 4 |
| Single-modality models | [One launcher per target](configs/single_modality/v01) | 2 | 4 |
| All modalities as context, one prediction target | [One launcher per target](configs/multimodal_single_target/bigbase5_v06) | 2 | 4 |
| Training ablations | [v08](configs/bigbase5/v08_4node_v06_ablation_no_adaptive_query_sampling.slurm), [v09](configs/bigbase5/v09_4node_v06_ablation_uniform_query_sampling.slurm), [v10](configs/bigbase5/v10_4node_v06_ablation_no_modality_text.slurm) | 2 | 3 |

To prepare and submit the other 15 runs, use Bash in the same environment. Preparation is sequential because multiple runs share caches.

```bash
set -e
for config in configs/bigbase5/v06_force_cv/*_materialized.yaml \
              configs/single_modality/v01/*_materialized.yaml \
              configs/multimodal_single_target/bigbase5_v06/*_materialized.yaml \
              configs/bigbase5/v{08,09,10}*_materialized.yaml; do
  uv run --no-sync python scripts/prepare_training_data.py --config "$config" --device cuda
  sbatch --nodes=2 "${config%_materialized.yaml}.slurm"
done
```

## Reproduce the paper

The inventory runs immediately after data installation. After training, run the full evaluation from an allocation with the selected GPUs. A single output can be selected with `--only`.

```bash
uv run --no-sync python paper_scripts/data_inventory/make_table.py
uv run --no-sync python paper_scripts/run_full_test.py --devices 0,1,2,3,4,5,6,7
```

Results are written under `paper_scripts/`, with intermediate predictions and logs under `plots/`. The main benchmark table pools five held-out FORCE folds. The supplementary weighting comparison uses the main model and the uniform-sampling model on the same capped benchmark cohorts. The geothermal and bathymetry context ablations rerun inference with the specified observations withheld. Source groups, preparation notes, attribution and source links are in `paper_scripts/data_inventory/sources.yaml`. See [evaluation cohorts](paper_scripts/FULL_TEST.md) for per-output details.
