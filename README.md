# Transparent Earth

[Demo](https://omalled.com/projects/apps/transparent-earth/) · [Paper](https://arxiv.org/abs/2612.08382) · [Data](https://huggingface.co/datasets/omalled/transparent-earth-data) · [Weights](https://huggingface.co/omalled/transparent-earth-weights)

Train the Transparent Earth v06 models and reproduce the paper’s figures and tables. Run the four commands below in Bash from the root of this checkout on the frontend. Use a shared filesystem for the checkout, Python environment, encoder cache, and run directories.

## Run everything

From the checkout root on the frontend, run:

```bash
./doitall
```

[doitall](doitall) uses the data and encoder settings described below. It completes frontend setup, queues GPU preparation, training and paper evaluation, prints the job IDs, and returns. Slurm runs the queued jobs in dependency order. To submit the stages individually, use the commands below.

## Four-step reproduction

```bash
set -e
./reproduction/01_frontend.sh
prep=$(./reproduction/02_submit_preparation.sh)
final_jobs=$(./reproduction/03_submit_training.sh "$prep")
sbatch --kill-on-invalid-dep=yes --dependency="afterok:$final_jobs" reproduction/04_paper.slurm
```

1. **Frontend setup.** [01_frontend.sh](reproduction/01_frontend.sh) installs the locked Python 3.12 environment, makes the pinned EmbeddingGemma 2 snapshot available in the shared Hugging Face cache, and verifies and installs the data for all runs. It uses the local dataset at `../transparent-earth-data`. Set `TE_DATA_DIR` for another location, or set `TE_DATA_REPO=namespace/transparent-earth-data` to download revision `0f9776c1cc3f5651247c2d642129f4b248c903d9` from Hugging Face. If the encoder is already set up, point `HF_HUB_CACHE` at that shared hub directory before running the commands. Allow about 13 GB each for the data snapshot and installed inputs, plus space for derived caches, checkpoints and evaluation outputs.
2. **Offline GPU preparation.** [Submit preparation](reproduction/02_submit_preparation.sh) queues ten [single-cache jobs](reproduction/02_prepare.slurm). Each requests one node, one task, 13 CPUs, one H100, 400 GB of host memory, and two hours. The main v06 job builds the table shared by six models and the shared embeddings. Once it succeeds, Slurm can schedule the four FORCE folds, the v10 ablation, and the four single-modality caches concurrently. Training depends on successful completion of all ten jobs. Each preparation job writes its own `slurm-paper-prepare-<jobid>.log`.
3. **Training.** [03_submit_training.sh](reproduction/03_submit_training.sh) queues four consecutive eight-hour allocations per model, all gated on successful preparation. The 15 models have independent chains, for 60 training allocations in total. Each allocation uses two nodes, eight H100s per node and a global batch of 256. Later allocations resume from the last completed epoch in `last.pt`. An `afterany` dependency permits continuation after a wall-time limit. The script prints each submission to stderr and returns the final 15 job IDs on stdout.
4. **Paper outputs.** [04_paper.slurm](reproduction/04_paper.slurm) runs the full paper evaluation on one eight-GPU node after the final training allocations succeed. It runs inference, validates reusable caches, and renders figures and tables under `paper_scripts/`. Per-output logs and status are in `plots/paper_full_test/`. After training, you can submit this script directly to resume evaluation. For example, `sbatch reproduction/04_paper.slurm --only geothermal_figure` runs just that figure.

The GPU jobs run offline. The evaluation launcher uses the cluster’s high-memory node request (104 CPUs, eight H100s and 220 GB of host memory per GPU). Training uses the same resources per node. The main checkpoint also serves as FORCE fold 1. Its run directory is `runs/bigbase5/v06_4node/`, including when launched on two nodes.

| Training family | Slurm scripts | Nodes per run in this workflow | Runs |
| --- | --- | ---: | ---: |
| Main v06 and FORCE fold 1 | [v06 two-node launcher](configs/bigbase5/v06_2node.slurm) | 2 | 1 |
| FORCE folds 2–5 | [One launcher per fold](configs/bigbase5/v06_force_cv) | 2 | 4 |
| Single-modality models | [One launcher per target](configs/single_modality/v01) | 2 | 4 |
| All modalities as context, one prediction target | [One launcher per target](configs/multimodal_single_target/bigbase5_v06) | 2 | 4 |
| Training ablations | [global context](configs/bigbase5/v06_global_context.slurm), [v10](configs/bigbase5/v10_4node_v06_ablation_no_modality_text.slurm) | 2 | 2 |

Stage 4 also writes the manuscript values to `paper_scripts/other_numbers/numbers.json` after the figures and tables. To regenerate just this report once their caches exist, run `sbatch reproduction/04_paper.slurm --only other_numbers`. Historical fixed-weight comparison fields have values when the v09 checkpoint is available and are `null` otherwise.

Results are written under `paper_scripts/`, with intermediate predictions and logs under `plots/`. The main benchmark table pools five held-out FORCE folds. The [context comparison](paper_scripts/context_comparison/make_figure.py) pairs the main v06 checkpoint with a v06 checkpoint trained and evaluated with 100% random global context. Both use the same adaptive query weighting. The main model uses its original 10% random-global probability per modality during training and local context at paper inference. The global model samples from the eligible context rows for each modality. To regenerate only the comparison after training, run `sbatch reproduction/04_paper.slurm --only context_comparison`. The geothermal and bathymetry context ablations rerun inference with the specified observations withheld. Source groups, preparation notes, attribution and source links are in `paper_scripts/data_inventory/sources.yaml`. See [evaluation cohorts](paper_scripts/FULL_TEST.md) for per-output details.

## License

The LANL O-number for Transparent Earth is **O5108**. The software is distributed under the [MIT License](LICENSE).
