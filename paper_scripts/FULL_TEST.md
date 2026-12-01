# Full-test paper evaluation

From the repository root, with the V06 and single-modality checkpoints, the
five FORCE fold checkpoints, the global-context checkpoint, and prepared data available, run

```bash
uv run python paper_scripts/run_full_test.py
```

The runner calls the existing paper entry points in sequence. Each entry point
validates its inference cache, computes missing results, and renders its normal
PNG, PDF where already supported, or LaTeX output. It can also be run individually.
Use `--only lithology_figure` (or another folder name) to select outputs.
Use `--devices 0,1,2,3,4,5,6,7` to choose GPUs.

African heat-flow results use the same [122 retained queries](../other_models/heat_flow/cohort/retained.csv) for every model. The [exclusion audit](../other_models/heat_flow/cohort/excluded_matches.csv) records each matching train/validation measurement. The AFQ reference is computed offline from [reproducible predictions](../other_models/heat_flow/README.md).

Progress and individual logs are in `plots/paper_full_test/`. The runner continues
independent outputs after a failure and reports a nonzero final exit status.

| Output | Full evaluation cohort |
|---|---|
| Benchmark table | All eligible queries, including 5,466,518 filtered GEBCO points. FORCE remains pooled five-fold evaluation of 1,357,973 observations. |
| SI checkpoint comparison | Six non-FORCE benchmarks for five checkpoints. Checkpoint 1 uses full GEBCO, and checkpoints 2–5 use the same 100,000 GEBCO queries. All five use the complete cohorts for the other benchmarks. Run `uv run python paper_scripts/checkpoint_comparison/make_table.py` to write `checkpoint_comparison.tex` beside the script. The SI preamble needs `booktabs` and `tabularx`. |
| Bathymetry figure | Full GEBCO benchmark and all eight ablations, full seamounts and deeps, and full single-modality comparisons. Regional maps and attention retain their existing grids. |
| Lithology figure | Full 259,183-observation original competition test cohort for profiles and the single-modality bar. The full-model benchmark bar remains five-fold CV. |
| Modality scores | Every configured test observation, with the existing external-cohort fallbacks and FORCE CV substitution. `--samples 0` means no cap and is the default. |
| Calibration histogram | Same full-test probability caches as modality scores, using the existing nonperiodic, non-raster selection and nonrandomized PIT definition. |
| Geothermal figure and ablations | Already use complete benchmark cohorts. Existing validated caches are reused. |
| Context comparison | Paired draws of up to 10,000 test observations per modality (seed 42). The histogram shows 100 × (global − local) / global, for per-modality mean CRPS and circular CRPS for angles. The classification panel shows local minus global top-1 accuracy in percentage points. Positive values favor local context. Zero divides the bins. Exact ties and undefined ratios are excluded from bars and counted in the figure. The CSV includes all 210 modalities. |
| Data inventory | All configured source tables, grouped by source. |
| Stress figure | Already uses all observations meeting its geographic, measurement-type, and quality criteria. The 24-location metadata experiment remains a separate selected case study. |

Full-test inference caches have `full_test` in their directory names, separate
from previous sampled caches. Cache identities include the query set or sampling
policy, model, configuration, and relevant implementation. The large modality
score evaluations save probability chunks and per-query scores/CDF values. They
resume after interruptions without repeating completed, valid chunks. Calibration
reuses these predictions rather than running another inference pass.

Existing user-authored captions are preserved. Their references to sampled
cohorts must be reviewed separately before copying regenerated outputs into the
paper. Metrics and machine-readable counts describe the full evaluation cohorts.
