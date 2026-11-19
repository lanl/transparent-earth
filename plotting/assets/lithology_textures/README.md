# Lithology texture tiles

Eleven illustrative rock textures generated with the built-in image_gen tool.
The exact per-class prompts and generation filenames are in prompts.json.
These are visual class encodings, not measured images of the wells, and their grain size is not a depth scale.

The PNG files live here so no generation is needed to replot. Both true and predicted tracks use the same tile per class.

Render the cached base-V06 test predictions with:

```bash
uv run python -m plotting.plot_force_lithology_test --stage plot --style texture
```

Outputs have `_textures.png` suffixes in `plots/force_lithology/bigbase5_v06_test_context_32_8/`. The color plots remain unchanged. Blank intervals retain the existing maximum-sample-support rule; depths and class assignments come from the cached predictions.

## Five-track 16:9 overview

Compute and persist native FORCE class probabilities, then render all 20 wells:

```bash
CUDA_VISIBLE_DEVICES=6,7 uv run python -m plotting.cache_force_lithology_probabilities --plot
```

The inference step uses two GPUs, the base V06 checkpoint, the original 100k queries,
and 32+8 train+validation context. It checks that native top-1 predictions reproduce
the original cache. Completed chunks are resumable; complete caches have input and
output SHA256 checks. It stores the full class-probability matrix, top-3 membership,
and probability of the observed class in the plot folder's `class_probabilities/`.

After the probability cache exists, replot without inference:

```bash
uv run python -m plotting.plot_force_lithology_test --stage plot --style texture --five-tracks
```

This writes `force_test_true_vs_prediction_all_wells_5tracks_textures.png` at 5760×3240
pixels. The five tracks are truth, prediction, top-1 error, top-3 error, and true-class
probability (0–1). White gaps retain the original sample-coverage rules. Probability
is a horizontal filled track, not a color encoding. `per_well_probability_metrics.csv`
provides top-1/top-3 accuracy and average true-class probability per mapped well.
