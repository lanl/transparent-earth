"""Build the SI table of six benchmark scores for the five FORCE-fold checkpoints.

Run from the repository root with uv run python paper_scripts/checkpoint_comparison/make_table.py.
Use --cached-only to require existing evaluations or --devices to select GPUs on a cache miss.
"""
import argparse
import json
import os
import sys
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from paper_scripts.benchmark_comparison.make_table import DEFAULT_EVALUATION, PRECISION, evaluate_if_needed
from other_models.heat_flow import cohort
from plotting import evaluate_force_v06_cross_validation as cv

BENCHMARKS = {
    'bottom_hole_temperature': ('Bottom-hole temperature', r'MAE ($^\circ$C)', 30_241),
    'geothermal_gradient_colombia': ('Geothermal gradient', r'MAE ($^\circ$C/km)', 863),
    'vertical_heat_flux': ('Vertical heat flux', r'RMSE (mW/m$^2$)', cohort.count()),
    'gebco': ('Filtered GEBCO', 'P60 error (m)', 100_000),
    'seamounts': ('Seamount summits', 'P60 error (m)', 9_292),
    'deeps': ('Ocean deeps', 'P60 error (m)', 1_112),
}

REFERENCE_SCORES = {
    'bottom_hole_temperature': 6.4,
    'geothermal_gradient_colombia': 2.68,
    'vertical_heat_flux': cohort.reference_rmse(),
    'gebco': 79,
    'seamounts': 90,
    'deeps': 208,
}


def cached_fold_scores(fold):
    """Score the signed prediction shards directly, without reading rounded plot labels."""
    folder = cv.OUT / f'fold{fold:02d}'
    shards = json.loads((folder / 'gebco_shard00.json').read_text())['shards']
    signature = cv.signature(fold, shards)
    scores = {}
    for key, (_, _, count) in BENCHMARKS.items():
        frames = []
        for i in range(shards):
            path = folder / f'{key}_shard{i:02d}.npz'
            if not cv.valid(path, signature, legacy_heat=True):
                raise ValueError(f'Missing or stale predictions in {path}')
            with np.load(path) as data:
                if key == 'vertical_heat_flux':
                    frames.append(pd.DataFrame({k: data[k] for k in ('query_index', 'latitude', 'longitude', 'depth', 'truth', 'model_prediction')}))
                    continue
                if not np.array_equal(data['query_index'], np.arange(i, count, shards)):
                    raise ValueError(f'Unexpected test queries in {path}')
                frames.append(pd.DataFrame({k: data[k] for k in ('truth', 'model_prediction')}))
        frame = pd.concat(frames, ignore_index=True)
        if key == 'vertical_heat_flux':
            frame = frame.sort_values('query_index')
            np.testing.assert_array_equal(frame.query_index, np.arange(len(frame)))
            frame = cohort.select(frame)
        scores[key] = cv.metric(key, frame)
        if not np.isfinite(scores[key]):
            raise ValueError(f'Nonfinite {key} score in fold {fold}')
    return scores


def render(models):
    lines = [
        r'\begin{table}[htbp]', r'\centering', r'\small',
        r'\caption{TE performance on six benchmarks across the five checkpoints trained for FORCE well cross-validation. '
        r'Checkpoint 1 is the main-text model. For filtered GEBCO, checkpoint 1 uses all 5,466,518 observations '
        r'and checkpoints 2--5 use the same 100,000-observation sample. '
        r'We report the mean and sample standard deviation of the five scores. '
        r'For vertical heat flux, we retrained the reference model using our data split and evaluated all models on the same held-out measurements. Lower values indicate better performance.}',
        r'\label{tab:checkpoint-comparison}', r'\setlength{\tabcolsep}{2pt}',
        r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}', r'\toprule',
        r' & \multicolumn{5}{c}{Checkpoint} & & \\', r'\cmidrule(lr){2-6}',
        r'Benchmark & 1 & 2 & 3 & 4 & 5 & Mean $\pm$ SD & Reference \\', r'\midrule',
    ]
    for key, (label, metric, _) in BENCHMARKS.items():
        values = [scores[key] for scores in models]
        places = PRECISION[key]
        reference = REFERENCE_SCORES[key]
        checkpoints = []
        for value in values:
            score = f'{value:.{places}f}'
            checkpoints.append(rf'\textbf{{{score}}}' if float(score) < reference else score)
        fields = [rf'\shortstack[l]{{{label}\\{metric}}}', *checkpoints,
                  rf'{mean(values):.{places}f} $\pm$ {stdev(values):.{places}f}',
                  f'{reference:.{places}f}']
        lines.append(' & '.join(fields) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular*}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def checkpoint_scores(fold, *, devices, cached_only, batch_size=16):
    if fold != 1:
        try:
            return cached_fold_scores(fold)
        except (OSError, KeyError, ValueError, EOFError) as err:
            print(f'Checking alternative evaluation cache for checkpoint {fold}: {err}', flush=True)
    full = fold == 1
    evaluation = DEFAULT_EVALUATION if full else cv.OUT / f'fold{fold:02d}' / 'benchmark_evaluation_100k'
    options = SimpleNamespace(run_dir=cv.run_dir(fold), evaluation_dir=evaluation, force=False,
                              cached_only=cached_only, devices=devices, batch_size=batch_size)
    return evaluate_if_needed(options, full_test=full)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cached-only', action='store_true')
    parser.add_argument('--devices', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('checkpoint_comparison.tex'))
    args = parser.parse_args()
    output = args.output.resolve()
    os.chdir(ROOT)
    models = [checkpoint_scores(fold, devices=args.devices, cached_only=args.cached_only,
                               batch_size=args.batch_size) for fold in range(1, 6)]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(models))
    print(output)


if __name__ == '__main__':
    main()
