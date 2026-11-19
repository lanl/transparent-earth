"""Compare single-target V01 and BigBase5 V05 on identical configured test rows.

Run with uv run --no-sync python -m plotting.compare_single_modality_v01.
All inference uses recorded query metadata and training context only.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import yaml

from train import load_config
from modality_catalog import load_configured_row_metadata
from table_cache import configured_table_cache_path, load_table_cache
from plotting.analyze_bigbase5_modality_attention import load_predictor, build_regular_context
from evaluations.evaluate_bigbase2_benchmarks import configured_target_context_exclusions, file_fingerprint
from inference_runtime import decode_values
from spatial_index_service import launch_configured_node_local_service, SOCKET_ENV, AUTHKEY_ENV, READY_ENV

TARGETS = {'bht': 'bht_temperature', 'stress_azi': 'stress_azi',
           'bathymetry': 'swot_workshop_bathymetry', 'force_lithology': 'force_lithology'}
ROOT = Path('runs/single_modality/v01')
BASE = Path('runs/bigbase5/v05_4node')


def tables_for(path):
    config = load_config(path)
    metadata = load_configured_row_metadata(config['model'], config['data']['modalities'], config_path=path)
    return load_table_cache(configured_table_cache_path(config, config_path=path), config, metadata)


def prepare_queries(output, maximum):
    provenance = {}
    for stem, name in TARGETS.items():
        table = next(t for t in tables_for(ROOT / stem / 'config.yaml') if t.name == name)
        rows = table.rows_for_split('test', 'block')
        if not len(rows):
            raise ValueError(f'{name} has no test split')
        pool = len(rows)
        if len(rows) > maximum:
            rows = np.sort(np.random.default_rng(42).choice(rows, maximum, replace=False))
        assert not np.intersect1d(rows, table.rows_for_split('train', 'block')).size
        assert not np.intersect1d(rows, table.rows_for_split('val', 'block')).size
        frame = pd.DataFrame(dict(row_id=rows, lat=table.lat[rows], lon=table.lon[rows],
                                  depth=table.depth[rows], observed=table.values[rows]))
        frame.to_parquet(output / f'{stem}_queries.parquet', index=False)
        provenance[stem] = dict(modality=name, test_pool_rows=pool, evaluated_rows=len(rows),
                                source=str(table.spec.path), sampling_seed=42)
    return provenance


def worker(args):
    _, predictor = load_predictor(args)
    exclusions = configured_target_context_exclusions(load_config(args.config))
    for stem in args.targets:
        table = predictor._table(TARGETS[stem])
        frame = pd.read_parquet(args.output / f'{stem}_queries.parquet')
        rows = frame.row_id.to_numpy(np.int64)
        # Prove the multimodal and single-target cache use the same rows/splits.
        assert np.isin(rows, table.rows_for_split('test', 'block')).all()
        for column, actual in [('lat', table.lat[rows]), ('lon', table.lon[rows]),
                               ('depth', table.depth[rows])]:
            np.testing.assert_array_equal(frame[column].to_numpy(), actual)
        np.testing.assert_array_equal(frame.observed.astype(str).to_numpy(), np.asarray(table.values[rows]).astype(str))
        frame = frame.iloc[args.worker::args.workers].copy()
        predictions = []
        for start in range(0, len(frame), args.batch_size):
            batch = frame.iloc[start:start + args.batch_size]
            built = build_regular_context(predictor, table, batch, exclusions.get(table.name, []))
            with torch.inference_mode():
                pmf = predictor._predict_pmf_built_batch(table.name, table, built, True)
            pmf = np.asarray(pmf, dtype=np.float32)
            if not np.isfinite(pmf).all():
                raise ValueError(f'Nonfinite probabilities: {args.label} {stem}')
            predictions.extend(decode_values(table, pmf))
            print(args.label, stem, min(start + args.batch_size, len(frame)), '/', len(frame), flush=True)
        frame['prediction'] = predictions
        frame.to_parquet(args.output / f'{args.label}_{stem}_{args.worker}.parquet', index=False)


def stage(args, label, run, targets):
    config = load_config(run / 'config.yaml')
    config['data']['target_context_points'] = 64
    config['data']['context_points_per_modality'] = 16 if label == 'multimodal' else 0
    path = args.output / f'{label}_{targets[0]}_inference.yaml'
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    environment = {key: os.environ.get(key) for key in (SOCKET_ENV, AUTHKEY_ENV, READY_ENV)}
    service = None
    processes, streams = [], []
    try:
        service = launch_configured_node_local_service(config, path, local_rank=0,
                         context_specs_override=(('block', ('train',)),))
        if service is not None:
            service.wait_ready(config['data']['spatial_index']['startup_timeout_seconds'])
        devices = args.devices.split(',')
        for index, device in enumerate(devices):
            stream = (args.output / f'{label}_{targets[0]}_gpu{index}.log').open('w')
            streams.append(stream)
            command = [sys.executable, '-u', '-m', 'plotting.compare_single_modality_v01',
                       '--worker', str(index), '--workers', str(len(devices)), '--device', f'cuda:{device}',
                       '--config', str(path), '--run-dir', str(run), '--label', label,
                       '--output', str(args.output), '--batch-size', str(args.batch_size), '--targets', *targets]
            processes.append(subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT))
        statuses = [p.wait() for p in processes]
        if any(statuses):
            raise RuntimeError(f'{label} {targets} failed: {statuses}; inspect GPU logs')
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
        for p in processes:
            p.wait()
        for stream in streams:
            stream.close()
        if service is not None:
            service.close()
        for key, value in environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def summarize(args, provenance):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    devices = args.devices.split(',')
    results = []
    titles = ['Bottom-hole temperature', 'SHmax azimuth', 'Bathymetry', 'FORCE lithology']
    metrics = ['MAE (°C) ↓', 'Periodic MAE (degrees) ↓', 'MAE (m) ↓', 'Accuracy (%) ↑']
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for (stem, _), title, metric, ax in zip(TARGETS.items(), titles, metrics, axes.flat, strict=True):
        values = []
        reference = pd.read_parquet(args.output / f'{stem}_queries.parquet').sort_values('row_id')
        for label in ('single', 'multimodal'):
            frame = pd.concat([pd.read_parquet(args.output / f'{label}_{stem}_{i}.parquet')
                               for i in range(len(devices))]).sort_values('row_id')
            assert not frame.row_id.duplicated().any()
            np.testing.assert_array_equal(frame.row_id, reference.row_id)
            if stem == 'force_lithology':
                value = float((frame.prediction.astype(str) == frame.observed.astype(str)).mean() * 100)
            else:
                error = np.abs(frame.prediction.astype(float).to_numpy() - frame.observed.astype(float).to_numpy())
                if stem == 'stress_azi':
                    error %= 180
                    error = np.minimum(error, 180 - error)
                value = float(error.mean())
            values.append(value)
            results.append(dict(target=stem, model=label, metric=metric, value=value, count=len(frame)))
        bars = ax.bar(['Single modality V01', 'BigBase5 V05'], values, color=['#6488b4', '#dd9450'], width=.6)
        ax.bar_label(bars, fmt='%.3f', padding=4)
        ax.set(title=f'{title}\n{len(reference):,} identical test observations', ylabel=metric,
               ylim=(0, max(values) * 1.2))
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Single-modality models vs BigBase5 V05', fontsize=19, fontweight='bold')
    fig.text(.5, .015, f'Saved spatial test splits · training context only · up to {args.max_query_rows:,} rows per target (seed 42)\n'
             '64 target context points; V05 also uses up to 16 per other modality. Recorded query metadata retained.\n'
             'Single-target models have greater target-specific training exposure. These are internal test splits, not external benchmarks.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .09, 1, .96), h_pad=2)
    fig.savefig(args.output / 'single_modality_v01_vs_bigbase5_v05_test.png', dpi=220, bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame(results).to_csv(args.output / 'metrics.csv', index=False)
    document = dict(protocol=dict(split='configured block test', context_splits=['train'],
                    target_context=64, other_context_multimodal=16, maximum_query_rows=args.max_query_rows),
                    queries=provenance, results=results,
                    inference_configs={p.name: file_fingerprint(p) for p in args.output.glob('*_inference.yaml')},
                    query_files={stem: file_fingerprint(args.output / f'{stem}_queries.parquet') for stem in TARGETS},
                    checkpoints={**{stem: file_fingerprint(ROOT / stem / 'best.pt') for stem in TARGETS},
                                 'bigbase5_v05': file_fingerprint(BASE / 'best.pt')})
    (args.output / 'metrics.json').write_text(json.dumps(document, indent=2) + '\n')
    print('Evaluation and comparison plot completed successfully.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('plots/single_modality/v01_vs_bigbase5_v05'))
    parser.add_argument('--devices', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--max-query-rows', type=int, default=100_000)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--worker', type=int)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--label')
    parser.add_argument('--targets', nargs='+', choices=TARGETS)
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker is not None:
        worker(args)
        return
    if args.plot_only:
        provenance = json.loads((args.output / 'queries.json').read_text())
    else:
        provenance = prepare_queries(args.output, args.max_query_rows)
        (args.output / 'queries.json').write_text(json.dumps(provenance, indent=2) + '\n')
        for stem in TARGETS:
            print('Starting single modality:', stem, flush=True)
            stage(args, 'single', ROOT / stem, [stem])
        print('Starting BigBase5 V05', flush=True)
        stage(args, 'multimodal', BASE, list(TARGETS))
    summarize(args, provenance)


if __name__ == '__main__':
    main()
