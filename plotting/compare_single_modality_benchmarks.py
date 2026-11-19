"""Single V01 versus V05: figure benchmark queries, train+validation context."""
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
from plotting.compare_single_modality_v01 import ROOT, BASE, TARGETS, tables_for
from plotting.analyze_bigbase5_modality_attention import load_predictor, build_regular_context
from plotting.evaluate_bigbase5_benchmarks import select_us_test_rows
from evaluations.evaluate_bigbase2_benchmarks import (
    BENCHMARK_SPECS, load_benchmark_frame, configured_target_context_exclusions, file_fingerprint,
)
from evaluations.evaluate_bath2_paper import benchmark_frame
from inference_runtime import decode_values
from spatial_index_service import launch_configured_node_local_service, SOCKET_ENV, AUTHKEY_ENV, READY_ENV


def prepare(output):
    provenance = {}
    for stem in ('bht', 'stress_azi'):
        table = tables_for(ROOT / stem / 'config.yaml')[0]
        if stem == 'bht':
            spec = table.spec
            source = pd.read_parquet(spec.path, columns=list(dict.fromkeys(
                [spec.lat_col, spec.lon_col, spec.depth_col, spec.target_col, 'db_name'])))
            frame, provenance[stem] = select_us_test_rows(table, source)
            provenance[stem]['context_splits'] = ['train', 'val']
            frame = frame.rename(columns={'bottom_hole_temperature': 'observed'})
        else:
            rows = table.rows_for_split('test', 'block')
            frame = pd.DataFrame(dict(row_id=rows, lat=table.lat[rows], lon=table.lon[rows],
                                      depth=table.depth[rows], observed=table.values[rows]))
            provenance[stem] = dict(split='North America configured block test', rows=len(rows),
                                    source=str(table.spec.path), query_metadata='recorded')
        frame.to_parquet(output / f'{stem}_queries.parquet', index=False)
    frame = benchmark_frame('gebco', shard_index=0, shard_count=1, max_gebco_rows=100_000, sample_seed=42)
    frame = frame.rename(columns={'depth_m': 'depth', 'bathymetry_m': 'observed'})
    frame.to_parquet(output / 'bathymetry_queries.parquet', index=False)
    provenance['bathymetry'] = dict(source='data/benchmarks/bath2/paper1_gebco_test_ge4km.parquet',
                                   rows=len(frame), seed=42, metric='P60 absolute residual (m)',
                                   query_and_context_metadata='same fallback policy as figure')
    protocol_path = Path('configs/bigbase5/v05_benchmark_protocol.yaml')
    protocol = load_config(protocol_path)
    spec = next(s for s in BENCHMARK_SPECS if s.key == 'force_lithology')
    frame = load_benchmark_frame(spec, protocol, protocol_path, profile='complete', quick_rows=128,
                                 max_query_rows=100_000).rename(columns={spec.target: 'observed'})
    frame.to_parquet(output / 'force_lithology_queries.parquet', index=False)
    provenance['force_lithology'] = dict(source=protocol['benchmarks'][spec.key]['test_source'],
                                        rows=len(frame), sampling='same benchmark query-cap seed as figure')
    (output / 'queries.json').write_text(json.dumps(provenance, indent=2) + '\n')


def worker(args):
    args.context_splits = ('train', 'val')
    config, predictor = load_predictor(args)
    exclusions = configured_target_context_exclusions(config)
    for stem in args.targets:
        table = predictor._table(TARGETS[stem])
        frame = pd.read_parquet(args.output / f'{stem}_queries.parquet')
        frame['query_id'] = np.arange(len(frame))
        frame = frame.iloc[args.worker::args.workers].copy()
        if stem == 'stress_azi':
            rows = frame.row_id.to_numpy(np.int64)
            assert np.isin(rows, table.rows_for_split('test', 'block')).all()
            for col, values in [('lat', table.lat[rows]), ('lon', table.lon[rows]),
                                ('depth', table.depth[rows]), ('observed', table.values[rows])]:
                np.testing.assert_array_equal(frame[col], values)
        predictions = []
        for start in range(0, len(frame), args.batch_size):
            batch = frame.iloc[start:start + args.batch_size]
            if stem == 'stress_azi':
                built = build_regular_context(predictor, table, batch, exclusions.get(table.name, []))
                with torch.inference_mode():
                    pmf = predictor._predict_pmf_built_batch(table.name, table, built, True)
            else:
                result = predictor.predict_points(table.name, batch.lat.to_numpy(), batch.lon.to_numpy(),
                    batch.depth.to_numpy(), context_lookup_depths_m=batch.depth.to_numpy(),
                    context_modalities=[name for name in predictor.modalities
                                        if name not in exclusions.get(table.name, [])],
                    batch_size=args.batch_size, context_build_batch_size=args.batch_size,
                    context_query_workers=1, use_recorded_context_metadata=stem != 'bathymetry')
                pmf = result.probabilities
            pmf = np.asarray(pmf, dtype=np.float64)
            assert np.isfinite(pmf).all()
            predictions.extend(decode_values(table, pmf.astype(np.float32)
                                              if stem == 'stress_azi' else pmf))
            print(args.label, stem, min(start + args.batch_size, len(frame)), '/', len(frame), flush=True)
        frame['prediction'] = predictions
        frame.to_parquet(args.output / f'{args.label}_{stem}_{args.worker}.parquet', index=False)


def stage(args, label, run, targets, *, other_context=None, target_context=64):
    config = load_config(run / 'config.yaml')
    config['data']['target_context_points'] = target_context
    config['data']['context_points_per_modality'] = (
        (16 if label == 'multimodal' else 0) if other_context is None else other_context)
    path = args.output / f'{label}_{targets[0]}_inference.yaml'
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    env = {key: os.environ.get(key) for key in (SOCKET_ENV, AUTHKEY_ENV, READY_ENV)}
    service = None
    processes, streams = [], []
    try:
        service = launch_configured_node_local_service(config, path, local_rank=0,
                           context_specs_override=(('block', ('train', 'val')),))
        if service is not None:
            service.wait_ready(config['data']['spatial_index']['startup_timeout_seconds'])
        for i, device in enumerate(args.devices.split(',')):
            stream = (args.output / f'{label}_{targets[0]}_gpu{i}.log').open('w')
            streams.append(stream)
            processes.append(subprocess.Popen([sys.executable, '-u', '-m',
                'plotting.compare_single_modality_benchmarks', '--worker', str(i), '--workers',
                str(len(args.devices.split(','))), '--device', f'cuda:{device}', '--run-dir', str(run),
                '--config', str(path), '--label', label, '--output', str(args.output),
                '--batch-size', str(args.batch_size), '--targets', *targets], stdout=stream, stderr=subprocess.STDOUT))
        statuses = [p.wait() for p in processes]
        if any(statuses):
            raise RuntimeError(f'{label} {targets}: worker failure {statuses}')
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
        for p in processes:
            p.wait()
        for s in streams:
            s.close()
        if service is not None:
            service.close()
        for key, value in env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def summarize(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    results = []
    titles = ['Bottom-hole temperature — US test', 'SHmax — North America test',
              'Filtered GEBCO bathymetry (≥4 km)', 'Lithology — FORCE benchmark']
    metrics = ['MAE (°C) ↓', 'Periodic MAE (degrees) ↓', 'P60 absolute error (m) ↓', 'Accuracy (%) ↑']
    for stem, title, metric, ax in zip(TARGETS, titles, metrics, axes.flat, strict=True):
        query = pd.read_parquet(args.output / f'{stem}_queries.parquet')
        values = []
        for label in ('single', 'multimodal'):
            frame = pd.concat([pd.read_parquet(args.output / f'{label}_{stem}_{i}.parquet')
                               for i in range(len(args.devices.split(',')))]).sort_values('query_id')
            np.testing.assert_array_equal(frame.query_id, np.arange(len(query)))
            np.testing.assert_array_equal(frame.observed, query.observed)
            if stem == 'force_lithology':
                value = float((frame.prediction.astype(str) == frame.observed.astype(str)).mean() * 100)
            else:
                error = np.abs(frame.prediction.to_numpy(float) - frame.observed.to_numpy(float))
                assert np.isfinite(error).all()
                if stem == 'stress_azi':
                    error = np.minimum(error % 180, 180 - error % 180)
                value = float(np.percentile(error, 60) if stem == 'bathymetry' else error.mean())
            values.append(value)
            results.append(dict(target=stem, model=label, metric=metric, value=value, count=len(frame)))
        bars = ax.bar(['Single modality V01', 'BigBase5 V05'], values, color=['#6488b4', '#dd9450'], width=.6)
        ax.bar_label(bars, fmt='%.3f', padding=4)
        ax.set(title=f'{title}\n{len(query):,} identical queries', ylabel=metric, ylim=(0, max(values) * 1.2))
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Single-modality models vs BigBase5 V05', fontsize=19, fontweight='bold')
    fig.text(.5, .015, 'Train + validation context for both models · 64 target context points; V05 also uses up to 16 per other modality\n'
        'US BHT, GEBCO and FORCE: same queries and metrics as the eight-benchmark figure (100,000-row cap).\n'
        'SHmax: existing North America test rows. Single-target models have greater target-specific training exposure.',
        ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .09, 1, .96), h_pad=2)
    fig.savefig(args.output / 'single_modality_v01_vs_bigbase5_v05_benchmarks.png', dpi=220, bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame(results).to_csv(args.output / 'metrics.csv', index=False)
    provenance = json.loads((args.output / 'queries.json').read_text())
    provenance['bht']['context_splits'] = ['train', 'val']
    (args.output / 'queries.json').write_text(json.dumps(provenance, indent=2) + '\n')
    document = dict(context_splits=['train', 'val'], target_context=64, other_context_multimodal=16,
        queries=provenance, results=results,
        query_files={stem: file_fingerprint(args.output / f'{stem}_queries.parquet') for stem in TARGETS},
        inference_configs={p.name: file_fingerprint(p) for p in args.output.glob('*_inference.yaml')},
        checkpoints={**{stem: file_fingerprint(ROOT / stem / 'best.pt') for stem in TARGETS},
                     'bigbase5_v05': file_fingerprint(BASE / 'best.pt')})
    (args.output / 'metrics.json').write_text(json.dumps(document, indent=2) + '\n')
    print('Evaluation and comparison plot completed successfully.', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('plots/single_modality/v01_vs_bigbase5_v05_benchmarks'))
    p.add_argument('--devices', default='0,1,2,3,4,5,6,7')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--worker', type=int)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--config', type=Path)
    p.add_argument('--label')
    p.add_argument('--targets', nargs='+', choices=TARGETS)
    p.add_argument('--plot-only', action='store_true')
    p.add_argument('--start-at', choices=TARGETS, help='Resume after verifying earlier saved single-model results')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if a.worker is not None:
        worker(a)
        return
    if not a.plot_only:
        if a.start_at is None:
            prepare(a.output)
        start = list(TARGETS).index(a.start_at) if a.start_at else 0
        for stem in list(TARGETS)[:start]:
            queries = pd.read_parquet(a.output / f'{stem}_queries.parquet')
            saved = pd.concat([pd.read_parquet(a.output / f'single_{stem}_{i}.parquet')
                               for i in range(len(a.devices.split(',')))]).sort_values('query_id')
            np.testing.assert_array_equal(saved.query_id, np.arange(len(queries)))
            np.testing.assert_array_equal(saved.observed, queries.observed)
        for stem in list(TARGETS)[start:]:
            print('Starting single modality', stem, flush=True)
            stage(a, 'single', ROOT / stem, [stem])
        print('Starting BigBase5 V05', flush=True)
        stage(a, 'multimodal', BASE, list(TARGETS))
    summarize(a)


if __name__ == '__main__':
    main()
