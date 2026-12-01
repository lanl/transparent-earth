"""Cached five-model benchmark evaluation and well-held-out FORCE cross-validation.

Run with ``uv run python -m plotting.evaluate_force_v06_cross_validation``.
Each continuous ensemble prediction is averaged in model-transformed space,
then inverse transformed. FORCE uses exactly one held-out model per well.
Only GEBCO is capped (100,000 fixed seed-42 queries). All FORCE rows are used.
"""
from __future__ import annotations

from other_models.heat_flow import cohort
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'plots/bigbase5/v06_force_cross_validation_target_holdout'
CV = ROOT / 'configs/bigbase5/v06_force_cv'
DATA = ROOT / 'data/modalities/force_lithology_cv'
BASE_CONFIG = ROOT / 'configs/bigbase5/v06_evaluation.yaml'
PROTOCOL = ROOT / 'configs/bigbase5/v05_benchmark_protocol.yaml'
KEYS = ['bottom_hole_temperature', 'geothermal_gradient_colombia',
        'vertical_heat_flux', 'gebco', 'seamounts', 'deeps', 'force_lithology']
LOG_KEYS = {'geothermal_gradient_colombia', 'vertical_heat_flux'}
BATHYMETRY_KEYS = {'gebco', 'seamounts', 'deeps'}
# Exact reviewed code pair. Adding the two bathymetry cases does not change
# inference for the original five cases. Preserve their original provenance.
COMPATIBLE_CODE_PAIRS = {(
    '571b148495885245a8283aed56c5a4d301b97e75f7f3dd17787ec9c7b955141c',
    '4acd7b4c13991cd45b00f37f80802e50de73dbd755c3f6ce62887d80aa9a4a9d',
)}
ADDED_SOURCES = {str(ROOT / 'data/benchmarks/bath2' / name) for name in (
    'paper1_seamount_test.parquet', 'paper1_deeps_test.parquet')}


def run_dir(fold):
    return ROOT / 'runs/bigbase5' / ('v06_4node' if fold == 1 else f'v06_force_cv_fold{fold:02d}_2node')


def config_path(fold):
    return BASE_CONFIG if fold == 1 else CV / f'v06_force_cv_fold{fold:02d}_2node_evaluation.yaml'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def force_frame(fold):
    membership = pd.read_csv(DATA / 'well_folds.csv')
    wells = set(membership.loc[membership.outer_test_fold.eq(fold), 'well_id'])
    if fold == 1:
        # Fold 2's source contains the original external test wells, with the
        # independently audited well IDs preserved during CV preparation.
        frame = pd.read_parquet(ROOT / 'data/parquet/force_lithology_cv_fold02_trainval.parquet')
        frame = frame.loc[frame.well_id.isin(wells)].copy()
        original = pd.read_csv(ROOT / 'sandro/data/processed/lithology_FORCE_wells_test.dat')
        cols = ['lat', 'lon', 'depth', 'lithology']
        check = frame.rename(columns={'depth_m': 'depth'})[cols]
        pd.testing.assert_frame_equal(check.sort_values(cols).reset_index(drop=True),
                                      original[cols].sort_values(cols).reset_index(drop=True),
                                      check_dtype=False, atol=1e-7, rtol=0)
    else:
        frame = pd.read_parquet(ROOT / f'data/parquet/force_lithology_cv_fold{fold:02d}_test.parquet')
        training = pd.read_parquet(ROOT / f'data/parquet/force_lithology_cv_fold{fold:02d}_trainval.parquet', columns=['well_id'])
        assert not wells.intersection(training.well_id), 'Outer test well appears in training/validation source'
    assert set(frame.well_id) == wells
    assert not wells.intersection(membership.loc[membership.outer_test_fold.eq(0), 'well_id'])
    return frame.rename(columns={'depth_m': 'depth'}).reset_index(drop=True)


def make_cases(predictor, config, fold):
    from train import load_config
    from evaluations.evaluate_bigbase4_benchmark_attention import build_cases, BenchmarkCase
    from evaluations.evaluate_bigbase2_benchmarks import configured_target_context_exclusions
    from plotting.evaluate_bigbase5_benchmarks import select_us_test_rows
    cases = build_cases(predictor, config, load_config(PROTOCOL), PROTOCOL,
                        maximum_query_rows=100000,
                        selected_keys=['geothermal_gradient_colombia', 'vertical_heat_flux', 'gebco', 'seamounts', 'deeps'])
    table = predictor._table('bht_temperature')
    s = table.spec
    source = pd.read_parquet(s.path, columns=list(dict.fromkeys([
        s.lat_col, s.lon_col, s.depth_col, s.target_col, 'db_name'])))
    bht, _ = select_us_test_rows(table, source)
    exclusions = configured_target_context_exclusions(config)
    for key, modality, frame in [('bottom_hole_temperature', 'bht_temperature', bht),
                                  ('force_lithology', 'force_lithology', force_frame(fold))]:
        cases.append(BenchmarkCase(key=key, modality=modality, frame=frame,
            latitude='lat', longitude='lon', depth='depth',
            context_modalities=[n for n in predictor.modalities if n not in exclusions.get(modality, [])],
            use_recorded_context_metadata=True, protocol_variant='target_holdout_train_val_context'))
    return sorted(cases, key=lambda case: KEYS.index(case.key))


def signature(fold, shards):
    from train import load_config
    cfg = load_config(config_path(fold))
    assert cfg['inference']['context_policy'] == 'target_holdout'
    assert cfg['data']['target_context_points'] == 32
    assert cfg['data']['context_points_per_modality'] == 8
    sources = [Path(s['path']) for s in cfg['data']['modalities']]
    sources += list((ROOT / 'data/benchmarks/bath2').glob('paper1_gebco_test_ge4km.parquet'))
    sources += [Path(p) for p in ADDED_SOURCES]
    protocol = load_config(PROTOCOL)
    for value in protocol['benchmarks'].values():
        for name in ('test_source', 'train_source'):
            if name in value and Path(value[name]).exists():
                sources.append(Path(value[name]))
    sources += list((ROOT / 'data/parquet').glob('force_lithology_cv_fold*parquet'))
    return dict(version=1, fold=fold, shards=shards, checkpoint=digest(run_dir(fold) / 'best.pt'),
        config=digest(config_path(fold)), protocol=protocol, membership=digest(DATA / 'well_folds.csv'),
        sources={str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(set(sources))},
        code=hashlib.sha256((inspect.getsource(worker)+inspect.getsource(make_cases)+inspect.getsource(force_frame)).encode()).hexdigest(),
        context='32 target train+val; 8 per other modality train+val+test; configured exclusions preserved',
        force='all outer-test rows, one held-out model per well', gebco='100000 fixed seed42 queries')


def valid(path, sig, *, legacy_heat=False):
    meta = path.with_suffix('.json')
    if not path.exists() or not meta.exists():
        return False
    cached = json.loads(meta.read_text())
    if path.name.startswith('vertical_heat_flux_shard') and not legacy_heat:
        shard = int(path.stem.split('shard')[-1])
        with np.load(path) as data:
            expected = pd.read_csv(cohort.RETAINED).iloc[shard::sig['shards']]
            for cache_col, source_col in zip(('latitude', 'longitude', 'depth', 'truth'), cohort.COLS):
                if not np.array_equal(data[cache_col], expected[source_col].to_numpy()):
                    return False
    if cached == sig:
        return True
    if path.name.startswith(('seamounts_', 'deeps_')):
        return False
    if (cached.get('code'), sig.get('code')) not in COMPATIBLE_CODE_PAIRS:
        return False
    compatible = dict(sig, code=cached['code'])
    compatible['sources'] = {p: identity for p, identity in sig['sources'].items() if p not in ADDED_SOURCES}
    return cached == compatible


def worker(args):
    import torch
    from plotting.analyze_bigbase5_modality_attention import load_predictor
    from evaluations.evaluate_bigbase4_benchmark_attention import build_context
    torch.set_num_threads(2)
    config, p = load_predictor(SimpleNamespace(config=config_path(args.fold), run_dir=run_dir(args.fold),
        device=f'cuda:{args.device}', context_splits=('train', 'val')))
    sig = signature(args.fold, args.shards)
    destination = args.output / f'fold{args.fold:02d}'
    for case in make_cases(p, config, args.fold):
        path = destination / f'{case.key}_shard{args.worker:02d}.npz'
        if valid(path, sig):
            print('Cached', path.name, flush=True)
            continue
        ids = np.arange(len(case.frame))[args.worker::args.shards]
        frame = case.frame.iloc[ids].reset_index(drop=True)
        table = p._table(case.modality)
        probs = []
        started = time.monotonic()
        for start in range(0, len(frame), args.batch_size):
            chunk = frame.iloc[start:start+args.batch_size]
            built = build_context(p, case, chunk, context_query_workers=1)
            with torch.inference_mode():
                probs.append(p._predict_pmf_built_batch(table.name, table, built, case.use_recorded_context_metadata))
            if start % (args.batch_size * 32) == 0:
                rate = (start+len(chunk)) / max(time.monotonic()-started, .001)
                print(f'fold={args.fold} {case.key} {start+len(chunk)}/{len(frame)} {rate:.1f} rows/s', flush=True)
        pmf = np.concatenate(probs)
        np.testing.assert_allclose(pmf.sum(axis=1), 1, atol=1e-5)
        truth_col = {'gebco': 'bathymetry_m', 'seamounts': 'bathymetry_m', 'deeps': 'bathymetry_m', 'force_lithology': 'lithology',
            'bottom_hole_temperature': 'bottom_hole_temperature',
            'geothermal_gradient_colombia': 'geothermal_gradient',
            'vertical_heat_flux': 'vertical_heat_flux'}[case.key]
        if case.key == 'force_lithology':
            categories = np.asarray(table.codec.categories, dtype=str)
            prediction = categories[pmf.argmax(axis=1)]
            extra = dict(categories=categories, well_id=frame.well_id.to_numpy(dtype=str))
            truth = frame[truth_col].to_numpy(dtype=str)
        else:
            prediction = pmf.astype(np.float64) @ table.codec.bin_centers.astype(np.float64)
            extra = dict(bin_centers=table.codec.bin_centers)
            truth = frame[truth_col].to_numpy(dtype=np.float64)
        temp = path.with_suffix('.tmp.npz')
        np.savez_compressed(temp, query_index=ids, latitude=frame[case.latitude],
            longitude=frame[case.longitude], depth=frame[case.depth], truth=truth,
            model_prediction=prediction, probabilities=pmf, **extra)
        temp.replace(path)
        path.with_suffix('.json').write_text(json.dumps(sig, indent=2))
        print('Saved', path, flush=True)


def aggregate_fold(args, fold):
    records = {}
    folder = args.output / f'fold{fold:02d}'
    for key in KEYS:
        paths = [folder / f'{key}_shard{i:02d}.npz' for i in range(args.shards)]
        assert all(valid(p, signature(fold, args.shards), legacy_heat=True) for p in paths)
        shards = [np.load(p) for p in paths]
        ids = np.concatenate([s['query_index'] for s in shards])
        order = np.argsort(ids)
        np.testing.assert_array_equal(ids[order], np.arange(len(ids)))
        cols = ['latitude', 'longitude', 'depth', 'truth', 'model_prediction']
        if key == 'force_lithology': cols.append('well_id')
        frame = pd.DataFrame({k: np.concatenate([s[k] for s in shards])[order] for k in cols})
        if key == 'vertical_heat_flux':
            frame = cohort.select(frame)
        frame.to_csv(folder / f'{key}_predictions.csv', index=False)
        records[key] = frame
        for s in shards: s.close()
    return records


def metric(key, frame):
    if key == 'force_lithology':
        return float(100 * frame.model_prediction.eq(frame.truth).mean())
    prediction = frame.model_prediction.to_numpy(float)
    if key in LOG_KEYS: prediction = 10 ** prediction
    error = prediction - frame.truth.to_numpy(float)
    if key == 'vertical_heat_flux': return float(np.sqrt(np.mean(error**2)))
    if key in BATHYMETRY_KEYS: return float(np.quantile(abs(error), .6))
    return float(np.mean(abs(error)))


def combine_records(key, records):
    """Pool disjoint FORCE targets or average aligned transformed predictions."""
    if key == 'force_lithology':
        combined = pd.concat([frame.assign(fold=fold) for fold, frame in records.items()], ignore_index=True)
        if not combined.groupby('well_id').fold.nunique().eq(1).all():
            raise ValueError('A FORCE well was predicted by more than one fold')
        return combined
    ref = next(iter(records.values()))
    for frame in records.values():
        pd.testing.assert_frame_equal(ref.drop(columns='model_prediction'), frame.drop(columns='model_prediction'))
    combined = ref.copy()
    combined['model_prediction'] = np.mean([frame.model_prediction.to_numpy(float) for frame in records.values()], axis=0)
    return combined


def draw(records, path, label, combined=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    from evaluations.evaluate_bigbase4_eight_benchmark_figure import PANELS
    panels = {p.key: p for p in PANELS}
    rows = (len(KEYS) + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(19.5, 5.25 * rows))
    for i, (key, ax) in enumerate(zip(KEYS, axes.flat)):
        panel = panels[key]
        value = metric(key, records[key])
        vals = [panel.reference_values[0], value]
        ax.bar([0, 1], vals, width=.68, color=['#b2b2b2', '#168975'], zorder=3)
        top = max(vals)*1.23
        ax.set(ylim=(0, top), xlim=(-.65, 1.65))
        for x, v in enumerate(vals):
            ax.text(x, v+top*.018, f'{v:.2f}'.rstrip('0').rstrip('.'), ha='center', fontsize=10)
        citation = panel.citation + ('\nDifferent split' if key == 'bottom_hole_temperature' else '')
        model_label = label.replace(' — fold ', '\nFold ')
        if key == 'force_lithology' and combined: model_label = 'Transparent Earth 2\nFive-fold out-of-fold predictions'
        ax.set_xticks([0, 1], [citation, model_label], fontsize=9)
        ax.tick_params(axis='x', length=0, pad=9)
        ax.grid(axis='y', linestyle='--', alpha=.3, zorder=0)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#8c8c8c')
        ax.set_title(panel.metric_label, color='#1779bd', fontsize=11, fontweight='bold', pad=12)
        title = panel.title.split(') ', 1)[1]
        if key == 'bottom_hole_temperature': title += ' — US test'
        if key in {'seamounts', 'deeps'}: title += ' (validation)'
        ax.add_patch(FancyBboxPatch((-.015, 1.24), 1.03, .23,
            boxstyle='round,pad=0.012,rounding_size=0.04', transform=ax.transAxes,
            facecolor='#f4f8fc', edgecolor='#d3e3f1', clip_on=False))
        ax.text(.5, 1.355, f'{i+1}) {title}', transform=ax.transAxes,
                ha='center', va='center', fontsize=12, fontweight='bold')
    for ax in list(axes.flat)[len(KEYS):]:
        ax.axis('off')
    n = len(records['force_lithology'])
    note = f'32 + 8 context, target holdout · FORCE uses all {n:,} held-out rows'
    if combined: note += '\nContinuous predictions averaged before inverse transformation; FORCE pooled across held-out wells'
    fig.text(.5, .018, note, ha='center', fontsize=10, color='#444444')
    fig.subplots_adjust(left=.055, right=.985, bottom=.08, top=.89, hspace=1.05, wspace=.34)
    fig.savefig(path, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('FIGURE READY', path, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=OUT)
    ap.add_argument('--devices', default='0,1,2,3,4,5,6,7')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--worker', type=int)
    ap.add_argument('--fold', type=int)
    ap.add_argument('--device', default='0')
    ap.add_argument('--shards', type=int, default=8)
    ap.add_argument('--plot-only', action='store_true')
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker is not None:
        worker(args)
        return
    from train import load_config
    from spatial_index_service import launch_configured_node_local_service, SOCKET_ENV, AUTHKEY_ENV, READY_ENV
    devices = args.devices.split(',')
    args.shards = len(devices)
    folds = {}
    for fold in [2, 3, 4, 5, 1]:
        folder = args.output / f'fold{fold:02d}'
        folder.mkdir(exist_ok=True)
        sig = signature(fold, args.shards)
        missing = [i for i in range(args.shards) if not all(valid(folder / f'{k}_shard{i:02d}.npz', sig, legacy_heat=args.plot_only) for k in KEYS)]
        if missing and args.plot_only: raise RuntimeError(f'Fold {fold} inference incomplete or stale')
        service = None
        processes, streams = [], []
        environment = {k: os.environ.get(k) for k in (SOCKET_ENV, AUTHKEY_ENV, READY_ENV)}
        try:
            if missing:
                print(f'Preparing fold {fold} shared index', flush=True)
                config = load_config(config_path(fold))
                service = launch_configured_node_local_service(config, config_path(fold), local_rank=0,
                    context_specs_override=(('block', ('train', 'val')), ('block', ('train', 'val', 'test'))))
                if service: service.wait_ready(1800)
            for i in missing:
                stream = (folder / f'gpu_{i}.log').open('w')
                streams.append(stream)
                processes.append(subprocess.Popen([sys.executable, '-u', '-m', 'plotting.evaluate_force_v06_cross_validation',
                    '--output', str(args.output), '--worker', str(i), '--fold', str(fold), '--shards', str(args.shards),
                    '--device', devices[i], '--batch-size', str(args.batch_size)], stdout=stream, stderr=subprocess.STDOUT))
            codes = [p.wait() for p in processes]
            if any(codes): raise RuntimeError(f'Fold {fold} workers failed {codes}; see {folder}')
        finally:
            for p in processes:
                if p.poll() is None: p.terminate()
            for p in processes: p.wait()
            for stream in streams: stream.close()
            if service: service.close()
            for k, v in environment.items():
                if v is None: os.environ.pop(k, None)
                else: os.environ[k] = v
        folds[fold] = aggregate_fold(args, fold)
        pd.DataFrame([dict(benchmark=k, count=len(folds[fold][k]), score=metric(k, folds[fold][k]))
                      for k in KEYS]).to_csv(folder / 'metrics.csv', index=False)
        if fold != 1:
            draw(folds[fold], args.output / f'v06_force_cv_fold{fold:02d}_benchmark_comparison_32_8_target_holdout.png',
                 f'Transparent Earth 2 — fold {fold}')
    combined = {}
    metrics = []
    for key in KEYS:
        for fold in range(1, 6):
            metrics.append(dict(model=f'fold{fold:02d}', benchmark=key, count=len(folds[fold][key]), score=metric(key, folds[fold][key])))
        combined[key] = combine_records(key, {f: folds[f][key] for f in range(1, 6)})
        if key == 'force_lithology':
            assert combined[key].well_id.nunique() == 113
            assert len(combined[key]) == 1357973
        combined[key].to_csv(args.output / f'combined_{key}_predictions.csv', index=False)
        metrics.append(dict(model='ensemble_or_force_oof', benchmark=key, count=len(combined[key]), score=metric(key, combined[key])))
    pd.DataFrame(metrics).to_csv(args.output / 'metrics.csv', index=False)
    (args.output / 'aggregation.json').write_text(json.dumps(dict(
        continuous='Arithmetic mean of five model predictions in model-transformed space, then inverse transform before scoring',
        force='Pooled row-weighted accuracy; exactly one model per outer-test well; no predictions from training/validation wells',
        force_rows=len(combined['force_lithology']), force_wells=113,
        folds=[signature(f, args.shards) for f in range(1, 6)]), indent=2))
    draw(combined, args.output / 'v06_five_fold_ensemble_benchmark_comparison_32_8_target_holdout.png',
         'Transparent Earth 2\nFive-model ensemble', combined=True)
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
