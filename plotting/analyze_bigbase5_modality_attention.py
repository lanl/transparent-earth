"""Held-out attention atlas for every BigBase5 modality, with saved query cohorts.

Defaults to train-only context and preserves explicit external holdouts where a table
has no test rows. Discovery and confirmation cohorts occupy disjoint 1-degree
cells whenever at least two cells are available. This is an exploratory atlas,
not evidence of causation; candidates require independent prediction ablations.
Use --context-splits train val --context-policy target_holdout for the corrected
evaluation policy, including test observations of non-target modalities.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import yaml

from evaluations.attention_analysis import aggregate_context_attention, capture_query_attention
from evaluations.evaluate_bigbase2_benchmarks import configured_target_context_exclusions, file_fingerprint
from evaluations.evaluate_bigbase4_benchmark_attention import build_cases, build_context
from modality_catalog import load_configured_row_metadata
from plotting.inference import TENPredictor
from spatial_index_service import launch_configured_node_local_service
from table_cache import configured_table_cache_path, load_table_cache
from train import load_config


def stable_seed(name, seed):
    return int.from_bytes(hashlib.sha256(f'{seed}:{name}'.encode()).digest()[:8], 'little')


def overlaps_sorted(rows, sorted_pool):
    """Cache split indices are ascending; avoid copying hundred-million-row pools."""
    positions = np.searchsorted(sorted_pool, rows)
    positions = positions[positions < len(sorted_pool)]
    return bool(np.isin(sorted_pool[positions], rows).any())


def sample_cohorts(frame, samples, seed):
    """Round-robin random rows across cells; reserve separate cells for confirmation."""
    frame = frame.copy().reset_index(drop=True)
    frame['spatial_cell'] = (np.floor(frame['lat']).astype(int).astype(str) + ':' +
                             np.floor(frame['lon']).astype(int).astype(str))
    rng = np.random.default_rng(seed)
    cells = np.array(sorted(frame.spatial_cell.unique()))
    rng.shuffle(cells)
    spatially_independent = len(cells) >= 2
    if spatially_independent:
        pools = [frame[frame.spatial_cell.isin(cells[::2])],
                 frame[frame.spatial_cell.isin(cells[1::2])]]
    else:
        order = rng.permutation(len(frame))
        pools = [frame.iloc[order[::2]], frame.iloc[order[1::2]]]
    cohorts = []
    for pool in pools:
        groups = [rng.permutation(group.index.to_numpy()).tolist()
                  for _, group in pool.groupby('spatial_cell', sort=True)]
        rng.shuffle(groups)
        picked = []
        while len(picked) < samples and any(groups):
            for group in groups:
                if group and len(picked) < samples:
                    picked.append(group.pop())
        cohorts.append(frame.loc[picked].reset_index(drop=True))
    return *cohorts, spatially_independent


def load_predictor(args):
    config = load_config(args.config)
    metadata = load_configured_row_metadata(config['model'], config['data']['modalities'],
                                            config_path=args.config)
    tables = load_table_cache(configured_table_cache_path(config, config_path=args.config),
                              config, metadata)
    predictor = TENPredictor(args.run_dir / 'best.pt', config=args.config, device=args.device,
                             context_splits=tuple(getattr(args, 'context_splits', ('train',))), preloaded_tables=tables,
                             row_metadata_resources=metadata, diagnostics=False)
    return config, predictor


def target_frame(predictor, table, samples, seed, external, query_split='test'):
    rows = table.rows_for_split(query_split, 'block')
    if len(rows):
        rng = np.random.default_rng(seed)
        chosen = rows[rng.choice(len(rows), min(len(rows), max(16384, samples * 32)), replace=False)]
        # Only a bounded reservoir is read from very large raster test tables.
        assert not overlaps_sorted(chosen, table.train_indices)
        if query_split == 'test':
            assert not overlaps_sorted(chosen, table.val_indices)
        frame = pd.DataFrame({'row_id': chosen, 'lat': table.lat[chosen], 'lon': table.lon[chosen],
                              'depth': table.depth[chosen], 'class_id': table.class_ids[chosen]})
        return frame, {'query_pool_rows': len(rows), 'candidate_rows': len(chosen),
                       'query_protocol': f'configured_block_{query_split}', 'source': str(table.spec.path)}
    if query_split != 'test':
        raise ValueError(f'{table.name} has no {query_split} rows for attention ranking')
    case = external[table.name]
    frame = case.frame.copy().reset_index().rename(columns={'index': 'external_row_id'})
    frame['lat'] = frame[case.latitude]
    frame['lon'] = frame[case.longitude]
    frame['depth'] = frame[case.depth]
    return frame, {'query_pool_rows': len(frame), 'candidate_rows': len(frame),
                   'query_protocol': case.protocol_variant,
                   'context_override_counts': {k: v.k for k, v in case.context_overrides.items()}}


def build_regular_context(predictor, table, frame, exclusions):
    rows = frame.row_id.to_numpy(np.int64)
    numeric = table.row_numeric_metadata
    if numeric is not None:
        width = predictor.dataset.row_metadata_resources['numeric_field_ids'].shape[1]
        query_numeric = np.full((len(rows), width), np.nan, dtype=np.float32)
        query_numeric[:, :numeric.shape[1]] = numeric[rows]
    else:
        query_numeric = None
    return predictor._build_context(
        frame.lat.to_numpy(), frame.lon.to_numpy(), frame.depth.to_numpy(), table,
        [i for i, name in enumerate(predictor.modalities) if name not in exclusions],
        return_row_metadata=True,
        query_row_text_ids=None if table.row_text_ids is None else table.row_text_ids[rows],
        query_row_numeric_values=query_numeric, context_query_workers=1,
    )


def worker(args):
    config, predictor = load_predictor(args)
    exclusions = configured_target_context_exclusions(config)
    selected = [name for i, name in enumerate(predictor.modalities)
                if i % args.workers == args.worker and (not args.targets or name in args.targets)]
    special = {'geothermal_gradient': 'geothermal_gradient_colombia',
               'geolink_lithology': 'geolink_lithology'}
    needed = [special[name] for name in selected if name in special]
    external = {}
    if needed:
        path = Path('configs/bigbase3/benchmark_protocol.yaml').resolve()
        external = {c.modality: c for c in build_cases(
            predictor, config, load_config(path), path, maximum_query_rows=1_000_000,
            selected_keys=needed)}
    for name in selected:
        folder = args.output / name
        folder.mkdir(exist_ok=True)
        if (folder / 'summary.json').exists():
            print('Already complete:', name, flush=True)
            continue
        table = predictor._table(name)
        seed = stable_seed(name, args.seed)
        frame, provenance = target_frame(predictor, table, args.samples, seed, external, args.query_split)
        discovery, confirmation, independent = sample_cohorts(frame, args.samples, seed)
        if discovery.empty:
            raise ValueError(f'{name} has no discovery observations')
        discovery.to_csv(folder / 'discovery_queries.csv', index=False)
        confirmation.to_csv(folder / 'confirmation_queries.csv', index=False)
        shares, counts, probabilities, context_masses = [], [], [], []
        difference = 0.0
        print(f'Start {name}: {len(discovery)} queries, {discovery.spatial_cell.nunique()} cells', flush=True)
        for start in range(0, len(discovery), args.batch_size):
            batch_frame = discovery.iloc[start:start + args.batch_size]
            built = (build_context(predictor, external[name], batch_frame, context_query_workers=1)
                     if name in external else
                     build_regular_context(predictor, table, batch_frame, exclusions.get(name, [])))
            reference = None
            with torch.inference_mode():
                if start == 0:
                    reference = predictor._predict_pmf_built_batch(name, table, built, True)
                with capture_query_attention(predictor.model) as capture:
                    pmf = predictor._predict_pmf_built_batch(name, table, built, True)
                captured = capture.stacked()
                aggregate = aggregate_context_attention(captured, built[0], built[1],
                                                         modality_count=len(predictor.modalities))
                valid = torch.as_tensor(built[1] >= 0, device=captured.device)
                context_masses.append((captured[..., :-1].float() * valid[None, :, None, :])
                                      .sum(-1).permute(1, 0, 2).cpu().numpy())
            if reference is not None:
                difference = float(np.max(np.abs(reference.astype(float) - pmf)))
                if not np.allclose(reference, pmf, rtol=2e-4, atol=2e-5):
                    raise RuntimeError(f'Attention capture changes {name} predictions: {difference}')
            shares.append(aggregate.context_share)
            counts.append(aggregate.token_count)
            probabilities.append(pmf)
            if start % 32 == 0:
                print(f'Progress {name}: {start + len(batch_frame)}/{len(discovery)}', flush=True)
            del capture, captured, built, aggregate
        share, count = np.concatenate(shares), np.concatenate(counts)
        np.savez_compressed(folder / 'attention.npz', share=share, count=count,
                            probabilities=np.concatenate(probabilities),
                            context_attention_mass=np.concatenate(context_masses))
        summary = dict(provenance, modality=name, context_splits=list(getattr(args, 'context_splits', ('train',))),
                       query_count=len(discovery), confirmation_count=len(confirmation),
                       discovery_cells=discovery.spatial_cell.nunique(),
                       confirmation_cells=confirmation.spatial_cell.nunique(),
                       spatially_disjoint_cohorts=independent,
                       excluded_context_modalities=exclusions.get(name, []),
                       capture_max_probability_difference=difference,
                       mean_context_attention_mass=float(np.concatenate(context_masses).mean()),
                       modalities=list(predictor.modalities),
                       all_layer_share=share.mean(axis=(0, 1, 2), dtype=np.float64).tolist(),
                       last_layer_share=share[:, -1].mean(axis=(0, 1), dtype=np.float64).tolist(),
                       mean_token_count=count.mean(axis=0).tolist())
        (folder / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print('Done', name, flush=True)


def summarize(output):
    rows = []
    for path in sorted(output.glob('*/summary.json')):
        summary = json.loads(path.read_text())
        with np.load(path.parent / 'attention.npz') as arrays:
            share = arrays['share'].mean(axis=(1, 2), dtype=np.float64)
            counts = arrays['count']
        fraction = counts / counts.sum(axis=1, keepdims=True)
        enrichment = np.divide(share, fraction, out=np.zeros_like(share), where=fraction > 0)
        per_token = np.divide(share, counts, out=np.zeros_like(share), where=counts > 0)
        for i, context in enumerate(summary['modalities']):
            rows.append({'target': summary['modality'], 'context': context,
                         'attention_share': summary['all_layer_share'][i],
                         'last_layer_share': summary['last_layer_share'][i],
                         'attention_per_token': float(per_token[:, i].mean()),
                         'enrichment_over_uniform_tokens': float(enrichment[:, i].mean()),
                         'mean_tokens': summary['mean_token_count'][i],
                         'queries': summary['query_count'], 'cells': summary['discovery_cells'],
                         'query_protocol': summary['query_protocol']})
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'all_attention_weights.csv', index=False)
    if not frame.empty:
        other = frame[frame.target != frame.context].sort_values('attention_share', ascending=False)
        other.groupby('target', sort=True).head(10).to_csv(output / 'top10_other_modalities.csv', index=False)
        frame.pivot(index='target', columns='context', values='attention_share').to_csv(output / 'attention_matrix.csv')
    print('Summarized targets:', frame.target.nunique() if len(frame) else 0, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=Path('runs/bigbase5/v04_4node'))
    parser.add_argument('--output', type=Path, default=Path('plots/bigbase5/v04_4node_modality_attention'))
    parser.add_argument('--config', type=Path)
    parser.add_argument('--samples', type=int, default=256)
    parser.add_argument('--query-split', choices=('test', 'val'), default='test')
    parser.add_argument('--seed', type=int, default=20261007)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--devices', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--worker', type=int)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--targets', nargs='+')
    parser.add_argument('--summarize-only', action='store_true')
    parser.add_argument('--context-splits', nargs='+', default=['train'], choices=('train', 'val'))
    parser.add_argument('--context-policy', choices=('target_holdout',))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        summarize(args.output)
        return
    if args.worker is not None:
        worker(args)
        return
    config = load_config(args.run_dir / 'config.yaml')
    config['data']['target_context_points'] = 32
    config['data']['context_points_per_modality'] = 8
    if args.context_policy:
        config.setdefault('inference', {})['context_policy'] = args.context_policy
    args.config = args.output / 'inference_config.yaml'
    content = yaml.safe_dump(config, sort_keys=False)
    if not args.config.exists() or args.config.read_text() != content:
        args.config.write_text(content)
    protocol = dict(schema_version=1, checkpoint=file_fingerprint(args.run_dir / 'best.pt'),
                    config=file_fingerprint(args.config), samples=args.samples, seed=args.seed,
                    context_splits=args.context_splits, target_context=32, other_context=8,
                    query_split=args.query_split,
                    sampling=f'bounded {args.query_split}-row reservoir; round-robin 1-degree cells',
                    confirmation='disjoint cells where possible, otherwise explicitly flagged row holdout',
                    attention='query-to-context normalized; per query, layer, head and modality',
                    external_holdouts=['geothermal_gradient', 'geolink_lithology'])
    protocol_path = args.output / 'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError('Existing output has a different protocol; use a new output directory')
    protocol_path.write_text(json.dumps(protocol, indent=2) + '\n')
    specs = [('block', tuple(args.context_splits))]
    if config.get('inference', {}).get('context_policy') == 'target_holdout':
        specs.append(('block', ('train', 'val', 'test')))
    service = launch_configured_node_local_service(config, args.config, local_rank=0,
                                                   context_specs_override=tuple(specs))
    processes, streams = [], []
    try:
        if service is not None:
            service.wait_ready(config['data']['spatial_index']['startup_timeout_seconds'])
        devices = args.devices.split(',')
        for index, device in enumerate(devices):
            command = [sys.executable, '-u', '-m', 'plotting.analyze_bigbase5_modality_attention',
                       '--run-dir', str(args.run_dir), '--config', str(args.config),
                       '--output', str(args.output), '--worker', str(index), '--workers', str(len(devices)),
                       '--device', f'cuda:{device}', '--samples', str(args.samples), '--seed', str(args.seed),
                       '--batch-size', str(args.batch_size), '--query-split', args.query_split]
            command += ['--context-splits', *args.context_splits]
            if args.targets:
                command += ['--targets', *args.targets]
            stream = (args.output / f'worker-{index}.log').open('w')
            streams.append(stream)
            processes.append(subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT))
        statuses = [p.wait() for p in processes]
        if any(statuses):
            raise RuntimeError(f'Attention workers failed: {statuses}; inspect worker logs')
        summarize(args.output)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for stream in streams:
            stream.close()
        if service is not None:
            service.close()


if __name__ == '__main__':
    main()
