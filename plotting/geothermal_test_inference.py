"""Cache V06 BHT predictive distributions on the established US test queries."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml


def worker(args):
    from plotting.analyze_bigbase5_modality_attention import load_predictor
    from inference_runtime import decode_values, interpolated_quantile
    from evaluations.evaluate_bath2_paper import pit_values
    _, predictor = load_predictor(SimpleNamespace(config=args.config, run_dir=args.run, device=args.device,
                                                  context_splits=('train', 'val')))
    table = predictor._table('bht_temperature')
    query = pd.read_parquet(args.queries)
    query['query_id'] = np.arange(len(query))
    frame = query.iloc[args.worker::args.workers].copy()
    probabilities = []
    for start in range(0, len(frame), args.batch_size):
        batch = frame.iloc[start:start+args.batch_size]
        result = predictor.predict_points(table.name, batch.lat.to_numpy(), batch.lon.to_numpy(),
            batch.depth.to_numpy(), context_lookup_depths_m=batch.depth.to_numpy(),
            context_modalities=list(predictor.modalities), batch_size=args.batch_size,
            context_build_batch_size=args.batch_size, context_query_workers=1,
            use_recorded_context_metadata=True)
        probabilities.append(result.probabilities)
        if start % (args.batch_size*32) == 0:
            print(f'Test shard {args.worker}: {min(start+args.batch_size,len(frame))}/{len(frame)}', flush=True)
    pmf = np.concatenate(probabilities).astype(np.float64)
    pmf /= pmf.sum(axis=1, keepdims=True)
    frame['prediction'] = decode_values(table, pmf)
    frame['lower95'] = interpolated_quantile(pmf, table.codec, .025)
    frame['upper95'] = interpolated_quantile(pmf, table.codec, .975)
    frame['pit'] = pit_values(pmf, frame.observed.to_numpy(), table.codec)
    frame.to_parquet(args.output / f'shard-{args.worker}.parquet', index=False)
    np.savez_compressed(args.output / f'shard-{args.worker}.npz', probabilities=pmf,
                        edges=table.codec.bin_edges*table.codec.value_std+table.codec.value_mean)


def dispatch(args, directory, expected):
    from plotting.geothermal_figure import BASELINE, fingerprint, interval_statistics
    from spatial_index_service import launch_configured_node_local_service, SOCKET_ENV, AUTHKEY_ENV, READY_ENV
    directory.mkdir(parents=True, exist_ok=True)
    shards = directory / 'shards'
    shards.mkdir(exist_ok=True)
    config = yaml.safe_load((args.multi_run / 'config.yaml').read_text())
    config['data']['target_context_points'] = 32
    config['data']['context_points_per_modality'] = 8
    config.setdefault('inference', {})['context_policy'] = 'target_holdout'
    config['data']['spatial_index']['service_processes'] = 12
    config['data']['spatial_index']['threads_per_process'] = 2
    path = directory / 'inference_config.yaml'
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    query_path = BASELINE / 'bht_queries.parquet'
    devices = args.devices.split(',')
    previous = {key:os.environ.get(key) for key in (SOCKET_ENV, AUTHKEY_ENV, READY_ENV)}
    service, processes, streams = None, [], []
    try:
        service = launch_configured_node_local_service(config, path, local_rank=0,
                             context_specs_override=(('block', ('train', 'val')),))
        if service is not None:
            service.wait_ready(config['data']['spatial_index']['startup_timeout_seconds'])
        for i, device in enumerate(devices):
            stream = (shards/f'gpu-{i}.log').open('w')
            streams.append(stream)
            processes.append(subprocess.Popen([sys.executable, '-u', '-m', 'plotting.geothermal_test_inference',
                '--worker', str(i), '--workers', str(len(devices)), '--device', f'cuda:{device}',
                '--run', str(args.multi_run), '--config', str(path), '--queries', str(query_path),
                '--output', str(shards), '--batch-size', str(args.test_batch_size)],
                stdout=stream, stderr=subprocess.STDOUT))
        statuses = [p.wait() for p in processes]
        if any(statuses):
            raise RuntimeError(f'Test-distribution workers failed: {statuses}; see {shards}')
        frames, arrays, edges = [], [], None
        for i in range(len(devices)):
            frames.append(pd.read_parquet(shards/f'shard-{i}.parquet'))
            with np.load(shards/f'shard-{i}.npz') as data:
                arrays.append(data['probabilities'].copy())
                if edges is None:
                    edges = data['edges'].copy()
                else:
                    np.testing.assert_array_equal(edges, data['edges'])
        combined = pd.concat(frames).reset_index(drop=True)
        order = np.argsort(combined.query_id.to_numpy())
        combined = combined.iloc[order].reset_index(drop=True)
        query = pd.read_parquet(query_path)
        np.testing.assert_array_equal(combined.query_id, np.arange(len(query)))
        for col in ('lat', 'lon', 'depth', 'observed'):
            np.testing.assert_array_equal(combined[col], query[col])
        if not np.isfinite(combined.prediction).all():
            raise ValueError('Nonfinite corrected test predictions')
        combined.to_parquet(directory/'predictions.parquet', index=False)
        combined.to_csv(directory/'test_predictions.csv', index=False, float_format='%.17g')
        np.savez_compressed(directory/'distributions.npz', probabilities=np.concatenate(arrays)[order],
                            bin_edges_celsius=edges, query_id=combined.query_id.to_numpy())
        stats = interval_statistics(combined)
        stats['cohort'] = 'established US configured block test'
        (directory/'statistics.json').write_text(json.dumps(stats, indent=2)+'\n')
        names = ('predictions.parquet','distributions.npz','statistics.json','test_predictions.csv')
        (directory/'manifest.json').write_text(json.dumps(dict(inputs=expected,
            outputs={name:fingerprint(directory/name) for name in names}), indent=2)+'\n')
        print(f'Cached distributions for {len(combined):,} held-out US test queries', flush=True)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait()
        for stream in streams:
            stream.close()
        if service is not None:
            service.close()
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=int, required=True)
    parser.add_argument('--workers', type=int, required=True)
    parser.add_argument('--device', required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    worker(parser.parse_args())
