"""BigBase5 config-defined benchmarks (currently US BHT test observations).

uv run python -m plotting.evaluate_bigbase5_benchmarks --run-dir runs/bigbase5/RUN

Uses the trained run's saved config and table-cache split assignments. Never
falls back to validation, creates a new split, or queries Sandro's BHT test file.
Other benchmark definitions remain in the existing eight-panel workflow.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import copy
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from evaluations.evaluate_bigbase2_benchmarks import (
    BENCHMARK_SPECS,
    atomic_write_yaml,
    configured_target_context_exclusions,
    evaluate_benchmark,
    file_fingerprint,
    _aggregate_mode_details,
)
from inference import TENPredictor
from modality_catalog import load_configured_row_metadata
from spatial_index_service import (
    AUTHKEY_ENV, READY_ENV, SOCKET_ENV,
    launch_configured_node_local_service,
    normalize_spatial_index_config,
)
from table_cache import configured_table_cache_path, load_table_cache
from train import load_config


def merge_shards(documents, devices):
    """Merge sufficient statistics, including uneven strided partitions."""
    if {d['execution_shard']['index'] for d in documents} != set(range(len(devices))):
        raise ValueError('Missing or duplicate BHT shard')
    first = documents[0]
    for document in documents:
        for key in ('checkpoint', 'config', 'source', 'provenance', 'evaluation'):
            if document[key] != first[key]:
                raise ValueError(f'BHT shard identity mismatch: {key}')
        if document['execution_shard']['count'] != len(devices):
            raise ValueError('BHT shard count mismatch')
    spec = next(s for s in BENCHMARK_SPECS if s.key == 'bottom_hole_temperature')
    details = {
        mode: _aggregate_mode_details(spec, [d['details'][spec.key][mode] for d in documents])
        for mode in ('pretrain_no_target', 'pretrain_with_target')
    }
    if any(d['count'] != first['provenance']['us_test_rows'] for d in details.values()):
        raise ValueError('BHT shards do not cover all US test rows')
    merged = copy.deepcopy(first)
    merged['details'] = {spec.key: details}
    merged['benchmarks'] = {spec.key: {m: d['figure_value'] for m, d in details.items()}}
    merged['execution_shard'] = {'index': 0, 'count': 1}
    merged['multi_gpu_execution'] = {'devices': devices, 'worker_count': len(devices),
                                    'query_partition': 'deterministic_strided_rows',
                                    'metric_aggregation': 'exact_sufficient_statistics'}
    return merged


def run_workers(args, devices, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    logs = output.parent / 'bht_eval_shards'
    logs.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='bigbase5-bht-') as temporary:
        workers = []
        streams = []
        paths = []
        try:
            for index, device in enumerate(devices):
                path = Path(temporary) / f'{index}.yaml'
                paths.append(path)
                log = (logs / f'gpu-{index}.log').open('w')
                streams.append(log)
                command = [sys.executable, '-m', 'plotting.evaluate_bigbase5_benchmarks',
                           '--run-dir', str(args.run_dir), '--devices', '',
                           '--device', f'cuda:{device}', '--shard-index', str(index),
                           '--shard-count', str(len(devices)), '--output', str(path),
                           '--batch-size', str(args.batch_size),
                           '--context-build-batch-size', str(args.context_build_batch_size)]
                if args.config is not None:
                    command.extend(["--config", str(args.config)])
                command.extend(['--context-splits', *args.context_splits])
                workers.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
            print(f'[bigbase5-bht] launched {len(devices)} GPU workers: {devices}', flush=True)
            for index, worker in enumerate(workers):
                if worker.wait() != 0:
                    raise RuntimeError(f'BHT worker {index} failed; see {logs / f"gpu-{index}.log"}')
            documents = [yaml.safe_load(path.read_text()) for path in paths]
            atomic_write_yaml(output, merge_shards(documents, devices))
            print(f'Wrote {output}', flush=True)
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.terminate()
            for worker in workers:
                try:
                    worker.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
            for stream in streams:
                stream.close()


def select_us_test_rows(table, source: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Join source-country labels to actual cached rows, then apply test membership."""
    rows = table.rows_for_split("test", "block")
    if len(rows) == 0:
        raise ValueError(
            "BHT has no configured test rows. Train a new run with a nonempty "
            "BHT test split; validation and Sandro test rows are not substitutes."
        )
    spec = table.spec
    columns = [spec.lat_col, spec.lon_col, spec.depth_col, spec.target_col]
    source = source.copy()
    if spec.depth_fill is not None:
        source[spec.depth_col] = source[spec.depth_col].fillna(spec.depth_fill)
    for column in columns[:3]:
        source[column] = source[column].astype(np.float32)
    source_keys = pd.MultiIndex.from_frame(source[columns])
    queries = pd.DataFrame({
        "lat": table.lat[rows], "lon": table.lon[rows],
        "depth": table.depth[rows], "bottom_hole_temperature": table.values[rows],
    })
    query_keys = pd.MultiIndex.from_frame(queries)
    if not query_keys.isin(source_keys).all():
        raise ValueError("Cached BHT test rows do not match the configured source file")
    us_keys = source_keys[source["db_name"].eq("US")]
    other_keys = source_keys[~source["db_name"].eq("US")]
    us = query_keys.isin(us_keys)
    if (us & query_keys.isin(other_keys)).any():
        raise ValueError("Ambiguous country labels for BHT test observations")
    queries = queries.loc[us].reset_index(drop=True)
    if queries.empty:
        raise ValueError("Configured BHT test split contains no US observations")
    if np.intersect1d(rows, table.rows_for_split("train", "block")).size:
        raise ValueError("BHT test and training indices overlap")
    return queries, {
        "split": "test", "split_kind": "block", "configured_test_rows": int(len(rows)),
        "us_test_rows": int(len(queries)), "country_filter": {"db_name": "US"},
        "source": str(spec.path), "context_splits": ["train"],
        "published_reference_mae_celsius": 6.4,
        "comparison_note": "US observations; different test split from published reference",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Inference config override; checkpoint remains in run-dir.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--devices", default="0,1,2,3,4,5,6,7",
                        help="GPU IDs; default is all eight. Empty string enables a single worker.")
    parser.add_argument("--shard-index", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--shard-count", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--context-build-batch-size", type=int, default=1024)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument('--context-splits', nargs='+', choices=('train', 'val'), default=['train'])
    args = parser.parse_args()
    context_variant = 'bigbase5_config_test_us_' + '_'.join(args.context_splits) + '_context'
    config_path = args.config or args.run_dir / "config.yaml"
    checkpoint = args.run_dir / "best.pt"
    config = load_config(config_path)
    metadata = load_configured_row_metadata(
        config["model"], config["data"]["modalities"], config_path=config_path,
    )
    cache = configured_table_cache_path(config, config_path=config_path)
    if cache is None:
        raise ValueError("BigBase5 evaluation requires the run's configured table cache")
    tables = load_table_cache(cache, config, metadata)
    table = next(t for t in tables if t.name == "bht_temperature")
    spec = table.spec
    # Fail on an empty split before loading the source or starting a GPU/service.
    if not len(table.rows_for_split("test", "block")):
        raise ValueError("BHT test split is empty; train a new run with a BHT test holdout")
    source = pd.read_parquet(spec.path, columns=list(dict.fromkeys([
        spec.lat_col, spec.lon_col, spec.depth_col, spec.target_col, "db_name",
    ])))
    queries, provenance = select_us_test_rows(table, source)
    provenance['context_splits'] = list(args.context_splits)
    print(provenance, flush=True)
    if args.preflight_only:
        return
    devices = [d.strip() for d in args.devices.split(',') if d.strip()]
    if not 0 <= args.shard_index < args.shard_count:
        parser.error('Invalid shard index/count')
    if devices and len(queries) < len(devices):
        parser.error('Fewer query rows than requested GPU workers')
    output = args.output or args.run_dir / "benchmark_metrics.best.bigbase5-us-test.yaml"
    environment = {key: os.environ.get(key) for key in (SOCKET_ENV, AUTHKEY_ENV, READY_ENV)}
    service = None
    try:
        settings = normalize_spatial_index_config(config["data"])
        if settings["backend"] == "node_local_service" and not os.environ.get(SOCKET_ENV):
            service = launch_configured_node_local_service(config, config_path, local_rank=0,
                context_specs_override=(('block', tuple(args.context_splits)),))
            service.wait_ready(settings["startup_timeout_seconds"])
        if devices:
            run_workers(args, devices, output)
            return
        queries = queries.iloc[args.shard_index::args.shard_count].reset_index(drop=True)
        predictor = TENPredictor(
            checkpoint, config=config_path, device=args.device, context_splits=tuple(args.context_splits),
            preloaded_tables=tables, row_metadata_resources=metadata, diagnostics=False,
        )
        benchmark = next(s for s in BENCHMARK_SPECS if s.key == "bottom_hole_temperature")
        values, details = evaluate_benchmark(
            predictor, benchmark, queries, batch_size=args.batch_size,
            context_build_batch_size=args.context_build_batch_size,
            prefetch_context=True,
            excluded_context_modalities=configured_target_context_exclusions(config).get(table.name, []),
            context_variant=context_variant,
        )
        atomic_write_yaml(output, {
            "schema_version": 1, "evaluation": context_variant,
            "checkpoint": file_fingerprint(checkpoint), "config": file_fingerprint(config_path),
            "source": file_fingerprint(Path(spec.path)), "provenance": provenance,
            "execution_shard": {"index": args.shard_index, "count": args.shard_count},
            "benchmarks": {benchmark.key: values}, "details": {benchmark.key: details},
        })
        print(f"Wrote {output}", flush=True)
    finally:
        if service is not None:
            service.close()
            for key, value in environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


if __name__ == "__main__":
    main()
