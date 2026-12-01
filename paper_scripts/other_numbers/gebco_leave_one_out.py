"""Full V06 filtered GEBCO benchmark with other benchmark soundings in context.

Run from the project root: uv run python -m paper_scripts.other_numbers.gebco_leave_one_out
"""
import argparse
from contextlib import ExitStack
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

from evaluations.evaluate_bath2_paper import (
    BENCHMARKS, TARGET_MODALITY, benchmark_frame, predict_residuals_and_pit, summarize,
)
from evaluations.evaluate_bigbase2_benchmarks import configured_target_context_exclusions
from plotting.analyze_bigbase5_modality_attention import load_predictor
from plotting.inference import ContextObservationOverride
from spatial_index_service import launch_configured_node_local_service
from train import load_config

RUN = Path('runs/bigbase5/v06_4node')
PAPER = Path('plots/bigbase5/v06_evaluation_full_test_context_32_8_target_holdout')
CONFIG = PAPER / 'inference_config.yaml'
OUT = Path('plots/bigbase5/v06_gebco_full_test_leave_one_out')


class OtherSoundings(ContextObservationOverride):
    def nearest_indices(self, query_ecef, *, query_latitudes, query_longitudes, query_depths_m):
        take = self.k + 1
        while True:
            _, rows = self.tree.query(query_ecef.astype(np.float32), k=take)
            same = ((self.latitudes[rows] == query_latitudes[:, None]) &
                    (self.longitudes[rows] == query_longitudes[:, None]) &
                    (self.depths_m[rows] == query_depths_m[:, None]))
            keep = ~same
            if np.all(keep.sum(axis=1) >= self.k):
                selected = rows[keep & (np.cumsum(keep, axis=1) <= self.k)]
                return list(selected.reshape(len(query_ecef), self.k))
            if take == len(self.values):
                raise ValueError('Insufficient distinct context locations')
            take = min(2 * take, len(self.values))


def worker(rank, devices):
    torch.set_num_threads(1)
    config, predictor = load_predictor(SimpleNamespace(
        config=CONFIG, run_dir=RUN, device=f'cuda:{devices[rank]}', context_splits=('train','val')))
    table = predictor._table(TARGET_MODALITY)
    original = predictor._context_rows(table, predictor.dataset.name_to_id[TARGET_MODALITY])
    full = benchmark_frame('gebco', shard_index=0, shard_count=1)
    columns = [('lat', table.lat), ('lon', table.lon), ('depth_m', table.depth),
               ('bathymetry_m', table.values)]
    pool = [np.concatenate((arr[original], full[col].to_numpy())) for col, arr in columns]
    print(f'Building target index: {len(original)} original + {len(full)} test soundings', flush=True)
    override = OtherSoundings(*pool, k=32)
    exclusions = configured_target_context_exclusions(config).get(TARGET_MODALITY, [])
    frame = full.iloc[rank::len(devices)]
    residuals, pits = predict_residuals_and_pit(
        predictor, frame, benchmark='gebco', mode='pretrain_with_target', exclusions=exclusions,
        batch_size=24, context_build_batch_size=256, context_query_workers=1, chunk_rows=4096,
        context_overrides={TARGET_MODALITY: override})
    np.savez(OUT / f'shard-{rank}.npz', residuals=residuals, pits=pits)


def input_identity():
    from plotting.all_modality_calibration import digest
    cfg = load_config(CONFIG)
    path = Path(cfg['data']['table_cache']['path'])
    stat = path.stat()
    sources = [CONFIG, RUN/'best.pt', BENCHMARKS['gebco'][0], Path('plotting/inference.py'),
               Path('data.py'), Path('model.py'), Path('inference_runtime.py'),
               Path('evaluations/evaluate_bath2_paper.py')]
    return dict(files={str(p):digest(p) for p in sources},
                table_cache=[str(path), stat.st_size, stat.st_mtime_ns],
                sampler=hashlib.sha256((inspect.getsource(OtherSoundings) +
                                        inspect.getsource(worker)).encode()).hexdigest())


def save_summary(workers, identity):
    residuals, pits = [], []
    total = BENCHMARKS['gebco'][1]
    for i in range(workers):
        with np.load(OUT/f'shard-{i}.npz') as part:
            n = len(range(i, total, workers))
            for key, dest in [('residuals', residuals), ('pits', pits)]:
                values = part[key]
                if values.shape != (n,) or not np.isfinite(values).all():
                    raise ValueError(f'Invalid {key} in shard {i}')
                dest.append(values)
    result = summarize(np.concatenate(residuals), np.concatenate(pits))
    result['inputs'] = identity
    tmp = OUT/'metrics.json.tmp'
    tmp.write_text(json.dumps(result, indent=2) + '\n')
    tmp.replace(OUT/'metrics.json')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--devices', default='0,1,2,3,4,5,6,7')
    ap.add_argument('--worker', type=int)
    args = ap.parse_args()
    devices = args.devices.split(',')
    OUT.mkdir(exist_ok=True, parents=True)
    if args.worker is not None:
        worker(args.worker, devices)
        return
    identity = input_identity()
    summary_path = OUT/'metrics.json'
    if summary_path.is_file():
        cached = json.loads(summary_path.read_text())
        if (cached.get('inputs') == identity and cached['count'] == BENCHMARKS['gebco'][1]
                and np.isfinite(cached['p60_absolute_residual_m'])):
            print('Verified cached full-test GEBCO result', flush=True)
            return
    config = load_config(CONFIG)
    assert config['data']['target_context_points'] == 32
    assert config['data']['context_points_per_modality'] == 8
    assert config['inference']['context_policy'] == 'target_holdout'
    service = launch_configured_node_local_service(config, CONFIG, local_rank=0,
        context_specs_override=(('block', ('train','val')), ('block', ('train','val','test'))))
    processes = []
    with ExitStack() as stack:
        if service:
            stack.callback(service.close)
            print('Preparing shared spatial indexes', flush=True)
            service.wait_ready(3600)
        try:
            for i in range(len(devices)):
                stream = stack.enter_context((OUT / f'worker-{i}.log').open('w'))
                processes.append(subprocess.Popen([sys.executable, '-u', '-m', 'paper_scripts.other_numbers.gebco_leave_one_out',
                    '--devices', args.devices, '--worker', str(i)], stdout=stream, stderr=subprocess.STDOUT))
            for process in processes:
                if process.wait():
                    raise RuntimeError('GEBCO worker failed, see worker logs')
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
            for process in processes:
                process.wait()
    if input_identity() != identity:
        raise RuntimeError('GEBCO inputs changed during inference')
    print(save_summary(len(devices), identity)['p60_absolute_residual_m'], flush=True)


if __name__ == '__main__':
    main()
