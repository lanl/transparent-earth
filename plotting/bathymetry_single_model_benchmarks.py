"""Cached bathymetry-only TE2 benchmarks for the bathymetry paper figure."""
from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

from plotting.bathymetry_figure import ROOT, TARGET, cache_valid, config_identity, digest, seal

RUN = ROOT/'runs/single_modality/v01/bathymetry'
PRIOR = ROOT/'plots/multimodal_single_target/three_training_setups_bigbase5_v06_context_32_8'


def worker(args):
    import torch
    from inference_runtime import configure_cuda_memory_from_environment, decode_values
    from plotting.plot_bathymetry_attention_ablation import load_model
    torch.set_num_threads(2)
    configure_cuda_memory_from_environment(args.device)
    _, predictor = load_model(RUN,args.output/'single_inference_config.yaml',args.device,['train','val'])
    assert list(predictor.modalities) == [TARGET]
    table = predictor._table(TARGET)
    for key in args.benchmarks:
        frame = pd.read_parquet(args.output/f'{key}_queries.parquet')
        indices = np.arange(len(frame))[args.worker::args.workers]
        frame = frame.iloc[indices]
        values = np.empty(len(frame))
        for start in range(0,len(frame),args.batch_size):
            batch = frame.iloc[start:start+args.batch_size]
            result = predictor.predict_points(TARGET,batch.lat.to_numpy(),batch.lon.to_numpy(),
                batch.depth_m.to_numpy(),context_lookup_depths_m=batch.depth_m.to_numpy(),
                context_modalities=[TARGET],batch_size=args.batch_size,
                context_build_batch_size=args.batch_size,context_query_workers=1,
                use_recorded_context_metadata=False)
            values[start:start+len(batch)] = decode_values(table,np.asarray(result.probabilities,dtype=np.float64))
        assert np.isfinite(values).all()
        np.savez_compressed(args.output/f'single_{key}_worker{args.worker}.npz',indices=indices,prediction=values)
        print(f'Single-modality {key}: {len(values)} predictions',flush=True)


def prepare(args):
    from spatial_index_service import AUTHKEY_ENV, READY_ENV, SOCKET_ENV, launch_configured_node_local_service
    from train import load_config
    config = load_config(RUN/'config.yaml')
    config['data']['target_context_points'] = 32
    config['data']['context_points_per_modality'] = 0
    path = args.output/'single_inference_config.yaml'
    path.write_text(yaml.safe_dump(config,sort_keys=False))
    plan = dict(checkpoint=digest(RUN/'best.pt'),config=config_identity(path),
        context_splits=['train','val'],target_context=32,context_modalities=[TARGET],
        worker_implementation=inspect.getsource(worker),
        sources={str(p):digest(p) for p in (ROOT/'model.py',ROOT/'plotting/inference.py',ROOT/'inference_runtime.py')},
        queries={key:digest(args.output/f'{key}_queries.parquet') for key in ('gebco','seamounts','deeps')})
    (args.output/'single_protocol.json').write_text(json.dumps(plan,indent=2)+'\n')
    pending = [key for key in ('gebco','seamounts','deeps') if not cache_valid(args.output/f'single_{key}.npz',plan)]
    print(f'Single-modality full-test benchmarks pending inference: {pending}',flush=True)
    if not pending:
        return
    environment = {key:os.environ.get(key) for key in (SOCKET_ENV,AUTHKEY_ENV,READY_ENV)}
    service = None
    processes,streams = [],[]
    try:
        service = launch_configured_node_local_service(config,path,local_rank=0,
            context_specs_override=(('block',('train','val')),))
        if service is not None:
            service.wait_ready(1800)
        for i,device in enumerate(args.devices.split(',')):
            stream = (args.output/f'single_worker{i}.log').open('w');streams.append(stream)
            processes.append(subprocess.Popen([sys.executable,'-u','-m','plotting.bathymetry_single_model_benchmarks',
                '--worker',str(i),'--workers',str(args.workers),'--device',f'cuda:{device}',
                '--output',str(args.output),'--batch-size',str(args.batch_size),'--benchmarks',*pending],
                stdout=stream,stderr=subprocess.STDOUT))
        statuses = [p.wait() for p in processes]
        if any(statuses):
            raise RuntimeError(f'Single-modality worker failures: {statuses}')
        for key in pending:
            total = len(pd.read_parquet(args.output/f'{key}_queries.parquet'))
            values = np.empty(total)
            for i in range(args.workers):
                with np.load(args.output/f'single_{key}_worker{i}.npz') as part:
                    np.testing.assert_array_equal(part['indices'],np.arange(total)[i::args.workers])
                    values[part['indices']] = part['prediction']
            assert np.isfinite(values).all()
            np.savez_compressed(args.output/f'single_{key}.npz',prediction=values)
            seal(args.output/f'single_{key}.npz',plan)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for stream in streams:
            stream.close()
        if service is not None:
            service.close()
        for key,value in environment.items():
            if value is None:
                os.environ.pop(key,None)
            else:
                os.environ[key] = value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',type=int,required=True)
    parser.add_argument('--workers',type=int,required=True)
    parser.add_argument('--device',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--benchmarks',nargs='+',required=True)
    worker(parser.parse_args())
