"""Cache GEBCO removals 6–8 and reuse top-2/top-4 regional maps."""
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

from plotting.bathymetry_figure import ROOT,TARGET,cache_valid,config_identity,digest,seal

RUN = ROOT/'runs/bigbase5/v06_4node'
MAPS = ROOT/'plots/bigbase5/v06_4node_bathymetry_modality_ablation_target_holdout_full_test'
REMOVALS = (6,7,8)


def worker(args):
    import torch
    from inference_runtime import configure_cuda_memory_from_environment,decode_values
    from plotting.plot_bathymetry_attention_ablation import compact_context,load_model
    from plotting.plot_bathymetry_modality_ablation import remove_modalities
    torch.set_num_threads(2)
    configure_cuda_memory_from_environment(args.device)
    plan = json.loads((args.output/'extended_protocol.json').read_text())
    assert digest(RUN/'best.pt') == plan['base_protocol']['checkpoint']
    assert config_identity(args.output/'inference_config.yaml') == plan['base_protocol']['config']
    _,predictor = load_model(RUN,args.output/'inference_config.yaml',args.device,['train','val'])
    table = predictor._table(TARGET)
    top_ids = [predictor.dataset.name_to_id[name] for name in
               json.loads((args.output/'ranking.json').read_text())['top_names']]
    allowed = predictor.dataset._allowed_context_modality_ids[predictor.dataset.name_to_id[TARGET]]
    frame = pd.read_parquet(args.output/'gebco_queries.parquet')
    indices = np.arange(len(frame))[args.worker::args.workers];frame = frame.iloc[indices]
    values = np.empty((3,len(frame)))
    resume_path=args.output/f'extended_gebco_{args.worker}_progress.npz'
    completed=0
    if cache_valid(resume_path,plan):
        with np.load(resume_path) as saved:
            completed=int(saved['completed']);values[:,:completed]=saved['prediction']
            np.testing.assert_array_equal(saved['indices'],indices[:completed])
    for start in range(completed,len(frame),args.batch_size):
        stop = min(start+args.batch_size,len(frame));batch = frame.iloc[start:stop]
        built = compact_context(predictor._build_context(batch.lat.to_numpy(),batch.lon.to_numpy(),
            batch.depth_m.to_numpy(),table,allowed,return_row_metadata=False,context_query_workers=1))
        with torch.inference_mode():
            for row,k in enumerate(REMOVALS):
                changed,_ = remove_modalities(built,top_ids[:k],len(predictor.modalities))
                pmf = predictor._predict_pmf_built_batch(TARGET,table,compact_context(changed),False)
                values[row,start:stop] = decode_values(table,pmf.astype(np.float64))
        if stop % (args.batch_size*256)==0 or stop==len(frame):
            temp=resume_path.with_suffix('.tmp.npz')
            np.savez_compressed(temp,completed=stop,indices=indices[:stop],prediction=values[:,:stop])
            temp.replace(resume_path);seal(resume_path,plan)
        if start % (args.batch_size*16) == 0:
            print(f'GEBCO removals 6–8: {stop}/{len(frame)}',flush=True)
    assert np.isfinite(values).all()
    path = args.output/f'extended_gebco_{args.worker}.npz'
    np.savez_compressed(path,indices=indices,prediction=values)
    seal(path,plan)


def prepare_maps(args,base):
    path = MAPS/'prediction.npz'
    plan_path = MAPS/'inference_plan.json'
    ready = False
    if path.exists() and plan_path.exists():
        plan = json.loads(plan_path.read_text())
        ready = (plan['base_protocol'] == base
                 and plan['ranking_sha256'] == digest(args.output/'ranking.json')
                 and cache_valid(path,plan))
    if not ready:
        from types import SimpleNamespace
        from plotting.plot_bathymetry_v06_ablation import infer,assemble
        extra = SimpleNamespace(source=args.output,output=MAPS,workers=args.workers,
            devices=args.devices,batch_size=args.batch_size)
        infer(extra);assemble(extra)
    signature = dict(base_protocol=base,source_sha256=digest(path),removal_counts=[2,4])
    destination = args.output/'selected_maps.npz'
    if not cache_valid(destination,signature):
        with np.load(path) as cached:
            np.testing.assert_array_equal(cached['latitude'],base['grid'][0])
            np.testing.assert_array_equal(cached['longitude'],base['grid'][1])
            values = -cached['depth_below_sea_level_m'][[2,4]].reshape(2,-1)
        np.savez_compressed(destination,prediction=values)
        seal(destination,signature)
    (args.output/'selected_maps_protocol.json').write_text(json.dumps(signature,indent=2)+'\n')


def prepare(args):
    from spatial_index_service import launch_configured_node_local_service
    base = json.loads((args.output/'protocol.json').read_text())
    prepare_maps(args,base)
    plan = dict(base_protocol=base,ranking_sha256=digest(args.output/'ranking.json'),
        query_sha256=digest(args.output/'gebco_queries.parquet'),
        worker_implementation=inspect.getsource(worker),removal_counts=list(REMOVALS),workers=args.workers)
    (args.output/'extended_protocol.json').write_text(json.dumps(plan,indent=2)+'\n')
    missing = [i for i in range(args.workers) if not cache_valid(args.output/f'extended_gebco_{i}.npz',plan)]
    print(f'GEBCO removals 6–8: {args.workers-len(missing)}/{args.workers} cached shards',flush=True)
    if not missing:
        return
    service = None
    processes,streams = [],[]
    try:
        config_path = args.output/'inference_config.yaml'
        service = launch_configured_node_local_service(yaml.safe_load(config_path.read_text()),config_path,
            local_rank=0,context_specs_override=(('block',('train','val')),))
        if service is not None:
            service.wait_ready(1800)
        for i in missing:
            stream = (args.output/f'extended_gebco_{i}.log').open('w');streams.append(stream)
            processes.append(subprocess.Popen([sys.executable,'-u','-m','plotting.bathymetry_extended_ablation',
                '--worker',str(i),'--workers',str(args.workers),'--device',f'cuda:{args.devices.split(",")[i]}',
                '--output',str(args.output),'--batch-size',str(args.batch_size)],stdout=stream,stderr=subprocess.STDOUT))
        statuses = [process.wait() for process in processes]
        if any(statuses):
            raise RuntimeError(f'Extended GEBCO worker failures: {statuses}')
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for stream in streams:
            stream.close()
        if service is not None:
            service.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',type=int,required=True)
    parser.add_argument('--workers',type=int,required=True)
    parser.add_argument('--device',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--batch-size',type=int,default=16)
    worker(parser.parse_args())
