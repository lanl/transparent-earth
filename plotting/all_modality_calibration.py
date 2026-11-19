"""Cached test-set PIT/KS evaluation across a checkpoint's modalities."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Recorded in the manifest; the figure rejects caches computed under another PIT.
PIT_VERSION = 'nonrandomized_atomic_v1'
DEFAULT_OUTPUT = ROOT/'plots/calibration/v06_32_8_2000_nonrandomized_pit'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def seed_for(name, seed):
    return int.from_bytes(hashlib.sha256(f'{seed}:{name}'.encode()).digest()[:4], 'little')


def ks_uniform(pit):
    x = np.sort(np.asarray(pit, dtype=float))
    if not len(x) or not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
        raise ValueError('PIT values must be finite, nonempty, and within [0,1]')
    return float(max(np.max(np.arange(1, len(x)+1)/len(x)-x),
                     np.max(x-np.arange(len(x))/len(x))))


def categorical_pit(probabilities, ids, uniforms):
    cdf = np.cumsum(probabilities, axis=1)
    rows = np.arange(len(ids))
    return np.clip(cdf[rows, ids] - probabilities[rows, ids] +
                   uniforms * probabilities[rows, ids], 0, 1)


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def worker(args):
    import torch
    from types import SimpleNamespace
    from plotting.analyze_bigbase5_modality_attention import load_predictor, build_regular_context
    from evaluations.evaluate_bigbase2_benchmarks import configured_target_context_exclusions, BENCHMARK_SPECS
    from evaluations.evaluate_bigbase4_benchmark_attention import build_cases, build_context
    from evaluations.continuous_pit import cdf_limits, nonrandomized_ks
    from train import load_config
    from value_codecs import CategoricalCodec
    torch.set_num_threads(2)
    cfg, predictor = load_predictor(SimpleNamespace(config=args.output/'inference_config.yaml',
        run_dir=args.run, device=f'cuda:{args.devices.split(",")[args.worker]}', context_splits=('train','val')))
    signature = json.loads((args.output/'manifest.json').read_text())['signature']
    exclusions = configured_target_context_exclusions(cfg)
    names = args.modalities or list(predictor.modalities)
    specs = {s.modality:s for s in BENCHMARK_SPECS}
    for name in names[args.worker::len(args.devices.split(','))]:
        path = args.output/'cache'/f'{name}.json'
        data_path = path.with_suffix('.parquet')
        if path.exists():
            cached = json.loads(path.read_text())
            if cached.get('signature') == signature and cached['status'] != 'error' and (cached['status'] != 'ok' or
                    (data_path.exists() and digest(data_path) == cached.get('cache_sha256'))):
                print(f'[cache] {name}', flush=True)
                continue
        started = time.monotonic()
        table = predictor._table(name)
        categorical = isinstance(table.codec, CategoricalCodec)
        result = dict(modality=name, kind='categorical' if categorical else 'continuous',
                      status='ok', test_pool=0, samples=0, ks_statistic=None, signature=signature)
        try:
            rows = table.rows_for_split('test', 'block')
            rng = np.random.default_rng(seed_for(name, args.seed))
            case = None
            # FORCE has a dedicated external well holdout; other modalities use
            # configured block test rows, falling back to established external cases.
            if name == 'force_lithology' or (not len(rows) and name in specs):
                protocol_path = ROOT/'configs/bigbase5/v05_benchmark_protocol.yaml'
                cases = build_cases(predictor, cfg, load_config(protocol_path), protocol_path,
                    maximum_query_rows=1_000_000_000, selected_keys=[specs[name].key])
                case = cases[0]
                result['test_pool'] = len(case.frame)
                frame = case.frame.iloc[rng.choice(len(case.frame), min(args.samples,len(case.frame)), replace=False)].copy()
                observed = frame[specs[name].target].to_numpy()
                # Benchmark values are in physical units; these two table codecs
                # predict log10 values (the official evaluator uses 10**prediction).
                if name in ('geothermal_gradient', 'heat_flow'):
                    observed = np.log10(observed.astype(float))
                result['cohort'] = case.protocol_variant
            elif len(rows):
                result['test_pool'] = len(rows)
                chosen = rows[rng.choice(len(rows), min(args.samples,len(rows)), replace=False)]
                frame = pd.DataFrame(dict(row_id=chosen,lat=table.lat[chosen],lon=table.lon[chosen],depth=table.depth[chosen]))
                observed = table.values[chosen]
                result['cohort'] = 'configured_block_test'
            else:
                result.update(status='no_test_rows', note='No configured test rows or supported external test cohort')
                atomic_json(path,result)
                continue
            if not len(frame):
                result.update(status='no_test_rows', note='Empty test cohort')
                atomic_json(path,result)
                continue
            probabilities = []
            for start in range(0,len(frame),args.batch_size):
                batch = frame.iloc[start:start+args.batch_size]
                if case is None:
                    built = build_regular_context(predictor,table,batch,exclusions.get(name,[]))
                    metadata = True
                else:
                    built = build_context(predictor,case,batch,context_query_workers=1)
                    metadata = case.use_recorded_context_metadata
                with torch.inference_mode():
                    probabilities.append(predictor._predict_pmf_built_batch(name,table,built,metadata))
                if start % (args.batch_size*32) == 0:
                    print(f'{name}: {min(start+args.batch_size,len(frame))}/{len(frame)}',flush=True)
            pmf = np.concatenate(probabilities).astype(float)
            if not np.isfinite(pmf).all() or (pmf < 0).any() or (pmf.sum(axis=1)<=0).any():
                raise ValueError('Invalid predictive probabilities')
            pmf /= pmf.sum(axis=1,keepdims=True)
            if categorical:
                pit = categorical_pit(pmf,table.codec.encode(observed),rng.random(len(frame)))
                result.update(pit_method='randomized_categorical',
                    note='Depends on codec category order; not directly comparable to continuous PIT KS',
                    category_order=list(table.codec.categories))
            else:
                period = getattr(table.spec,'periodic_period',None)
                if period is not None:
                    observed = np.remainder(observed,period)
                # Zero-width bins are atoms: keep both CDF limits, not one PIT.
                left, right = cdf_limits(pmf,observed,table.codec)
                result['pit_method'] = 'continuous_nonrandomized' if period is None else 'periodic_fixed_origin'
                if period is not None:
                    result['note'] = 'Circular variable: KS depends on the fixed zero-angle origin'
            frame['observed_model_units'] = observed
            if categorical:
                frame['pit'] = pit
                ks = ks_uniform(pit)
            else:
                frame['cdf_left'], frame['cdf_right'] = left, right
                ks = nonrandomized_ks(left,right)
                result['observations_at_atoms'] = int((right > left).sum())
            frame.to_parquet(data_path,index=False)
            result.update(samples=len(frame),ks_statistic=ks,
                cache_sha256=digest(data_path),elapsed_seconds=time.monotonic()-started)
        except Exception as exc:
            result.update(status='error',note=f'{type(exc).__name__}: {exc}')
            print(f'[error] {name}: {exc}',flush=True)
        atomic_json(path,result)
        print(f'[done] {name}: {result["ks_statistic"]}',flush=True)


def summarize(args, signature):
    rows=[]
    for p in sorted((args.output/'cache').glob('*.json')):
        row=json.loads(p.read_text())
        if row.get('signature') == signature and (not args.modalities or row['modality'] in args.modalities):
            rows.append({k:v for k,v in row.items() if k not in ('signature','category_order','cache_sha256')})
    if rows:
        tmp=args.output/'ks_statistics.csv.tmp'
        pd.DataFrame(rows).to_csv(tmp,index=False)
        tmp.replace(args.output/'ks_statistics.csv')
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'runs/bigbase5/v06_4node')
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--samples',type=int,default=2000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--devices',default='0,1,2,3,4,5,6,7')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--modalities',nargs='+')
    p.add_argument('--worker',type=int)
    args=p.parse_args()
    if args.samples<1 or args.batch_size<1: p.error('samples and batch-size must be positive')
    args.run=args.run.resolve();args.output=args.output.resolve();os.chdir(ROOT)
    if args.worker is not None: return worker(args)
    import yaml
    from train import load_config
    from spatial_index_service import launch_configured_node_local_service
    cfg=load_config(args.run/'config.yaml')
    names=[m['name'] for m in cfg['data']['modalities']]
    if args.modalities and set(args.modalities)-set(names): p.error('Unknown modality requested')
    cfg['data']['target_context_points']=32
    cfg['data']['context_points_per_modality']=8
    cfg.setdefault('inference',{})['context_policy']='target_holdout'
    args.output.mkdir(parents=True,exist_ok=True);(args.output/'cache').mkdir(exist_ok=True)
    config_path=args.output/'inference_config.yaml'
    config_text=yaml.safe_dump(cfg,sort_keys=False)
    # Fingerprint checkpoint/code, config contents, and metadata for file resources.
    resources={}
    def scan(value):
        if isinstance(value,dict):
            for v in value.values(): scan(v)
        elif isinstance(value,list):
            for v in value: scan(v)
        elif isinstance(value,str):
            f=Path(value)
            try:
                if f.is_file():
                    st=f.stat();resources[str(f.resolve())]=[st.st_size,st.st_mtime_ns]
            except OSError:
                pass  # A descriptive configuration string need not be a path.
    scan(cfg)
    scan(load_config(ROOT/'configs/bigbase5/v05_benchmark_protocol.yaml'))
    inputs=dict(config=config_text,checkpoint=digest(args.run/'best.pt'),resources=resources,
        samples=args.samples,seed=args.seed,pit_version=PIT_VERSION,code={str(f):digest(ROOT/f) for f in
        ['plotting/all_modality_calibration.py','plotting/inference.py','model.py','data.py',
         'value_codecs.py','evaluations/continuous_pit.py','plotting/analyze_bigbase5_modality_attention.py',
         'evaluations/evaluate_bigbase4_benchmark_attention.py','inference_runtime.py']})
    signature=hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
    config_path.write_text(config_text)
    atomic_json(args.output/'manifest.json',dict(signature=signature,inputs=inputs))
    service=None;processes=[];streams=[]
    try:
        service=launch_configured_node_local_service(cfg,config_path,local_rank=0,
            context_specs_override=(('block',('train','val')),))
        if service: service.wait_ready(cfg['data']['spatial_index']['startup_timeout_seconds'])
        for i in range(len(args.devices.split(','))):
            stream=(args.output/f'gpu-{i}.log').open('w');streams.append(stream)
            command=[sys.executable,'-u','-m','plotting.all_modality_calibration','--worker',str(i),
                '--run',str(args.run),'--output',str(args.output),'--samples',str(args.samples),
                '--seed',str(args.seed),'--devices',args.devices,'--batch-size',str(args.batch_size)]
            if args.modalities: command+=['--modalities',*args.modalities]
            processes.append(subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT))
        while any(proc.poll() is None for proc in processes):
            summarize(args,signature);time.sleep(10)
        rows=summarize(args,signature)
        expected=set(args.modalities or names)
        if any(proc.returncode for proc in processes) or {r['modality'] for r in rows} != expected or any(r['status']=='error' for r in rows):
            raise RuntimeError('Incomplete evaluation; inspect CSV status and gpu logs. Rerun to retry failed modalities.')
        print(args.output/'ks_statistics.csv')
    finally:
        for proc in processes:
            if proc.poll() is None: proc.terminate()
        for proc in processes: proc.wait()
        for stream in streams: stream.close()
        if service: service.close()


if __name__=='__main__': main()
