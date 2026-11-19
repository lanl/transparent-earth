"""Exclude all four thermal modalities within 10/100 m for paired BHT tests."""
from pathlib import Path
from types import SimpleNamespace
import hashlib,inspect,json,subprocess,sys,argparse
import numpy as np
import pandas as pd
from plotting import evaluate_bht_thermal_radius as thermal
from plotting.global_shmax import ROOT,RUN,CONFIG,digest
OUT=ROOT/'plots/bigbase5/v06_bht_joint_thermal_temperature_exclusions'
WORKERS=8
CASES=[('heldout_10m',False,10.),('heldout_100m',False,100.),('available_10m',True,10.),('available_100m',True,100.)]


def signature():
    return dict(checkpoint=digest(RUN/'best.pt'),config=digest(CONFIG),code=hashlib.sha256((inspect.getsource(worker)+inspect.getsource(thermal.select_outside)+inspect.getsource(thermal.horizontal_m)).encode()).hexdigest(),cases=CASES,workers=WORKERS,excluded_modalities=['bht_temperature',*thermal.THERMAL],distance='horizontal great-circle meters, all depths, <= radius excluded; zero disables radius filtering but still excludes the query temperature',context='32 BHT + 8 per other modality, refill with nearest eligible observations',test='same 30241 configured US BHT test observations')


def worker(i,device=None,workers=8,batch_size=4):
    import torch
    from plotting.analyze_bigbase5_modality_attention import load_predictor
    from plotting.evaluate_bigbase5_benchmarks import select_us_test_rows
    from evaluations.evaluate_bigbase2_benchmarks import configured_target_context_exclusions
    from inference_runtime import decode_values
    torch.set_num_threads(2)
    _,p=load_predictor(SimpleNamespace(config=CONFIG,run_dir=RUN,device=device or f'cuda:{i}',context_splits=('train','val')))
    t=p._table('bht_temperature');q,_=select_us_test_rows(t,pd.read_parquet(t.spec.path));ids=np.arange(len(q))[i::workers];q=q.iloc[ids].reset_index(drop=True)
    excluded=configured_target_context_exclusions(p.config).get(t.name,[]);mids=[j for j,n in enumerate(p.modalities) if n not in excluded]
    original=p._nearest_context_rows;context_rows=p._context_rows
    all_bht=t.rows_for_splits(['train','val','test'],p.dataset.context_split_kind)
    allow=False
    p._context_rows=lambda table,target_id=None:all_bht if allow and table.name==t.name else context_rows(table,target_id)
    predictions=[[] for _ in CASES];pmfs=[[] for _ in CASES];counts=[]
    for start in range(0,len(q),batch_size):
        b=q.iloc[start:start+batch_size];lat=b.lat.to_numpy();lon=b.lon.to_numpy();test_counts=np.zeros((len(b),len(CASES)),dtype=int)
        def nearest(table,target_id,ecef,candidates,k):
            if table.name==t.name:
                if thermal.RADIUS==0 and allow:
                    take=min(len(candidates),k+8)
                    while True:
                        rows=np.asarray(table.nearest_rows_to_points(ecef,candidate_rows=candidates,k=take))
                        bad=((table.lat[rows]==lat[:,None])&(table.lon[rows]==lon[:,None])
                             &(table.depth[rows]==b.depth.to_numpy()[:,None])
                             &(table.values[rows]==b.bottom_hole_temperature.to_numpy()[:,None]))
                        if ((~bad).sum(1)>=k).all():return np.stack([r[~m][:k] for r,m in zip(rows,bad)])
                        if take==len(candidates):raise RuntimeError('Insufficient non-query temperature context')
                        take=min(len(candidates),take*2)
                return table.nearest_rows_to_points(ecef,candidate_rows=candidates,k=k)
            return original(table,target_id,ecef,candidates,k)
        def filtered(table,target_id,ecef,candidates,k):
            if table.name not in (*thermal.THERMAL,t.name):return original(table,target_id,ecef,candidates,k)
            if thermal.RADIUS==0:
                rows=np.asarray(nearest(table,target_id,ecef,candidates,k))
            else:
                rows,_=thermal.select_outside(nearest,table,target_id,ecef,candidates,k,lat,lon)
                assert (thermal.horizontal_m(lat[:,None],lon[:,None],table.lat[rows],table.lon[rows])>thermal.RADIUS).all()
            assert rows.shape==(len(b),k)
            if table.name==t.name:
                test_counts[:,mode]=np.isin(rows,t.test_indices).sum(1)
                if not allow:assert not np.isin(rows,t.test_indices).any()
            return rows
        p._nearest_context_rows=filtered
        for mode,(_,allow,radius) in enumerate(CASES):
            thermal.RADIUS=radius
            built=p._build_context(lat,lon,b.depth.to_numpy(),t,mids,return_row_metadata=True,context_query_workers=1)
            with torch.inference_mode():pmf=p._predict_pmf_built_batch(t.name,t,built,True)
            predictions[mode].extend(decode_values(t,pmf));pmfs[mode].extend(pmf)
        counts.extend(test_counts)
        if start%512==0:print(start,'/',len(q),flush=True)
    np.savez_compressed(OUT/f'worker_{i}.npz',query_index=ids,latitude=q.lat,longitude=q.lon,depth=q.depth,truth=q.bottom_hole_temperature,prediction=np.array(predictions).T,probabilities=np.array(pmfs),test_bht_tokens=np.array(counts))
    (OUT/f'worker_{i}.json').write_text(json.dumps(signature(),indent=2))


def main():
    global OUT,RUN,CONFIG,CASES,WORKERS
    ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int)
    ap.add_argument('--paper-table',action='store_true');ap.add_argument('--run-dir',type=Path,default=RUN)
    ap.add_argument('--config',type=Path,default=CONFIG);ap.add_argument('--output',type=Path,default=OUT)
    ap.add_argument('--devices',default='0,1,2,3,4,5,6,7');ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--force',action='store_true');args=ap.parse_args()
    OUT=args.output;RUN=args.run_dir;CONFIG=args.config;OUT.mkdir(parents=True,exist_ok=True)
    devices=[d.strip() for d in args.devices.split(',') if d.strip()]
    if not devices or args.batch_size<1:ap.error('Provide GPU devices and a positive batch size')
    WORKERS=len(devices)
    if args.paper_table:CASES=[('heldout_none',False,0.),('heldout_10m',False,10.),('available_none',True,0.),('available_10m',True,10.)]
    if args.worker is not None:worker(args.worker,f'cuda:{devices[args.worker]}',len(devices),args.batch_size);return
    from train import load_config
    from spatial_index_service import launch_configured_node_local_service
    sig=json.loads(json.dumps(signature()));missing=[i for i in range(len(devices)) if args.force or not (OUT/f'worker_{i}.npz').exists() or not (OUT/f'worker_{i}.json').exists() or json.loads((OUT/f'worker_{i}.json').read_text())!=sig]
    svc=None;processes=[];logs=[]
    try:
        if missing:
            print('Loading shared context index',flush=True)
            svc=launch_configured_node_local_service(load_config(CONFIG),CONFIG,local_rank=0,context_specs_override=(('block',('train','val')),('block',('train','val','test'))))
            if svc:svc.wait_ready(1800)
        for i in missing:
            f=(OUT/f'gpu_{i}.log').open('w');logs.append(f)
            processes.append(subprocess.Popen([sys.executable,'-u','-m','plotting.evaluate_bht_joint_radius','--worker',str(i),'--run-dir',str(RUN),'--config',str(CONFIG),'--output',str(OUT),'--devices',args.devices,'--batch-size',str(args.batch_size)]+(['--paper-table'] if args.paper_table else []),stdout=f,stderr=subprocess.STDOUT))
        codes=[p.wait() for p in processes]
        if any(codes):raise RuntimeError(codes)
    finally:
        for p in processes:
            if p.poll() is None:p.terminate()
        for p in processes:p.wait()
        for f in logs:f.close()
        if svc:svc.close()
    shards=[np.load(OUT/f'worker_{i}.npz') for i in range(len(devices))];ids=np.concatenate([s['query_index'] for s in shards]);order=np.argsort(ids);np.testing.assert_array_equal(ids[order],np.arange(30241))
    arrays={k:np.concatenate([s[k] for s in shards])[order] for k in ['latitude','longitude','depth','truth','prediction','test_bht_tokens']}
    f=pd.DataFrame({k:arrays[k] for k in ['latitude','longitude','depth','truth']});metrics=[]
    for j,(name,allow,radius) in enumerate(CASES):
        f[name]=arrays['prediction'][:,j];f[name+'_test_bht_tokens']=arrays['test_bht_tokens'][:,j]
        error=f[name]-f.truth;metrics.append(dict(case=name,allow_test_bht=allow,radius_m=radius,count=len(f),mae_c=float(abs(error).mean()),rmse_c=float(np.sqrt((error**2).mean()))))
    f.to_csv(OUT/'predictions.csv',index=False);pd.DataFrame(metrics).to_csv(OUT/'metrics.csv',index=False)
    rows=[]
    for radius in ([0,10] if args.paper_table else [0,10,100]):
        row={'exclusion_radius_m':radius,'count':len(f)}
        for label,folder in [('heldout','v06_bht_thermal_exclusion_10m'),('available','v06_bht_test_context_thermal_exclusions')]:
            if args.paper_table:
                key=f'{label}_none' if radius==0 else f'{label}_{radius}m'
                value=next(m['mae_c'] for m in metrics if m['case']==key)
            elif radius:
                value=next(m['mae_c'] for m in metrics if m['case']==f'{label}_{radius}m')
            else:
                prior=pd.read_csv(ROOT/'plots/bigbase5'/folder/'predictions.csv')
                np.testing.assert_array_equal(prior[['latitude','longitude','depth']].to_numpy(dtype=np.float32),f[['latitude','longitude','depth']].to_numpy(dtype=np.float32))
                np.testing.assert_allclose(prior.truth,f.truth,rtol=0,atol=1e-10)
                value=float(abs(prior.baseline-prior.truth).mean())
            row[label+'_mae_c']=value
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False)
    (OUT/'protocol.json').write_text(json.dumps(sig,indent=2));print(pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=='__main__':main()
