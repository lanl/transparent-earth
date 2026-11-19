"""Paired V06 US-test evaluation with a horizontal thermal-context exclusion."""
from pathlib import Path
from types import SimpleNamespace
import argparse,hashlib,inspect,json,subprocess,sys
import numpy as np
import pandas as pd
from plotting.global_shmax import ROOT,RUN,CONFIG,digest
ALLOW_TEST_BHT=False
RADIUS=100.0
OUT=ROOT/'plots/bigbase5/v06_bht_thermal_exclusion_100m'
THERMAL=('geothermal_gradient','heat_flow','thermal_conductivity')


def horizontal_m(lat,lon,other_lat,other_lon):
    a,b,c,d=map(np.deg2rad,[np.asarray(lat,dtype=float),np.asarray(lon,dtype=float),np.asarray(other_lat,dtype=float),np.asarray(other_lon,dtype=float)])
    h=np.sin((a-c)/2)**2+np.cos(a)*np.cos(c)*np.sin((b-d)/2)**2
    return 12742000*np.arcsin(np.sqrt(np.clip(h,0,1)))


def select_outside(original,table,target_id,ecef,candidates,k,lat,lon):
    original_rows=np.asarray(original(table,target_id,ecef,candidates,k))
    d=horizontal_m(lat[:,None],lon[:,None],table.lat[original_rows],table.lon[original_rows])
    removed=(d<=RADIUS).sum(1)
    if not removed.any():return original_rows,removed
    take=min(len(candidates),max(32,k*2))
    while True:
        rows=np.asarray(original(table,target_id,ecef,candidates,take))
        keep=horizontal_m(lat[:,None],lon[:,None],table.lat[rows],table.lon[rows])>RADIUS
        if (keep.sum(1)>=k).all():
            result=np.stack([r[m][:k] for r,m in zip(rows,keep)])
            # Leave unaffected queries exactly as selected by the original call.
            result[removed==0]=original_rows[removed==0]
            return result,removed
        if take==len(candidates):raise RuntimeError(f'Insufficient context outside {RADIUS:g} m')
        take=min(len(candidates),take*2)


def modes():
    return ['baseline','exclude_10m','exclude_100m'] if ALLOW_TEST_BHT else ['baseline',f'exclude_{RADIUS:g}m']


def signature():
    return dict(checkpoint=digest(RUN/'best.pt'),config=digest(CONFIG),code=hashlib.sha256((inspect.getsource(worker)+inspect.getsource(select_outside)+inspect.getsource(horizontal_m)).encode()).hexdigest(),radius_m=RADIUS,modalities=THERMAL,context='32+8 target_holdout; refill excluded slots',test='same configured US BHT test rows as paper',modes=modes(),allow_test_bht=ALLOW_TEST_BHT,query_exclusion='same latitude/longitude/depth/value, including exact duplicate records' if ALLOW_TEST_BHT else 'entire BHT test split')


def worker(i):
    global RADIUS
    import torch
    from plotting.analyze_bigbase5_modality_attention import load_predictor
    from plotting.evaluate_bigbase5_benchmarks import select_us_test_rows
    from evaluations.evaluate_bigbase2_benchmarks import configured_target_context_exclusions
    from inference_runtime import decode_values
    torch.set_num_threads(2)
    _,p=load_predictor(SimpleNamespace(config=CONFIG,run_dir=RUN,device=f'cuda:{i}',context_splits=('train','val')))
    t=p._table('bht_temperature');q,_=select_us_test_rows(t,pd.read_parquet(t.spec.path));ids=np.arange(len(q))[i::8];q=q.iloc[ids].reset_index(drop=True)
    excluded=configured_target_context_exclusions(p.config).get(t.name,[]);mids=[j for j,n in enumerate(p.modalities) if n not in excluded]
    original=p._nearest_context_rows;original_context_rows=p._context_rows
    all_bht=t.rows_for_splits(['train','val','test'],p.dataset.context_split_kind)
    if ALLOW_TEST_BHT:
        p._context_rows=lambda table,target_id=None: all_bht if table.name==t.name else original_context_rows(table,target_id)
    records=[];test_counts=[];preds=[[] for _ in modes()];probabilities=[[] for _ in modes()]
    radii=[0.,10.,100.] if ALLOW_TEST_BHT else [0.,RADIUS]
    requested_radius=RADIUS
    for start in range(0,len(q),4):
        b=q.iloc[start:start+4];lat=b.lat.to_numpy();lon=b.lon.to_numpy();removed=np.zeros((len(b),3),dtype=int)
        selected_test=np.zeros(len(b),dtype=int)
        def target_nearest(table,target_id,ecef,candidates,k):
            if not ALLOW_TEST_BHT or table.name!=t.name:return original(table,target_id,ecef,candidates,k)
            take=min(len(candidates),k+8)
            while True:
                rows=np.asarray(table.nearest_rows_to_points(ecef,candidate_rows=candidates,k=take))
                self_mask=((table.lat[rows]==lat[:,None])&(table.lon[rows]==lon[:,None])
                           &(table.depth[rows]==b.depth.to_numpy()[:,None])
                           &(table.values[rows]==b.bottom_hole_temperature.to_numpy()[:,None]))
                if ((~self_mask).sum(1)>=k).all():break
                if take==len(candidates):raise RuntimeError('Insufficient BHT context after excluding query')
                take=min(len(candidates),take*2)
            chosen=np.stack([r[~bad][:k] for r,bad in zip(rows,self_mask)])
            selected_test[:]=np.isin(chosen,t.test_indices).sum(1)
            assert not ((table.lat[chosen]==lat[:,None])&(table.lon[chosen]==lon[:,None])
                        &(table.depth[chosen]==b.depth.to_numpy()[:,None])
                        &(table.values[chosen]==b.bottom_hole_temperature.to_numpy()[:,None])).any()
            return chosen
        def filtered(table,target_id,ecef,candidates,k):
            if table.name not in THERMAL:return target_nearest(table,target_id,ecef,candidates,k)
            rows,n=select_outside(original,table,target_id,ecef,candidates,k,lat,lon)
            removed[:,THERMAL.index(table.name)]=n
            assert (horizontal_m(lat[:,None],lon[:,None],table.lat[rows],table.lon[rows])>RADIUS).all()
            return rows
        batch_records=[]
        for mode,radius in enumerate(radii):
            RADIUS=radius;removed[:]=0
            p._nearest_context_rows=target_nearest if mode==0 else filtered
            built=p._build_context(lat,lon,b.depth.to_numpy(),t,mids,return_row_metadata=True,context_query_workers=1)
            with torch.inference_mode():pmf=p._predict_pmf_built_batch(t.name,t,built,True)
            preds[mode].extend(decode_values(t,pmf));probabilities[mode].extend(pmf)
            batch_records.append(removed.copy())
        records.extend(np.stack(batch_records,axis=1) if ALLOW_TEST_BHT else removed)
        test_counts.extend(selected_test)
        if start%512==0:print(start,'/',len(q),flush=True)
    RADIUS=requested_radius
    np.savez_compressed(OUT/f'worker_{i}.npz',query_index=ids,latitude=q.lat,longitude=q.lon,depth=q.depth,truth=q.bottom_hole_temperature,prediction=np.array(preds).T,probabilities=np.array(probabilities),removed=np.array(records),test_bht_tokens=np.array(test_counts))
    (OUT/f'worker_{i}.json').write_text(json.dumps(signature(),indent=2))


def main():
    global RADIUS,OUT,ALLOW_TEST_BHT
    ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int);ap.add_argument('--radius-m',type=float,default=100);ap.add_argument('--allow-test-bht',action='store_true');args=ap.parse_args()
    if not np.isfinite(args.radius_m) or args.radius_m<=0:ap.error('--radius-m must be positive and finite')
    ALLOW_TEST_BHT=args.allow_test_bht
    RADIUS=args.radius_m;OUT=ROOT/f'plots/bigbase5/v06_bht_thermal_exclusion_{RADIUS:g}m';OUT.mkdir(parents=True,exist_ok=True)
    if ALLOW_TEST_BHT:OUT=ROOT/'plots/bigbase5/v06_bht_test_context_thermal_exclusions';OUT.mkdir(parents=True,exist_ok=True)
    if args.worker is not None:worker(args.worker);return
    from train import load_config
    from spatial_index_service import launch_configured_node_local_service
    sig=signature();sig=json.loads(json.dumps(sig));missing=[i for i in range(8) if not (OUT/f'worker_{i}.npz').exists() or not (OUT/f'worker_{i}.json').exists() or json.loads((OUT/f'worker_{i}.json').read_text())!=sig]
    svc=None;processes=[];logs=[]
    try:
        if missing:
            print('Loading shared context index',flush=True)
            svc=launch_configured_node_local_service(load_config(CONFIG),CONFIG,local_rank=0,context_specs_override=(('block',('train','val')),('block',('train','val','test'))))
            if svc:svc.wait_ready(1800)
        for i in missing:
            f=(OUT/f'gpu_{i}.log').open('w');logs.append(f)
            processes.append(subprocess.Popen([sys.executable,'-u','-m','plotting.evaluate_bht_thermal_radius','--worker',str(i),'--radius-m',str(RADIUS)]+(['--allow-test-bht'] if ALLOW_TEST_BHT else []),stdout=f,stderr=subprocess.STDOUT))
        codes=[p.wait() for p in processes]
        if any(codes):raise RuntimeError(codes)
    finally:
        for p in processes:
            if p.poll() is None:p.terminate()
        for p in processes:p.wait()
        for f in logs:f.close()
        if svc:svc.close()
    shards=[np.load(OUT/f'worker_{i}.npz') for i in range(8)]
    ids=np.concatenate([a['query_index'] for a in shards]);order=np.argsort(ids);np.testing.assert_array_equal(ids[order],np.arange(30241))
    a={k:np.concatenate([s[k] for s in shards])[order] for k in ['latitude','longitude','depth','truth','prediction','removed']}
    frame=pd.DataFrame({k:a[k] for k in ['latitude','longitude','depth','truth']})
    for j,mode in enumerate(modes()):frame[mode]=a['prediction'][:,j]
    for j,n in enumerate(THERMAL):
        if ALLOW_TEST_BHT:
            for m,mode in enumerate(modes()):frame[f'replaced_{n}_{mode}']=a['removed'][:,m,j]
        else:frame['replaced_'+n]=a['removed'][:,j]
    if ALLOW_TEST_BHT:frame['test_bht_tokens']=np.concatenate([s['test_bht_tokens'] for s in shards])[order]
    frame.to_csv(OUT/'predictions.csv',index=False)
    error=np.abs(a['prediction']-a['truth'][:,None]);affected=a['removed'].sum(axis=(1,2))>0 if ALLOW_TEST_BHT else a['removed'].sum(1)>0
    rows=[]
    for label,mask in [('all',np.ones(len(frame),bool)),('affected',affected),('unaffected',~affected)]:
        for j,mode in enumerate(modes()):
            rows.append(dict(cohort=label,mode=mode,count=int(mask.sum()),mae_c=float(error[mask,j].mean()),rmse_c=float(np.sqrt((error[mask,j]**2).mean()))))
    pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False)
    for j in range(1,len(modes())):np.testing.assert_allclose(a['prediction'][~affected,0],a['prediction'][~affected,j],atol=1e-4,rtol=1e-5)
    (OUT/'protocol.json').write_text(json.dumps(sig,indent=2))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=='__main__':main()
