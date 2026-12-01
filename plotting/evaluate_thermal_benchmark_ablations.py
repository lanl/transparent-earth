"""Cached same-well and test-target context ablations for gradient and heat flux."""
from pathlib import Path
from types import SimpleNamespace
import argparse,hashlib,inspect,json,subprocess,sys
import numpy as np
import pandas as pd
from other_models.heat_flow import cohort
from plotting.global_shmax import ROOT,RUN,CONFIG,digest
from plotting import evaluate_bht_thermal_radius as thermal
OUT=ROOT/'plots/bigbase5/v06_gradient_heat_flow_ablations'
KEYS=['geothermal_gradient_colombia','vertical_heat_flux']
CASES=[('heldout_included',False,0),('heldout_excluded',False,10),('available_included',True,0),('available_excluded',True,10)]
PROTOCOL=ROOT/'configs/bigbase5/v05_benchmark_protocol.yaml'


def signature():
    return dict(heat_flow_cohort=cohort.fingerprint(),checkpoint=digest(RUN/'best.pt'),config=digest(CONFIG),protocol=digest(PROTOCOL),code=hashlib.sha256((inspect.getsource(worker)+inspect.getsource(thermal.select_outside)).encode()).hexdigest(),cases=CASES,targets=KEYS,thermal_modalities=['bht_temperature',*thermal.THERMAL],same_well_proxy_m=10,context='32 target train+val or Colombia training subset, 8 other modalities train+val+test; available adds only the benchmark test observations; query and exact duplicates excluded')


def worker(i,device=None):
    import torch
    from train import load_config
    from plotting.analyze_bigbase5_modality_attention import load_predictor
    from evaluations.evaluate_bigbase4_benchmark_attention import build_cases,build_context
    from evaluations.evaluate_bigbase2_benchmarks import BENCHMARK_SPECS
    from plotting.inference import ContextObservationOverride
    from inference_runtime import decode_values
    from scipy.spatial import cKDTree
    torch.set_num_threads(2)
    cfg,p=load_predictor(SimpleNamespace(config=CONFIG,run_dir=RUN,device=device or f'cuda:{i}',context_splits=('train','val')))
    key=KEYS[i//2];case=build_cases(p,cfg,load_config(PROTOCOL),PROTOCOL,maximum_query_rows=100000,selected_keys=[key])[0]
    spec=next(s for s in BENCHMARK_SPECS if s.key==key);full=case.frame.copy();ids=np.arange(len(full))[i%2::2];queries=full.iloc[ids].reset_index(drop=True)
    t=p._table(case.modality);target_id=p.dataset.name_to_id[t.name]
    original=p._nearest_context_rows;original_overrides=dict(case.context_overrides)
    base=original_overrides.get(t.name)
    if base is not None:
        la,lo,dep,val=base.latitudes,base.longitudes,base.depths_m,base.values
        md=base.model_depths_m;text=base.row_text_ids;numeric=base.row_numeric_metadata
    else:
        rows=p._context_rows(t,target_id);la=np.asarray(t.lat[rows]);lo=np.asarray(t.lon[rows]);dep=np.asarray(t.depth[rows]);val=np.asarray(t.values[rows]);md=dep
        text=None if t.row_text_ids is None else np.asarray(t.row_text_ids[rows]);numeric=None if t.row_numeric_metadata is None else np.asarray(t.row_numeric_metadata[rows])
    query_text=case.query_row_text_id
    if query_text is None:query_text=int(p.dataset.row_metadata_resources['fallback_ids'][target_id])
    full_md=full[case.depth].to_numpy() if case.model_query_depth_m is None else np.full(len(full),case.model_query_depth_m)
    available=ContextObservationOverride(latitudes=np.r_[la,full[case.latitude]],longitudes=np.r_[lo,full[case.longitude]],depths_m=np.r_[dep,full[case.depth]],values=np.r_[val,np.log10(full[spec.target])],k=32,exclude_exact_query=False,model_depths_m=np.r_[md,full_md],row_text_ids=None if text is None else np.r_[text,np.full(len(full),query_text)],row_numeric_metadata=None if numeric is None else np.concatenate([numeric,np.full((len(full),numeric.shape[1]),np.nan,dtype=np.float32)]))
    # Availability audit uses the actual baseline context pools.
    audit=[]
    def xyz(lat,lon):
        a=np.deg2rad(lat);b=np.deg2rad(lon);return np.column_stack([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)])
    qxyz=xyz(queries[case.latitude].to_numpy(),queries[case.longitude].to_numpy())
    for name in ['bht_temperature',*thermal.THERMAL]:
        tt=p._table(name)
        if name==t.name and base is not None:aa,bb=base.latitudes,base.longitudes
        else:
            rr=p._context_rows(tt,target_id);aa=np.asarray(tt.lat[rr],dtype=float);bb=np.asarray(tt.lon[rr],dtype=float)
        dist,_=cKDTree(xyz(aa,bb)).query(qxyz);dist=12742000*np.arcsin(np.clip(dist/2,0,1))
        audit.append(dist)
    predictions=[[] for _ in CASES];probabilities=[[] for _ in CASES];added_counts=[]
    for start in range(0,len(queries),4):
        b=queries.iloc[start:start+4];lat=b[case.latitude].to_numpy();lon=b[case.longitude].to_numpy();depth=b[case.depth].to_numpy();truth_log=np.log10(b[spec.target].to_numpy());added=np.zeros((len(b),4),int)
        for mode,(_,allow,radius) in enumerate(CASES):
            thermal.RADIUS=radius
            def filtered(table,tid,ecef,candidates,k):
                if radius==0 or table.name not in ['bht_temperature',*thermal.THERMAL]:return original(table,tid,ecef,candidates,k)
                rows,_=thermal.select_outside(original,table,tid,ecef,candidates,k,lat,lon)
                assert (thermal.horizontal_m(lat[:,None],lon[:,None],table.lat[rows],table.lon[rows])>radius).all()
                return rows
            p._nearest_context_rows=filtered;case.context_overrides=dict(original_overrides)
            override=available if allow else base
            if override is not None:
                ordinary=override.nearest_indices
                def override_nearest(ecef,**kw):
                    if not allow and radius==0:return ordinary(ecef,**kw)
                    k=32;take=min(len(override.values),64)
                    while True:
                        override.k=take
                        try:rows=ordinary(ecef,**kw)
                        finally:override.k=k
                        selected=[]
                        for j,r in enumerate(rows):
                            good=np.ones(len(r),bool)
                            if allow:
                                same=((override.latitudes[r].astype(np.float32)==np.float32(lat[j]))&(override.longitudes[r].astype(np.float32)==np.float32(lon[j]))&(override.depths_m[r].astype(np.float32)==np.float32(depth[j]))&np.isclose(override.values[r],truth_log[j],rtol=0,atol=1e-7))
                                good &= ~same
                            if radius:good &= thermal.horizontal_m(lat[j],lon[j],override.latitudes[r],override.longitudes[r])>radius
                            selected.append(r[good][:k])
                        if all(len(r)==k for r in selected):break
                        if take==len(override.values):raise RuntimeError('Not enough eligible override observations')
                        take=min(len(override.values),take*2)
                    if allow:added[:,mode]=[int((r>=len(val)).sum()) for r in selected]
                    return selected
                override.nearest_indices=override_nearest;case.context_overrides[t.name]=override
            try:
                built=build_context(p,case,b,context_query_workers=1)
                with torch.inference_mode():pmf=p._predict_pmf_built_batch(t.name,t,built,True)
            finally:
                if override is not None:override.nearest_indices=ordinary
            predictions[mode].extend(10**decode_values(t,pmf));probabilities[mode].extend(pmf)
        added_counts.extend(added)
        if start%128==0:print(key,start,'/',len(queries),flush=True)
    np.savez_compressed(OUT/f'worker_{i}.npz',query_index=ids,latitude=queries[case.latitude],longitude=queries[case.longitude],depth=queries[case.depth],truth=queries[spec.target],prediction=np.array(predictions).T,probabilities=np.array(probabilities),nearest_thermal_m=np.array(audit).T,test_context_count=np.array(added_counts))
    (OUT/f'worker_{i}.json').write_text(json.dumps(signature(),indent=2))


def main():
    global RUN,CONFIG,OUT
    ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int);ap.add_argument('--force',action='store_true')
    ap.add_argument('--run-dir',type=Path,default=RUN);ap.add_argument('--config',type=Path,default=CONFIG);ap.add_argument('--output',type=Path,default=OUT);ap.add_argument('--devices',default='0,1,2,3')
    args=ap.parse_args();RUN=args.run_dir;CONFIG=args.config;OUT=args.output;OUT.mkdir(parents=True,exist_ok=True)
    devices=[d.strip() for d in args.devices.split(',') if d.strip()]
    if not devices:ap.error('At least one GPU is required')
    if args.worker is not None:worker(args.worker,f'cuda:{devices[args.worker%len(devices)]}');return
    from train import load_config
    from spatial_index_service import launch_configured_node_local_service
    sig = json.loads(json.dumps(signature()))
    missing = []
    for i in range(4):
        metadata = OUT / f'worker_{i}.json'
        saved = json.loads(metadata.read_text()) if metadata.is_file() else {}
        if i < 2:  # The gradient cohort is independent of the African split.
            saved['heat_flow_cohort'] = sig['heat_flow_cohort']
        if args.force or saved != sig or not (OUT / f'worker_{i}.npz').is_file():
            missing.append(i)
    svc=None;procs=[];logs=[]
    try:
        if missing:
            print('Loading shared context index',flush=True)
            svc=launch_configured_node_local_service(load_config(CONFIG),CONFIG,local_rank=0,context_specs_override=(('block',('train','val')),('block',('train','val','test'))))
            if svc:svc.wait_ready(1800)
        for i in missing:
            f=(OUT/f'gpu_{i}.log').open('w');logs.append(f);procs.append(subprocess.Popen([sys.executable,'-u','-m','plotting.evaluate_thermal_benchmark_ablations','--worker',str(i),'--run-dir',str(RUN),'--config',str(CONFIG),'--output',str(OUT),'--devices',args.devices],stdout=f,stderr=subprocess.STDOUT))
        codes=[p.wait() for p in procs]
        if any(codes):raise RuntimeError(codes)
    finally:
        for p in procs:
            if p.poll() is None:p.terminate()
        for p in procs:p.wait()
        for f in logs:f.close()
        if svc:svc.close()
    allmetrics=[];overlaps=[]
    for ki,key in enumerate(KEYS):
        shards=[np.load(OUT/f'worker_{i}.npz') for i in [ki*2,ki*2+1]];ids=np.concatenate([s['query_index'] for s in shards]);order=np.argsort(ids)
        np.testing.assert_array_equal(ids[order],np.arange(863 if ki==0 else cohort.count()))
        a={k:np.concatenate([s[k] for s in shards])[order] for k in ['latitude','longitude','depth','truth','prediction','nearest_thermal_m','test_context_count']}
        f=pd.DataFrame({k:a[k] for k in ['latitude','longitude','depth','truth']})
        for j,(name,allow,radius) in enumerate(CASES):
            f[name]=a['prediction'][:,j];f[name+'_test_context']=a['test_context_count'][:,j]
            error=a['prediction'][:,j]-a['truth'];mae=float(abs(error).mean());rmse=float(np.sqrt((error**2).mean()))
            allmetrics.append(dict(benchmark=key,case=name,count=len(f),same_well='Included' if radius==0 else 'Excluded',other_test_data='Available' if allow else 'Withheld',mae=mae,rmse=rmse,table_score=mae if ki==0 else rmse))
        for j,name in enumerate(['bht_temperature',*thermal.THERMAL]):
            overlaps.append(dict(benchmark=key,context=name,queries=len(f),within_10m=int((a['nearest_thermal_m'][:,j]<=10).sum()),within_100m=int((a['nearest_thermal_m'][:,j]<=100).sum())))
        f.to_csv(OUT/f'{key}_predictions.csv',index=False)
    pd.DataFrame(allmetrics).to_csv(OUT/'metrics.csv',index=False);pd.DataFrame(overlaps).to_csv(OUT/'overlap.csv',index=False)
    (OUT/'protocol.json').write_text(json.dumps(sig,indent=2));print(pd.DataFrame(allmetrics).to_string(index=False),flush=True)

if __name__=='__main__':main()
