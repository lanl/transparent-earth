"""Stress context attention per token, stratified by indicator origin and quality."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import torch
from evaluations.attention_analysis import capture_query_attention, aggregate_context_attention
from evaluations.evaluate_bigbase2_benchmarks import configured_target_context_exclusions, file_fingerprint
from evaluations.evaluate_bigbase4_benchmark_attention import display_values, short_label, finite_mean
from plotting.analyze_bigbase5_modality_attention import load_predictor
from plotting.analyze_bigbase5_modality_attention import build_regular_context
from spatial_index_service import launch_configured_node_local_service
from train import load_config

ROOT=Path('plots/bigbase5/v04_4node_north_america_stress')

def summarize(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    devices=args.devices.split(',')
    shards=[np.load(args.output/f'worker-{i}.npz') for i in range(len(devices))]
    names=shards[0]['modalities'].tolist()
    for a in shards:np.testing.assert_array_equal(a['modalities'],names)
    ids=np.concatenate([a['row_id'] for a in shards]);order=np.argsort(ids)
    ids=ids[order];share=np.concatenate([a['share'] for a in shards])[order];count=np.concatenate([a['count'] for a in shards])[order]
    assert len(np.unique(ids))==len(ids)
    expected=pd.read_csv(ROOT/'predictions.csv').sort_values('row_id');np.testing.assert_array_equal(ids,expected.row_id)
    assert np.isfinite(share).all() and (share>=0).all()
    np.testing.assert_allclose(share.sum(-1),1,atol=1e-5)
    source=pd.read_parquet('data/parquet/stress_AI_ready.parquet').iloc[ids].reset_index(drop=True)
    for scol,col in [('lat','lat'),('lon','lon'),('depth_m','depth'),('AZI','observed')]:
        np.testing.assert_allclose(source[scol],expected[col],rtol=1e-6)
    frame=expected.reset_index(drop=True).copy();frame['quality']=source.QUALITY.astype(str).str.strip()
    frame['indicator_type']=source.TYPE.astype(str).str.strip();frame['focal_mechanism_derived']=frame.indicator_type.isin(['FMS','FMA','FMF'])
    frame.to_csv(args.output/'queries_with_groups.csv',index=False)
    np.savez_compressed(args.output/'attention.npz',row_id=ids,share=share,count=count,modalities=np.array(names))
    panels=[];rankings=[];display=[];coverage=[]
    for quality in ['All','A','B','C','D','E']:
        for focal in [True,False]:
            mask=(frame.focal_mechanism_derived==focal).to_numpy(copy=True)
            if quality!='All':mask &= (frame.quality==quality).to_numpy()
            s=share[mask];c=count[mask];n=int(mask.sum());group='Focal-mechanism-derived' if focal else 'Other indicators'
            coverage.append(dict(quality=quality,group=group,observations=n,indicator_counts=json.dumps(frame.loc[mask,'indicator_type'].value_counts().to_dict(),sort_keys=True)))
            if not n:panels.append((quality,group,n,[],np.array([])));continue
            per_token=np.divide(s,c[:,None,None,:],out=np.full_like(s,np.nan),where=c[:,None,None,:]>0)
            score=finite_mean(per_token,axis=(0,1,2))
            selected=np.argsort(-np.where(np.isfinite(score),score,-np.inf),kind='stable')[:8].tolist()
            _,values=display_values(s,c,selected,per_token=True)
            labels=[short_label(names[i],target=names[i]=='stress_azi') for i in selected]+['Other']
            panels.append((quality,group,n,labels,values))
            for i,name in enumerate(names):rankings.append(dict(quality=quality,group=group,observations=n,context=name,mean_context_share_per_token_percentage_points=float(score[i]*100),mean_context_share=float(s[...,i].mean()),mean_token_count=float(c[:,i].mean())))
            for name,value in zip([names[i] for i in selected]+['Other'],values):display.append(dict(quality=quality,group=group,observations=n,context=name,mean_context_share_per_token_percentage_points=float(value)))
    pd.DataFrame(rankings).to_csv(args.output/'all_context_weights.csv',index=False)
    pd.DataFrame(display).to_csv(args.output/'displayed_context_weights.csv',index=False)
    pd.DataFrame(coverage).to_csv(args.output/'group_counts.csv',index=False)
    xmax=max(float(np.nanmax(p[4])) for p in panels if len(p[4]))*1.08
    def render(subpanels,rows,cols,filename):
        fig,axes=plt.subplots(rows,cols,figsize=(8*cols,6.5*rows),squeeze=False)
        for ax,(quality,group,n,labels,values) in zip(axes.flat,subpanels):
            ax.set_title(('All qualities' if quality=='All' else f'Quality {quality}')+f' · n = {n:,}\n{group}',fontweight='bold',fontsize=15)
            if not n:
                ax.text(.5,.5,'No observations in this subgroup',transform=ax.transAxes,ha='center');ax.set_axis_off();continue
            ax.barh(np.arange(len(values)),values,color=['#168f79']*(len(values)-1)+['#a7b4b0'],height=.72)
            ax.set_yticks(np.arange(len(labels)),labels,fontsize=12);ax.invert_yaxis()
            ax.set_xlim(0,xmax);ax.set_axisbelow(True);ax.grid(axis='x',linestyle='--',alpha=.25)
            ax.spines[['top','right']].set_visible(False)
            ax.set_xlabel('Mean context share per token\n(percentage points/token)',fontsize=12)
            ax.tick_params(axis='x',labelsize=11)
        fig.suptitle('BigBase5 v04: SHmax Context Attention per Token\nAveraged Across All Layers and Heads',fontsize=20,fontweight='bold',y=.995)
        fig.text(.5,.008,'North America test map sample · 32/8 limits · train-only context · equal query weighting\nActual top eight modalities shown. Gray Other bar = pooled attention per token across omitted modalities; not a ninth-ranked modality.',ha='center',fontsize=11)
        fig.tight_layout(rect=(0,.08 if rows==1 else .055,1,.84 if rows==1 else .91),h_pad=3,w_pad=3)
        fig.savefig(args.output/f'{filename}.png',dpi=190,bbox_inches='tight')
        plt.close(fig)
    abc=[panel for group in ['Focal-mechanism-derived','Other indicators'] for panel in panels if panel[1]==group and panel[0] in ['A','B','C']]
    render(abc,2,3,'stress_attention_per_token_source_and_quality_ABC')
    render(panels[:2],1,2,'stress_attention_per_token_source_overview')
    print(pd.DataFrame(coverage).to_string(index=False),flush=True)
    print('Complete: wrote 6-panel ABC PNG, corrected 2-panel overview PNG, arrays, and CSVs.',flush=True)


def worker(args):
    config,predictor=load_predictor(args);t=predictor._table('stress_azi')
    f=pd.read_csv(ROOT/'predictions.csv').sort_values('row_id').iloc[args.worker::len(args.devices.split(','))].copy()
    ids=f.row_id.to_numpy()
    for col,values in [('lat',t.lat),('lon',t.lon),('depth',t.depth)]:f[col]=values[ids]
    assert np.isin(ids,t.rows_for_split('test','block')).all()
    excluded=configured_target_context_exclusions(config).get('stress_azi',[])
    shares=[];counts=[];maximum_difference=0
    for start in range(0,len(f),args.batch_size):
        b=f.iloc[start:start+args.batch_size];built=build_regular_context(predictor,t,b,excluded)
        with torch.inference_mode():
            reference=predictor._predict_pmf_built_batch(t.name,t,built,True) if start==0 else None
            with capture_query_attention(predictor.model) as capture:
                pmf=predictor._predict_pmf_built_batch(t.name,t,built,True)
            aggregate=aggregate_context_attention(capture.stacked(),built[0],built[1],modality_count=len(predictor.modalities))
        if reference is not None:
            np.testing.assert_allclose(pmf,reference,rtol=2e-4,atol=2e-5)
            maximum_difference=float(np.max(np.abs(pmf-reference)))
        shares.append(aggregate.context_share);counts.append(aggregate.token_count)
        if start%32==0:print(min(start+args.batch_size,len(f)),'/',len(f),flush=True)
    np.savez_compressed(args.output/f'worker-{args.worker}.npz',row_id=ids,share=np.concatenate(shares),count=np.concatenate(counts),modalities=np.array(predictor.modalities),capture_max_probability_difference=maximum_difference)
    print('Completed',len(f),'capture difference',maximum_difference,flush=True)


def observation_study(args):
    """Paired query-metadata intervention with cached attention and PMFs."""
    from modality_catalog import normalize_row_metadata_value, row_metadata_key
    from plotting.inference import _lat_lon_depth_to_ecef
    config = load_config(args.config)
    assert config['inference']['context_policy'] == 'target_holdout'
    assert config['data']['target_context_points'] == 32
    assert config['data']['context_points_per_modality'] == 8
    spec = next(m for m in config['data']['modalities'] if m['name'] == 'stress_azi')
    source = pd.read_parquet(spec['path'])
    selected = source.index[source.ID.eq(args.observation_id)].to_numpy()
    assert len(selected) == 1, 'Expected one WSM record'
    row_id = int(selected[0]); row = source.iloc[row_id]
    assert row.QUALITY == 'C' and row.TYPE == 'FMS', 'Original case must be C/FMS'
    signature = dict(checkpoint=file_fingerprint(args.run_dir/'best.pt'),
        config=file_fingerprint(args.config), source=file_fingerprint(Path(spec['path'])),
        row_metadata=file_fingerprint(Path(config['model']['static_text']['row_metadata']['cache'])),
        observation=args.observation_id, row_id=row_id, query_depth_m=args.query_depth_m, excluded_focal_events=args.exclude_focal_events, cases=['C/FMS','C/FMF','A/FMF','C/BO'],
        context_policy='target_holdout', context_counts=[32,8],
        implementation=file_fingerprint(Path(__file__)),
        other_implementations={name:file_fingerprint(Path(name)) for name in
            ['plotting/inference.py','evaluations/attention_analysis.py','plotting/analyze_bigbase5_modality_attention.py']})
    cache=args.output/'observation_attention.npz'; manifest=args.output/'observation_protocol.json'
    valid=False
    if cache.exists() and manifest.exists():
        saved=json.loads(manifest.read_text());valid=(saved.get('inputs')==signature and saved.get('cache')==file_fingerprint(cache))
    if args.plot_only and not valid:raise ValueError('Missing or invalid observation cache; rerun without --plot-only')
    if not valid:
        service=None if getattr(args,'_predictor',None) is not None else launch_configured_node_local_service(config,args.config,local_rank=0,
            context_specs_override=(('block',('train','val')),('block',('train','val','test'))))
        try:
            if service:service.wait_ready(1800)
            args.context_splits=('train','val')
            predictor=getattr(args,'_predictor',None)
            if predictor is None:_,predictor=load_predictor(args)
            table=predictor._table('stress_azi')
            assert row_id in table.rows_for_split('test','block')
            np.testing.assert_allclose([table.lat[row_id],table.lon[row_id],table.depth[row_id]],[row.lat,row.lon,row.depth_m])
            f=pd.DataFrame(dict(row_id=[row_id],lat=[table.lat[row_id]],lon=[table.lon[row_id]],depth=[table.depth[row_id]]))
            if args.query_depth_m is not None:
                f['depth']=float(args.query_depth_m)
                row=row.copy();row['depth_m']=float(args.query_depth_m)
            excluded=configured_target_context_exclusions(config).get('stress_azi',[])
            # Record the exact source-row selections used by the context builder.
            chosen={}; original=predictor._nearest_context_rows
            blocked={};audit=[]
            if args.exclude_focal_events:
                focal_spec=next(m for m in config['data']['modalities'] if m['name']=='fm_p_azimuth')
                raw=pd.read_parquet(focal_spec['path'])
                removed=raw[raw.EVENT_ID.isin(args.exclude_focal_events)]
                assert set(removed.EVENT_ID.astype(int))==set(args.exclude_focal_events)
                for name,column in [('fm_p_azimuth','P_AZM'),('fm_t_azimuth','T_AZM'),('fm_strike','STRIKE')]:
                    t=predictor._table(name);mask=np.zeros(len(t.lat),dtype=bool)
                    for event in removed.to_dict('records'):
                        if not np.isfinite(event[column]):continue
                        hit=(np.isclose(t.lat,event['lat'],rtol=0,atol=1e-4)&np.isclose(t.lon,event['lon'],rtol=0,atol=1e-4)&np.isclose(t.depth,event['depth_m'],rtol=0,atol=.1)&np.isclose(t.values,event[column],rtol=0,atol=1e-3))
                        assert hit.any(), (name,event['EVENT_ID'])
                        mask |= hit
                        for r in np.flatnonzero(hit):audit.append(dict(event_id=int(event['EVENT_ID']),modality=name,source_row=int(r)))
                    blocked[name]=np.flatnonzero(mask)
                pd.DataFrame(audit).to_csv(args.output/'excluded_focal_rows.csv',index=False)
            def record(t,target_id,query_ecef,candidates,k):
                if t.name in blocked:
                    allowed=candidates[~np.isin(candidates,blocked[t.name])]
                    rows=t.nearest_rows_to_points(query_ecef,allowed,k)
                    assert not np.isin(np.concatenate(rows),blocked[t.name]).any()
                    assert all(len(r)==min(k,len(allowed)) for r in rows)
                else:rows=original(t,target_id,query_ecef,candidates,k)
                chosen[t.name]=np.asarray(rows[0]).copy();return rows
            predictor._nearest_context_rows=record
            try:built=build_regular_context(predictor,table,f,excluded)
            finally:predictor._nearest_context_rows=original
            assert not np.isin(chosen.get('stress_azi',[]),table.rows_for_split('test','block')).any()
            names=list(predictor.modalities); metadata=predictor.dataset.row_metadata_resources
            fields=[field for field in metadata['catalog']['modalities']['stress_azi'] if field['type']!='numeric']
            context_valid=np.all(built[1]>=0,axis=-1) if built[1].ndim==3 else built[1]>=0
            mids=built[0][0,:,-len(names):].argmax(-1)
            qxyz=_lat_lon_depth_to_ecef(f.lat.to_numpy(),f.lon.to_numpy(),f.depth.to_numpy())[0]
            token_rows=[]
            for name,rows in chosen.items():
                mid=names.index(name);slots=np.flatnonzero((mids==mid)&context_valid[0]);assert len(slots)==len(rows)
                t=predictor._table(name)
                xyz=_lat_lon_depth_to_ecef(t.lat[rows],t.lon[rows],t.depth[rows])
                distances=np.linalg.norm(xyz-qxyz,axis=1)/1000
                for slot,r,d in zip(slots,rows,distances):token_rows.append(dict(slot=int(slot),modality=name,source_row=int(r),distance_km=float(d),lat=float(t.lat[r]),lon=float(t.lon[r]),depth_m=float(t.depth[r])))
            pd.DataFrame(token_rows).to_csv(args.output/'context_tokens.csv',index=False)
            arrays=dict(modalities=np.array(names),bin_centers=table.codec.bin_centers,
                observed_azimuth=np.array(float(row.AZI)),latitude=np.array(float(row.lat)),longitude=np.array(float(row.lon)),depth_m=np.array(float(row.depth_m)))
            descriptions={}; differences={}
            for case,quality,typ in [('C_FMS','C','FMS'),('C_FMF','C','FMF'),('A_FMF','A','FMF'),('C_BO','C','BO')]:
                changed=row.copy();changed['QUALITY']=quality;changed['TYPE']=typ
                key=row_metadata_key([normalize_row_metadata_value(changed[field['column']]) for field in fields])
                text_id=metadata['lookup']['stress_azi'][key]
                descriptions[case]=metadata['descriptions'][text_id]
                if case=='C_FMS':assert int(built[4][0])==text_id
                inputs=list(built);inputs[4]=np.array([text_id],dtype=np.int64)
                with torch.inference_mode():
                    reference=predictor._predict_pmf_built_batch(table.name,table,tuple(inputs),True)
                    with capture_query_attention(predictor.model) as capture:
                        pmf=predictor._predict_pmf_built_batch(table.name,table,tuple(inputs),True)
                    attention=capture.stacked()
                    agg=aggregate_context_attention(attention,built[0],built[1],modality_count=len(names))
                np.testing.assert_allclose(reference,pmf,rtol=2e-4,atol=2e-5)
                differences[case]=float(np.max(abs(reference-pmf)))
                weights=attention[:,0,:,:built[0].shape[1]].float().cpu().numpy()
                weights[...,~context_valid[0]]=0
                weights/=weights.sum(-1,keepdims=True)
                arrays[case+'__token_attention']=weights
                arrays[case+'__share']=agg.context_share[0]
                arrays[case+'__counts']=agg.token_count[0]
                arrays[case+'__probabilities']=pmf[0]
                print(case,'mode',float(table.codec.bin_centers[pmf[0].argmax()]),'max probability',float(pmf.max()),flush=True)
            np.savez_compressed(cache,**arrays)
            manifest.write_text(json.dumps(dict(inputs=signature,cache=file_fingerprint(cache),metadata_descriptions=descriptions,
                captured_prediction_max_difference=differences,intervention='Within each depth, only query TYPE and QUALITY change; context tokens and other metadata fixed. Optional depth override recomputes nearest context.',
                distance='3D Earth-centered chord distance including observation depth, km',
                attention='Query-to-context weights normalized over real context keys, averaged over all layers and heads. Not causal attribution.'),indent=2)+'\n')
        finally:
            if service:service.close()
    else:print('Valid observation cache; skipping inference.',flush=True)
    plot_observation(args)


def plot_observation(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(args.output/'observation_attention.npz') as z:
        data={k:z[k].copy() for k in z.files}
    names=data['modalities'].tolist();tokens=pd.read_csv(args.output/'context_tokens.csv')
    cases=['C_FMS','C_FMF','A_FMF','C_BO'];colors={'fm_t_azimuth':'#007f86','fm_p_azimuth':'#d18135','fm_strike':'#825aa4'}
    shares={c:data[c+'__share'].mean(axis=(0,1)) for c in cases}
    # Identical bar ordering and axis limits in both figures.
    top=np.argsort(-np.max(np.stack([shares[c] for c in cases]),axis=0),kind='stable')[:20]
    vmax=max(float(shares[c].max()*100) for c in cases)*1.15
    focal=tokens[tokens.modality.isin(colors)].copy();assert len(focal)>0
    distmax=max(1,float(focal.distance_km.max())*1.1)
    amax=max(float(data[c+'__token_attention'].mean((0,1))[focal.slot].max()*100) for c in cases)*1.18
    pmax=max(float(data[c+'__probabilities'].max()*100) for c in cases)*1.12
    allrows=[]; summaries=[]
    for case in cases:
        score=shares[case];counts=data[case+'__counts'];rank=pd.Series(score).rank(ascending=False,method='min').astype(int)
        per=np.divide(score,counts,out=np.zeros_like(score),where=counts>0)
        for i,name in enumerate(names):allrows.append(dict(case=case,modality=name,rank=int(rank[i]),share_percent=100*float(score[i]),share_per_token_percent=100*float(per[i]),tokens=int(counts[i])))
        tokenweights=data[case+'__token_attention'].mean((0,1))*100
        tokens[case+'_attention_percent']=tokenweights[tokens.slot]
        prob=data[case+'__probabilities'];bins=data['bin_centers'];mode=float(bins[prob.argmax()]);obs=float(data['observed_azimuth'])
        diff=abs(mode-obs)%180;err=min(diff,180-diff)
        summaries.append(dict(case=case,modal_azimuth=mode,recorded_azimuth=obs,modal_angular_difference=err,focal_mechanism_attention_percent=sum(score[names.index(n)]*100 for n in colors)))
        fig=plt.figure(figsize=(18,10),layout='constrained');gs=fig.add_gridspec(2,2,width_ratios=[1.15,1])
        ax=fig.add_subplot(gs[:,0]);distance=fig.add_subplot(gs[0,1]);hist=fig.add_subplot(gs[1,1])
        labels=[names[i] for i in top]
        ax.barh(np.arange(len(top)),score[top]*100,color=[colors.get(n,'#6c8998') for n in labels])
        ax.set_yticks(np.arange(len(top)),labels,fontsize=9);ax.invert_yaxis();ax.set_xlim(0,vmax)
        ax.set_xlabel('Context attention share (%)');ax.set_title('(a) Modality attention — top 20 across the metadata cases',fontsize=12)
        for name,col in colors.items():
            subset=focal[focal.modality.eq(name)]
            distance.scatter(subset.distance_km,tokenweights[subset.slot],s=45,color=col,label=name,alpha=.85,edgecolor='white',linewidth=.4)
        distance.set(xlim=(0,distmax),ylim=(0,amax),xlabel=f'3D distance from {args.observation_id} (km)',ylabel='Attention per context token (%)')
        distance.set_title('(b) Focal-mechanism attention versus distance',fontsize=12)
        distance.legend(fontsize=9,frameon=False)
        hist.bar(bins,prob*100,width=.95,color='#168b78',linewidth=0)
        hist.axvline(obs,color='#bd6336',lw=2,label=f'Recorded azimuth: {obs:g}°')
        hist.axvline(mode,color='#424c60',lw=1.5,ls='--',label=f'Prediction mode: {mode:g}°')
        hist.set(xlim=(0,180),ylim=(0,pmax),xlabel='Maximum horizontal stress azimuth (degrees; 180° periodic)',ylabel='Predicted probability per 1° bin (%)',xticks=np.arange(0,181,30))
        hist.set_title('(c) Predicted azimuth distribution',fontsize=12);hist.legend(fontsize=9,frameon=False)
        for a in (ax,distance,hist):a.spines[['top','right']].set_visible(False);a.grid(axis='x' if a is ax else 'y',alpha=.15);a.set_axisbelow(True)
        title='Recorded metadata: quality C / FMS' if case=='C_FMS' else 'Counterfactual query metadata: quality '+case.replace('_',' / ')
        fig.suptitle(f'{args.observation_id} — {title}\nV06 · {float(data["latitude"]):.2f}°N, {abs(float(data["longitude"])):.2f}°W · depth {float(data["depth_m"])/1000:g} km · 32+8 context\nAttention averaged across all layers and heads; identical context across metadata cases',fontsize=15)
        fig.savefig(args.output/f'{args.observation_id}_{case}.png',dpi=180);plt.close(fig)
    pd.DataFrame(allrows).to_csv(args.output/'modality_attention.csv',index=False)
    tokens.to_csv(args.output/'context_tokens.csv',index=False)
    pd.DataFrame(summaries).to_csv(args.output/'prediction_summary.csv',index=False)
    print(pd.DataFrame(summaries).to_string(index=False),flush=True)


def metadata_cohort(args):
    """Outcome-independent diverse selection followed by paired FMS/C -> BO/C."""
    from modality_catalog import load_configured_row_metadata, normalize_row_metadata_value, row_metadata_key
    from plotting.inference import _lat_lon_depth_to_ecef
    from scipy.spatial import cKDTree
    config=load_config(args.config)
    assert config['inference']['context_policy']=='target_holdout'
    assert config['data']['target_context_points']==32 and config['data']['context_points_per_modality']==8
    spec=next(m for m in config['data']['modalities'] if m['name']=='stress_azi')
    metadata=load_configured_row_metadata(config['model'],config['data']['modalities'],config_path=args.config)
    fields=[f for f in metadata['catalog']['modalities']['stress_azi'] if f['type']!='numeric']
    source=pd.read_parquet(spec['path']);box=spec['test_rectangle']
    pool=source[source.QUALITY.eq('C')&source.TYPE.eq('FMS')&source.lat.between(box['lat_min'],box['lat_max'])&source.lon.between(box['lon_min'],box['lon_max'])&source.ID.ne('wsm161046')].copy()
    pool['row_id']=pool.index
    def key_for(row,typ):
        r=row.copy();r['TYPE']=typ
        return row_metadata_key([normalize_row_metadata_value(r[f['column']]) for f in fields])
    lookup=metadata['lookup']['stress_azi']
    pool['bo_text_id']=[lookup.get(key_for(r,'BO'),-1) for _,r in pool.iterrows()]
    total=len(pool);pool=pool[pool.bo_text_id>=0].copy()
    fm=pd.read_parquet('data/parquet/focal_mechanism_AI_ready.parquet',columns=['EVENT_ID','lat','lon','depth_m','P_AZM']).dropna().drop_duplicates('EVENT_ID')
    fm=fm[(fm.P_AZM>=0)&(fm.P_AZM<=360)&(fm.depth_m>=0)].reset_index(drop=True)
    xyz=_lat_lon_depth_to_ecef(fm.lat.to_numpy(),fm.lon.to_numpy(),fm.depth_m.to_numpy())
    d,idx=cKDTree(xyz).query(_lat_lon_depth_to_ecef(pool.lat.to_numpy(),pool.lon.to_numpy(),pool.depth_m.to_numpy()),k=8)
    pool['nearest_fm_km']=d[:,0]/1000
    pool['nearby_fm_disagreement']=1-np.abs(np.exp(2j*np.deg2rad(fm.P_AZM.to_numpy()[idx])).mean(1))
    features=np.column_stack([pool.lat,pool.lon,np.log1p(pool.depth_m/1000),np.log1p(pool.nearest_fm_km),pool.nearby_fm_disagreement])
    span=np.ptp(features,axis=0);features=(features-features.min(0))/np.where(span>0,span,1)
    features=np.column_stack([features,pd.get_dummies(pool.REGIME.fillna('unknown')).to_numpy(dtype=float)*.7])
    rng=np.random.default_rng(42);chosen=[int(rng.integers(len(pool)))];nearest=np.full(len(pool),np.inf)
    while len(chosen)<min(args.metadata_cohort,len(pool)):
        nearest=np.minimum(nearest,np.sum((features-features[chosen[-1]])**2,axis=1));nearest[chosen]=-1;chosen.append(int(np.argmax(nearest)))
    frame=pool.iloc[chosen].reset_index(drop=True)
    inputs=dict(checkpoint=file_fingerprint(args.run_dir/'best.pt'),config=file_fingerprint(args.config),
        source=file_fingerprint(Path(spec['path'])),focal_source=file_fingerprint(Path('data/parquet/focal_mechanism_AI_ready.parquet')),
        implementation=file_fingerprint(Path(__file__)),row_metadata=file_fingerprint(Path(metadata['cache_path'])),
        selection='Seed 42 farthest-point diversity in scaled latitude, longitude, log depth, log nearest FM distance, eight-event axial P-axis disagreement, and regime; excludes wsm161046; no prediction-based selection',
        eligible_before_metadata=total,eligible_after_metadata=len(pool),ids=frame.ID.tolist(),context='32+8 target_holdout; all context and remaining query metadata fixed')
    cache=args.output/'cohort_predictions_attention.npz';manifest=args.output/'cohort_protocol.json'
    valid=False
    if cache.exists() and manifest.exists():
        saved=json.loads(manifest.read_text());valid=saved.get('inputs')==inputs and saved.get('cache')==file_fingerprint(cache)
    if args.plot_only and not valid:raise ValueError('Invalid cohort cache')
    if not valid:
        frame.to_csv(args.output/'selected_observations.csv',index=False)
        service=launch_configured_node_local_service(config,args.config,local_rank=0,context_specs_override=(('block',('train','val')),('block',('train','val','test'))))
        try:
            if service:service.wait_ready(1800)
            args.context_splits=('train','val');_,predictor=load_predictor(args);t=predictor._table('stress_azi');names=list(predictor.modalities)
            assert np.isin(frame.row_id,t.rows_for_split('test','block')).all()
            np.testing.assert_allclose(t.lat[frame.row_id],frame.lat,rtol=1e-6)
            np.testing.assert_allclose(t.lon[frame.row_id],frame.lon,rtol=1e-6)
            excluded=configured_target_context_exclusions(config).get('stress_azi',[])
            probs={c:[] for c in ['FMS','BO']};shares={c:[] for c in probs};counts=[];maxdiff=0.
            for start in range(0,len(frame),4):
                b=frame.iloc[start:start+4].copy();b['lat']=t.lat[b.row_id];b['lon']=t.lon[b.row_id];b['depth']=t.depth[b.row_id]
                built=build_regular_context(predictor,t,b,excluded)
                for case in probs:
                    changed=list(built)
                    if case=='BO':changed[4]=b.bo_text_id.to_numpy(np.int64)
                    with torch.inference_mode():
                        reference=predictor._predict_pmf_built_batch(t.name,t,tuple(changed),True)
                        with capture_query_attention(predictor.model) as capture:pmf=predictor._predict_pmf_built_batch(t.name,t,tuple(changed),True)
                        agg=aggregate_context_attention(capture.stacked(),built[0],built[1],modality_count=len(names))
                    np.testing.assert_allclose(reference,pmf,rtol=2e-4,atol=2e-5);maxdiff=max(maxdiff,float(abs(reference-pmf).max()))
                    probs[case].append(pmf);shares[case].append(agg.context_share)
                counts.append(agg.token_count);print('Completed paired sites',start+len(b),'/',len(frame),flush=True)
            arrays=dict(modalities=np.array(names),bin_centers=t.codec.bin_centers,row_id=frame.row_id.to_numpy(),counts=np.concatenate(counts))
            for c in probs:arrays[c+'__probabilities']=np.concatenate(probs[c]);arrays[c+'__share']=np.concatenate(shares[c])
            np.savez_compressed(cache,**arrays);manifest.write_text(json.dumps(dict(inputs=inputs,cache=file_fingerprint(cache),capture_max_probability_difference=maxdiff),indent=2)+'\n')
        finally:
            if service:service.close()
    else:print('Using validated cohort cache',flush=True)
    plot_metadata_cohort(args)


def plot_metadata_cohort(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(args.output/'cohort_predictions_attention.npz') as z:data={k:z[k].copy() for k in z.files}
    frame=pd.read_csv(args.output/'selected_observations.csv');names=data['modalities'].tolist();bins=data['bin_centers'];fm=[names.index(n) for n in ['fm_t_azimuth','fm_p_azimuth','fm_strike']]
    for c in ['FMS','BO']:
        p=data[c+'__probabilities'];share=data[c+'__share'].mean((1,2));frame[c+'_mode']=bins[p.argmax(1)]
        frame[c+'_entropy_nats']=-(p*np.log(np.maximum(p,1e-30))).sum(1)
        frame[c+'_fm_share_percent']=100*share[:,fm].sum(1)
        frame[c+'_stress_share_percent']=100*share[:,names.index('stress_azi')]
        widths=[]
        for row in p:
            row=row.astype(float)/row.sum();cdf=np.r_[0,np.cumsum(np.tile(row,2))]
            widths.append(min(np.searchsorted(cdf,cdf[i]+.95)-i for i in range(len(row))))
        frame[c+'_95_arc_degrees']=widths
    delta=(frame.BO_mode-frame.FMS_mode+90)%180-90;frame['mode_shift_degrees']=delta
    for metric in ['entropy_nats','95_arc_degrees','fm_share_percent','stress_share_percent']:frame['change_'+metric]=frame['BO_'+metric]-frame['FMS_'+metric]
    frame.to_csv(args.output/'paired_results.csv',index=False)
    summary={'sites':len(frame),'entropy_increased':int((frame.change_entropy_nats>0).sum()),'median_entropy_change_nats':float(frame.change_entropy_nats.median()),'width_increased':int((frame.change_95_arc_degrees>0).sum()),'median_95_arc_change_degrees':float(frame.change_95_arc_degrees.median()),'fm_attention_decreased':int((frame.change_fm_share_percent<0).sum()),'median_fm_attention_change_pp':float(frame.change_fm_share_percent.median()),'median_absolute_mode_shift_degrees':float(abs(delta).median()),'maximum_absolute_mode_shift_degrees':float(abs(delta).max())}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)
    fig,axs=plt.subplots(2,2,figsize=(14,10),layout='constrained')
    for ax,metric,title,unit in zip(axs.flat[:3],['entropy_nats','95_arc_degrees','fm_share_percent'],['(a) Predictive uncertainty','(b) Shortest arc containing ≥95% probability','(c) Focal-mechanism attention'],['Entropy (nats)','Arc width (degrees; 1° bins)','Context attention share (%)']):
        x=frame['FMS_'+metric];y=frame['BO_'+metric];lo=min(x.min(),y.min());hi=max(x.max(),y.max());pad=max((hi-lo)*.07,.01)
        ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad],color='.6',ls='--',lw=1)
        sc=ax.scatter(x,y,c=frame.depth_m/1000,cmap='viridis',s=45,edgecolor='white',lw=.5)
        ax.set(xlim=(lo-pad,hi+pad),ylim=(lo-pad,hi+pad),xlabel='FMS/C — '+unit,ylabel='BO/C — '+unit,title=title)
    fig.colorbar(sc,ax=list(axs.flat[:3]),label='Observation depth (km)',shrink=.65)
    ax=axs[1,1];order=np.argsort(abs(delta));ax.barh(np.arange(len(frame)),delta.iloc[order],color='#168b78');ax.set_yticks(np.arange(len(frame)),frame.ID.iloc[order],fontsize=7);ax.axvline(0,color='.6',lw=.7);ax.set(xlabel='BO/C − FMS/C mode (degrees; shortest signed rotation)',title='(d) Predicted orientation shifts')
    fig.suptitle(f'V06: FMS/C → BO/C at {len(frame)} diverse North American test locations\nOnly indicator type changed; 32+8 target-holdout context fixed within each pair',fontsize=15)
    fig.savefig(args.output/'metadata_cohort_summary.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(4,6,figsize=(20,12),layout='constrained')
    for i,ax in enumerate(axs.flat):
        if i>=len(frame):ax.set_visible(False);continue
        r=frame.iloc[i]
        for c,col in [('FMS','#168b78'),('BO','#c87a32')]:ax.plot(bins,data[c+'__probabilities'][i]*100,color=col,label=c+'/C',lw=1.3)
        ax.axvline(r.AZI,color='.5',ls=':',lw=1)
        ax.set(xlim=(0,180),title=f'{r.ID} · {r.REGIME}\n{r.lat:.1f}°, {r.lon:.1f}° · {r.depth_m/1000:g} km',xticks=[0,60,120,180]);ax.tick_params(labelsize=8)
        if i%6==0:ax.set_ylabel('Probability per 1° bin (%)')
        if i>=18:ax.set_xlabel('SHmax azimuth (degrees)')
        if i==0:ax.legend(fontsize=8,frameon=False)
    fig.suptitle('FMS/C versus BO/C prediction distributions — all selected locations\nDotted line: recorded FMS azimuth; BO curves are metadata counterfactuals, not observed borehole measurements',fontsize=15)
    fig.savefig(args.output/'metadata_cohort_distributions.png',dpi=180);plt.close(fig)


def cohort_distance_study(args):
    """Capture per-token attention and exact context distances for the saved cohort."""
    from plotting.inference import _lat_lon_depth_to_ecef
    config=load_config(args.config)
    source=args.output/'selected_observations.csv';frame=pd.read_csv(source)
    prior=json.loads((args.output/'cohort_protocol.json').read_text())
    assert prior['inputs']['checkpoint']['sha256']==file_fingerprint(args.run_dir/'best.pt')['sha256']
    assert prior['inputs']['config']['sha256']==file_fingerprint(args.config)['sha256']
    assert config['inference']['context_policy']=='target_holdout'
    focal=['fm_t_azimuth','fm_p_azimuth','fm_strike']
    sig=dict(checkpoint=file_fingerprint(args.run_dir/'best.pt'),config=file_fingerprint(args.config),queries=file_fingerprint(source),
        implementation=file_fingerprint(Path(__file__)),cases=['FMS','BO'],distance='3D ECEF chord distance in km',
        attention='Mean over all layers and heads; normalized over all real context tokens; summed by focal context coordinates for plotting')
    dest=args.output/'focal_attention_by_distance.csv';manifest=args.output/'focal_distance_protocol.json'
    valid=False
    if dest.exists() and manifest.exists():
        saved=json.loads(manifest.read_text())
        actual=saved.get('inputs',{});expected=sig
        if args.plot_only:
            # Explicit plot-only mode permits plotting-code edits; verify data/model provenance.
            actual={k:v for k,v in actual.items() if k!='implementation'}
            expected={k:v for k,v in expected.items() if k!='implementation'}
        valid=actual==expected and saved.get('csv')==file_fingerprint(dest)
    if args.plot_only and not valid:raise ValueError('Missing or invalid focal-distance cache')
    if not valid:
        service=launch_configured_node_local_service(config,args.config,local_rank=0,context_specs_override=(('block',('train','val')),('block',('train','val','test'))))
        records=[];maxdiff=0.
        try:
            if service:service.wait_ready(1800)
            args.context_splits=('train','val');_,p=load_predictor(args);t=p._table('stress_azi');names=list(p.modalities)
            assert np.isin(frame.row_id,t.rows_for_split('test','block')).all()
            with np.load(args.output/'cohort_predictions_attention.npz') as z:
                np.testing.assert_array_equal(frame.row_id,z['row_id']);reference={c:z[c+'__probabilities'].copy() for c in ['FMS','BO']}
            exclusions=configured_target_context_exclusions(config).get('stress_azi',[])
            for start in range(0,len(frame),4):
                b=frame.iloc[start:start+4].copy();ids=b.row_id.to_numpy()
                for col,values in [('lat',t.lat),('lon',t.lon),('depth',t.depth)]:b[col]=values[ids]
                chosen={};original=p._nearest_context_rows
                def record(table,*pos,**kw):
                    rows=original(table,*pos,**kw)
                    if table.name in focal:chosen[table.name]=[np.asarray(r).copy() for r in rows]
                    return rows
                p._nearest_context_rows=record
                try:built=build_regular_context(p,t,b,exclusions)
                finally:p._nearest_context_rows=original
                valid_tokens=built[1]>=0
                if valid_tokens.ndim==3:valid_tokens=valid_tokens.all(-1)
                mids=built[0][...,-len(names):].argmax(-1)
                qxyz=_lat_lon_depth_to_ecef(b.lat.to_numpy(),b.lon.to_numpy(),b.depth.to_numpy())
                weights={}
                for case in ['FMS','BO']:
                    changed=list(built)
                    if case=='BO':changed[4]=b.bo_text_id.to_numpy(np.int64)
                    with torch.inference_mode():
                        with capture_query_attention(p.model) as capture:pmf=p._predict_pmf_built_batch(t.name,t,tuple(changed),True)
                        att=capture.stacked()[...,:built[0].shape[1]].float().cpu().numpy()
                    np.testing.assert_allclose(pmf,reference[case][start:start+len(b)],rtol=2e-4,atol=2e-5)
                    maxdiff=max(maxdiff,float(abs(pmf-reference[case][start:start+len(b)]).max()))
                    att=np.where(valid_tokens[None,:,None,:],att,0);att/=att.sum(-1,keepdims=True)
                    weights[case]=att.mean((0,2))*100
                for j,(_,r) in enumerate(b.iterrows()):
                    for name in focal:
                        table=p._table(name);rows=chosen[name][j];slots=np.flatnonzero((mids[j]==names.index(name))&valid_tokens[j]);assert len(rows)==len(slots)
                        xyz=_lat_lon_depth_to_ecef(table.lat[rows],table.lon[rows],table.depth[rows]);dist=np.linalg.norm(xyz-qxyz[j],axis=1)/1000
                        for row,slot,d in zip(rows,slots,dist):records.append(dict(ID=r.ID,query_row_id=int(r.row_id),query_depth_km=float(r.depth/1000),modality=name,context_row_id=int(row),context_lat=float(table.lat[row]),context_lon=float(table.lon[row]),context_depth_m=float(table.depth[row]),distance_km=float(d),FMS_attention_percent=float(weights['FMS'][j,slot]),BO_attention_percent=float(weights['BO'][j,slot])))
                print('Distance attention:',start+len(b),'/',len(frame),flush=True)
            pd.DataFrame(records).to_csv(dest,index=False)
            manifest.write_text(json.dumps(dict(inputs=sig,csv=file_fingerprint(dest),max_probability_difference_from_cohort=maxdiff),indent=2)+'\n')
        finally:
            if service:service.close()
    plot_cohort_distances(args)


def plot_cohort_distances(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    raw=pd.read_csv(args.output/'focal_attention_by_distance.csv')
    prior=pd.read_csv(args.output/'paired_results.csv').set_index('ID')
    for case in ['FMS','BO']:
        totals=raw.groupby('ID')[case+'_attention_percent'].sum()
        np.testing.assert_allclose(totals,prior.loc[totals.index,case+'_fm_share_percent'],rtol=2e-5,atol=2e-5)
    edges=np.array([0,.1,.3,1,3,10,30,100,300,1000,3000,10000,20000],dtype=float)
    raw['distance_bin']=pd.cut(raw.distance_km,edges,right=False,labels=False)
    assert raw.distance_bin.notna().all()
    # Pool all three focal modalities, with equal weight per represented site.
    site=raw.groupby(['ID','distance_bin'],as_index=False).agg(
        FMS_attention_percent=('FMS_attention_percent','mean'),BO_attention_percent=('BO_attention_percent','mean'),tokens=('context_row_id','size'))
    grouped=site.groupby(['distance_bin'],as_index=False).agg(
        FMS_mean_attention_percent=('FMS_attention_percent','mean'),BO_mean_attention_percent=('BO_attention_percent','mean'),sites=('ID','nunique'),tokens=('tokens','sum'))
    grouped['bin_left_km']=edges[grouped.distance_bin.to_numpy(dtype=int)]
    grouped['bin_right_km']=edges[grouped.distance_bin.to_numpy(dtype=int)+1]
    grouped['plot_distance_km']=np.where(grouped.bin_left_km==0,grouped.bin_right_km/2,np.sqrt(grouped.bin_left_km*grouped.bin_right_km))
    grouped.to_csv(args.output/'focal_attention_distance_bins.csv',index=False)
    plt.rcParams.update({'font.size':11,'axes.titlesize':13})
    fig,ax=plt.subplots(figsize=(9,5.5),layout='constrained')
    ax.plot(grouped.plot_distance_km,grouped.FMS_mean_attention_percent,
            color='#087f86',marker='o',ms=5,lw=2,
            label='P-axis, T-axis and strike combined')
    ax.set_xscale('symlog',linthresh=1);ax.set_xlim(0,float(grouped.plot_distance_km.max())*1.25)
    ax.set_ylim(bottom=0);ax.set_xlabel('3D distance (km; linear below 1 km, logarithmic above)')
    ax.set_ylabel('Mean attention per focal-mechanism token (%)')
    ax.set_title('Focal-mechanism attention versus distance\n24 stress locations · original single-focal-mechanism metadata · quality C',fontweight='bold')
    ax.legend(frameon=False,fontsize=9,loc='upper right')
    ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.18)
    fig.get_layout_engine().set(rect=(0,.07,1,.93))
    fig.text(.5,.025,'Mean within each site/distance bin, then across represented sites. Site coverage varies by bin.\nAttention averaged over all layers and heads; normalized over all valid context tokens.',ha='center',fontsize=9)
    fig.savefig(args.output/'focal_attention_by_distance.png',dpi=300);plt.close(fig)
    print(grouped[['bin_left_km','bin_right_km','sites','tokens','FMS_mean_attention_percent','BO_mean_attention_percent']].to_string(index=False),flush=True)
    print('Wrote',args.output/'focal_attention_by_distance.png',flush=True)


def focal_pair_study(args):
    """Original recorded-metadata queries with event-resolved focal attention."""
    import inspect
    from inference_runtime import decode_values
    from plotting.inference import _lat_lon_depth_to_ecef
    config=load_config(args.config)
    assert config['inference']['context_policy']=='target_holdout'
    assert config['data']['target_context_points']==32 and config['data']['context_points_per_modality']==8
    stress_path=Path(next(m['path'] for m in config['data']['modalities'] if m['name']=='stress_azi'))
    focal_path=Path(next(m['path'] for m in config['data']['modalities'] if m['name']=='fm_p_azimuth'))
    source=pd.read_parquet(stress_path);source['row_id']=np.arange(len(source))
    frame=source.set_index('ID').loc[args.focal_pair].reset_index()
    assert len(frame)==2 and frame.ID.nunique()==2
    sig=dict(checkpoint=file_fingerprint(args.run_dir/'best.pt'),config=file_fingerprint(args.config),
        stress=file_fingerprint(stress_path),focal=file_fingerprint(focal_path),IDs=args.focal_pair,
        implementation=inspect.getsource(focal_pair_study),
        dependencies={p:file_fingerprint(Path(p)) for p in ['plotting/inference.py','inference_runtime.py','evaluations/attention_analysis.py','plotting/analyze_bigbase5_modality_attention.py']})
    manifest=args.output/'pair_protocol.json'
    if manifest.exists():
        saved=json.loads(manifest.read_text())
        if saved['inputs']==sig and all(file_fingerprint(args.output/name)==fp for name,fp in saved['outputs'].items()):
            print('Pair attention cache hit',flush=True)
            print(pd.read_csv(args.output/'event_attention.csv').to_string(index=False),flush=True);return
    if args.plot_only:raise ValueError('Pair attention cache missing or invalid')
    service=launch_configured_node_local_service(config,args.config,local_rank=0,
        context_specs_override=(('block',('train','val')),('block',('train','val','test'))))
    try:
        if service:service.wait_ready(1800)
        args.context_splits=('train','val');_,p=load_predictor(args);t=p._table('stress_azi');names=list(p.modalities)
        ids=frame.row_id.to_numpy();assert np.isin(ids,t.rows_for_split('test','block')).all()
        for col,values in [('lat',t.lat),('lon',t.lon),('depth',t.depth)]:frame[col]=values[ids]
        chosen={};original=p._nearest_context_rows
        def record(table,*pos,**kw):
            rows=original(table,*pos,**kw)
            chosen[table.name]=[np.asarray(r).copy() for r in rows]
            return rows
        p._nearest_context_rows=record
        try:built=build_regular_context(p,t,frame,configured_target_context_exclusions(config).get('stress_azi',[]))
        finally:p._nearest_context_rows=original
        for rows in chosen.get('stress_azi',[]):assert not np.isin(rows,t.rows_for_split('test','block')).any()
        with torch.inference_mode():
            reference=p._predict_pmf_built_batch(t.name,t,built,True)
            with capture_query_attention(p.model) as capture:pmf=p._predict_pmf_built_batch(t.name,t,built,True)
            att=capture.stacked()[...,:built[0].shape[1]].float().cpu().numpy()
        np.testing.assert_allclose(pmf,reference,rtol=2e-4,atol=2e-5)
        valid=built[1]>=0
        if valid.ndim==3:valid=valid.all(-1)
        att=np.where(valid[None,:,None,:],att,0);att/=att.sum(-1,keepdims=True)
        weights=att.mean((0,2))*100
        np.testing.assert_allclose(weights.sum(-1),100,atol=1e-4)
        mids=built[0][...,-len(names):].argmax(-1)
        focal=pd.read_parquet(focal_path)
        records=[];modality_records=[]
        qxyz=_lat_lon_depth_to_ecef(frame.lat.to_numpy(),frame.lon.to_numpy(),frame.depth.to_numpy())
        targets={'fm_p_azimuth':'P_AZM','fm_t_azimuth':'T_AZM','fm_strike':'STRIKE'}
        for j,r in enumerate(frame.itertuples()):
            for name in names:
                slots=np.flatnonzero((mids[j]==names.index(name))&valid[j])
                modality_records.append(dict(ID=r.ID,modality=name,attention_percent=float(weights[j,slots].sum()),tokens=len(slots)))
            for name,col in targets.items():
                table=p._table(name);rows=chosen[name][j];slots=np.flatnonzero((mids[j]==names.index(name))&valid[j]);assert len(rows)==len(slots)
                xyz=_lat_lon_depth_to_ecef(table.lat[rows],table.lon[rows],table.depth[rows]);dist=np.linalg.norm(xyz-qxyz[j],axis=1)/1000
                for row,slot,d in zip(rows,slots,dist):
                    matches=focal[np.isclose(focal.lat,table.lat[row],rtol=0,atol=1e-4)&np.isclose(focal.lon,table.lon[row],rtol=0,atol=1e-4)&np.isclose(focal.depth_m,table.depth[row],rtol=0,atol=.1)&np.isclose(focal[col],table.values[row],rtol=0,atol=1e-3)]
                    events=matches.EVENT_ID.unique()
                    assert len(events)==1, f'Ambiguous focal event: {name}, {row}, {events}'
                    records.append(dict(ID=r.ID,query_event_id=int(r.ISC_ID),event_id=int(events[0]),modality=name,slot=int(slot),context_row_id=int(row),
                        lat=float(table.lat[row]),lon=float(table.lon[row]),depth_m=float(table.depth[row]),azimuth=float(table.values[row]),
                        distance_km=float(d),attention_percent=float(weights[j,slot])))
        tokens=pd.DataFrame(records);tokens.to_csv(args.output/'focal_token_attention.csv',index=False)
        pd.DataFrame(modality_records).to_csv(args.output/'modality_attention.csv',index=False)
        event=tokens.groupby(['ID','query_event_id','event_id'],as_index=False).attention_percent.sum()
        event['share_of_focal_attention_percent']=100*event.attention_percent/event.ID.map(tokens.groupby('ID').attention_percent.sum())
        event.to_csv(args.output/'event_attention.csv',index=False)
        frame['prediction']=decode_values(t,pmf)
        paper=pd.read_csv('plots/stress_figure/v06_32_8_target_holdout/predictions.csv').set_index('ID')
        np.testing.assert_allclose(frame.prediction,paper.loc[frame.ID,'prediction'],rtol=1e-5,atol=1e-3)
        frame[['ID','row_id','ISC_ID','lat','lon','depth','AZI','prediction']].to_csv(args.output/'predictions.csv',index=False)
        np.savez_compressed(args.output/'attention.npz',probabilities=pmf,attention=att,valid=valid,modality_ids=mids,modalities=np.array(names),row_id=ids,bin_centers=t.codec.bin_centers)
        output_names=['focal_token_attention.csv','modality_attention.csv','event_attention.csv','predictions.csv','attention.npz']
        manifest.write_text(json.dumps(dict(inputs=sig,outputs={name:file_fingerprint(args.output/name) for name in output_names},
            attention='Percent of all real context attention, excluding query self-attention; averaged over all layers/heads; event sum across P/T/strike tokens',
            capture_max_probability_difference=float(np.max(abs(pmf-reference)))),indent=2)+'\n')
        print(event.to_string(index=False),flush=True)
    finally:
        if service:service.close()


def plot_focal_pair_layers(args):
    """Replot cached query-to-context attention, retaining layer/head resolution."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    cache=np.load(args.output/'attention.npz')
    attention=cache['attention']*100
    predictions=pd.read_csv(args.output/'predictions.csv').set_index('row_id').loc[cache['row_id']]
    tokens=pd.read_csv(args.output/'focal_token_attention.csv')
    np.testing.assert_allclose(attention.sum(-1),100,atol=1e-4)
    records=[]
    for j,query in enumerate(predictions.itertuples()):
        for token in tokens[tokens.ID==query.ID].itertuples():
            relation='Own event' if token.event_id==int(query.ISC_ID) else ('Nearby event' if token.event_id in predictions.ISC_ID.values else 'Other focal mechanisms')
            values=attention[:,j,:,token.slot]
            np.testing.assert_allclose(values.mean(),token.attention_percent,atol=1e-5)
            for layer in range(values.shape[0]):
                for head in range(values.shape[1]):
                    records.append(dict(ID=query.ID,layer=layer+1,head=head+1,event_id=token.event_id,
                        relation=relation,modality=token.modality,attention_percent=float(values[layer,head])))
    detail=pd.DataFrame(records)
    detail.to_csv(args.output/'layer_head_focal_attention.csv',index=False)
    means=detail.groupby(['ID','layer','event_id','relation','modality'],as_index=False).attention_percent.mean()
    means.to_csv(args.output/'layer_focal_attention.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True,sharey='row',layout='constrained')
    colors={'Own event':'#8054a6','Nearby event':'#d98430','Other focal mechanisms':'#8b9299'}
    modality_colors={'fm_p_azimuth':'#22799c','fm_t_azimuth':'#128a79','fm_strike':'#b26840'}
    layers=np.arange(1,attention.shape[0]+1)
    for j,query in enumerate(predictions.itertuples()):
        frame=means[means.ID==query.ID]
        totals=frame.groupby(['layer','relation']).attention_percent.sum()
        for relation,color in colors.items():
            axes[0,j].plot(layers,[totals.get((layer,relation),0) for layer in layers],color=color,marker='o',lw=2,label=relation)
        axes[0,j].set_title(f'{query.ID}\nObserved {query.AZI:.0f}° · predicted {query.prediction:.1f}°',fontweight='bold')
        for modality,color in modality_colors.items():
            for relation,style in [('Own event','-'),('Nearby event','--')]:
                subset=frame[(frame.modality==modality)&(frame.relation==relation)].set_index('layer')
                axes[1,j].plot(layers,subset.attention_percent.reindex(layers,fill_value=0),color=color,ls=style,lw=2,marker='o' if style=='-' else None)
        for ax in axes[:,j]:
            ax.set_xticks(layers);ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2)
            ax.spines[['top','right']].set_visible(False)
        axes[1,j].set_xlabel('Transformer layer (input → output)')
    axes[0,0].set_ylabel('Event attention (% of all context)')
    axes[1,0].set_ylabel('Component attention (% of all context)')
    axes[0,0].legend(frameon=False,fontsize=9)
    handles=[Line2D([0],[0],color=c,lw=2,label=n) for n,c in zip(['P-axis','T-axis','Strike'],modality_colors.values())]
    handles += [Line2D([0],[0],color='black',lw=2,ls=s,label=r) for r,s in [('Own event','-'),('Nearby event','--')]]
    axes[1,0].legend(handles=handles,frameon=False,fontsize=9,ncol=2)
    fig.suptitle('How focal-mechanism attention changes through V06',fontsize=16,fontweight='bold')
    fig.savefig(args.output/'focal_attention_by_layer.png',dpi=250)
    plt.close(fig)
    print(means.groupby(['ID','layer','relation']).attention_percent.sum().unstack().to_string())


def compare_focal_pair_breakout(args):
    """Compare cached single-observation counterfactuals against the pair baseline."""
    from pathlib import Path
    import numpy as np,pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=args.output
    original=np.load(root/'attention.npz');pred=pd.read_csv(root/'predictions.csv');fm=pd.read_csv(root/'focal_token_attention.csv')
    results=[];events=[];layers=[]
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for j,ID in enumerate(pred.ID):
     d=Path(f'plots/bigbase5/v06_{ID}_metadata_attention');a=np.load(d/'observation_attention.npz');tokens=pd.read_csv(d/'context_tokens.csv')
     np.testing.assert_allclose(a['C_FMS__probabilities'],original['probabilities'][j],atol=2e-5,rtol=2e-4)
     bins=a['bin_centers']; names=a['modalities'].tolist()
     for case,label,color in [('C_FMS','Single focal mechanism','#128a79'),('C_BO','Borehole breakout','#55565a')]:
      p=a[case+'__probabilities'];angles=bins*2*np.pi/180
      mean=np.arctan2(p@np.sin(angles),p@np.cos(angles))*180/(2*np.pi)%180
      cdf=np.r_[0,np.cumsum(np.tile(p,2))];width=min(np.searchsorted(cdf,cdf[i]+.95)-i for i in range(len(p)))
      share=a[case+'__share'].mean((0,1))*100
      results.append(dict(ID=ID,case=case,mean_azimuth=mean,mode_azimuth=bins[p.argmax()],arc95_degrees=width,entropy_nats=-np.sum(p*np.log(np.maximum(p,1e-30))),focal_attention_percent=sum(share[names.index(n)] for n in ['fm_p_azimuth','fm_t_azimuth','fm_strike']),stress_attention_percent=share[names.index('stress_azi')]))
      axes[0,j].plot(bins,p*100,color=color,label=label,lw=2)
      for r in fm[fm.ID==ID].itertuples():
       slot=tokens[(tokens.modality==r.modality)&(tokens.source_row==r.context_row_id)].slot
       assert len(slot)==1
       v=a[case+'__token_attention'][:,:,slot.iloc[0]]*100
       events.append(dict(ID=ID,case=case,event_id=r.event_id,modality=r.modality,attention_percent=v.mean()))
       if r.event_id==int(pred.ISC_ID.iloc[j]):
        for k,value in enumerate(v.mean(1)):layers.append(dict(ID=ID,case=case,layer=k+1,modality=r.modality,attention_percent=value))
     axes[0,j].axvline(pred.AZI.iloc[j],color='#b26840',ls=':',label='Observed SHmax')
     axes[0,j].set(title=ID,xlabel='SHmax azimuth (°)',ylabel='Probability per 1° bin (%)',xlim=(0,180))
     axes[0,j].legend(frameon=False,fontsize=9)
     for modality,color in [('fm_p_azimuth','#22799c'),('fm_t_azimuth','#128a79'),('fm_strike','#b26840')]:
      for case,style in [('C_FMS','-'),('C_BO','--')]:
       f=pd.DataFrame(layers);f=f[(f.ID==ID)&(f.case==case)&(f.modality==modality)]
       axes[1,j].plot(f.layer,f.attention_percent,color=color,ls=style,label=modality.replace('fm_','').replace('_azimuth','-axis')+' '+case[2:])
     axes[1,j].set(xlabel='Transformer layer',ylabel='Own-event attention (% of all context)',ylim=(0,None))
     axes[1,j].legend(frameon=False,fontsize=8,ncol=2)
     for ax in axes[:,j]:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
    fig.suptitle('Changing only measurement type: focal mechanism → borehole breakout',fontsize=14)
    fig.savefig(root/'fms_vs_bo_predictions_attention.png',dpi=220)
    pd.DataFrame(results).to_csv(root/'fms_vs_bo_summary.csv',index=False)
    pd.DataFrame(events).to_csv(root/'fms_vs_bo_event_attention.csv',index=False)
    pd.DataFrame(layers).to_csv(root/'fms_vs_bo_layer_attention.csv',index=False)
    print(pd.DataFrame(results).to_string(index=False))
    print(pd.DataFrame(events).groupby(['ID','case','event_id']).attention_percent.sum().to_string())


def plot_six_stress_histograms(args):
    """Render all six cached metadata/depth distributions without inference."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    summary=pd.read_csv(args.output/'six_prediction_comparison.csv')
    ids=summary.ID.drop_duplicates().tolist()
    scenarios=[('Original: single focal mechanism','metadata_attention','C_FMS',7000),
               ('Borehole breakout','metadata_attention','C_BO',7000),
               ('Borehole breakout','metadata_2km_attention','C_BO',2000)]
    colors=['#128a79','#55565a','#8054a6']
    fig,axes=plt.subplots(2,3,figsize=(14,8),sharex=True,sharey=True)
    ymax=0
    for i,ID in enumerate(ids):
        for j,(title,suffix,case,depth) in enumerate(scenarios):
            with np.load(args.output.parent/f'v06_{ID}_{suffix}'/'observation_attention.npz') as cache:
                bins=cache['bin_centers'];prob=cache[case+'__probabilities']*100
                observed=float(cache['observed_azimuth'])
                assert float(cache['depth_m'])==depth
            row=summary[(summary.ID==ID)&(summary.depth_m==depth)&(summary.scenario==('Recorded metadata' if j==0 else 'Borehole breakout' if j==1 else 'Borehole breakout + 2 km'))].iloc[0]
            ax=axes[i,j];ymax=max(ymax,float(prob.max()))
            ax.bar(bins,prob,width=1,color=colors[j],edgecolor='none',rasterized=True)
            ax.axvline(observed,color='#bd6336',ls=':',lw=1.6)
            ax.axvline(row.prediction_mean_deg,color='#222222',ls='--',lw=1.2)
            interval=row.interval95.replace(' / ',' + ')
            ax.text(.035,.96,f'Mean: {row.prediction_mean_deg:.1f}°\n95% interval: {interval}',
                    transform=ax.transAxes,va='top',fontsize=9,
                    bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=3))
            ax.set_title(f'({chr(97+i*3+j)}) {ID}\n{title} · {depth/1000:g} km',fontsize=11,pad=10)
            ax.set_xlim(0,180);ax.set_xticks(np.arange(0,181,30))
            ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True)
            ax.spines[['top','right']].set_visible(False)
            if j==0:ax.set_ylabel('Predicted probability per 1° bin (%)',fontsize=10)
            if i==1:ax.set_xlabel('SHmax azimuth (°)',fontsize=11)
    axes[0,0].set_ylim(0,ymax*1.26)
    fig.suptitle('Stress predictions under changes to measurement type and depth',fontsize=17,fontweight='bold',y=.98)
    handles=[Line2D([0],[0],color='#222222',ls='--',label='Predicted circular mean'),
             Line2D([0],[0],color='#bd6336',ls=':',label='Original WSM observation at 7 km (reference)')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.025),ncol=2,frameon=False,fontsize=10)
    fig.text(.5,.012,'Quality C and normal-faulting regime unchanged. 0° and 180° both represent north–south.',ha='center',fontsize=9,color='#555555')
    fig.subplots_adjust(left=.065,right=.985,bottom=.14,top=.86,hspace=.34,wspace=.12)
    path=args.output/'six_prediction_histograms.png'
    fig.savefig(path,dpi=300);plt.close(fig)
    print(path)


def pair_exclusion_study(args):
    """Reuse the model and context indexes across the four site/depth inputs."""
    config=load_config(args.config);root=args.output
    service=launch_configured_node_local_service(config,args.config,local_rank=0,
        context_specs_override=(("block",("train","val")),("block",("train","val","test"))))
    try:
        if service:service.wait_ready(1800)
        args.context_splits=('train','val');_,args._predictor=load_predictor(args)
        for ID in ['wsm173775','wsm173773']:
            for depth in [7000,2000]:
                args.observation_id=ID;args.query_depth_m=depth
                args.output=root/ID/f'{depth}m';args.output.mkdir(parents=True,exist_ok=True)
                print(f'Running {ID} at {depth} m; excluding {args.exclude_focal_events}',flush=True)
                observation_study(args)
    finally:
        if service:service.close()


def plot_pair_exclusion_comparison(args):
    """Validate and compare cached context ablations; no inference."""
    from pathlib import Path
    import numpy as np,pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=args.output;out=root/'exclude_two_focal_events'
    base=pd.read_csv(root/'six_prediction_comparison.csv');records=[]
    fig,axes=plt.subplots(2,3,figsize=(14,8),sharex=True,sharey=True,layout='constrained')
    for i,ID in enumerate(['wsm173775','wsm173773']):
     for j,(depth,case,label) in enumerate([(7000,'C_FMS','Single focal mechanism · 7 km'),(7000,'C_BO','Borehole breakout · 7 km'),(2000,'C_BO','Borehole breakout · 2 km')]):
      directory=out/ID/f'{depth}m';a=np.load(directory/'observation_attention.npz')
      suffix='metadata_attention' if depth==7000 else 'metadata_2km_attention'
      baseline_dir=Path(f'plots/bigbase5/v06_{ID}_{suffix}');b=np.load(baseline_dir/'observation_attention.npz')
      t=pd.read_csv(directory/'context_tokens.csv');old=pd.read_csv(baseline_dir/'context_tokens.csv')
      focal=['fm_p_azimuth','fm_t_azimuth','fm_strike']
      pd.testing.assert_frame_equal(t[~t.modality.isin(focal)][['slot','modality','source_row']].reset_index(drop=True),old[~old.modality.isin(focal)][['slot','modality','source_row']].reset_index(drop=True))
      excluded=pd.read_csv(directory/'excluded_focal_rows.csv')
      for name in focal:
       assert len(t[t.modality==name])==8
       assert not set(t[t.modality==name].source_row)&set(excluded[excluded.modality==name].source_row)
      p=a[case+'__probabilities'].astype(float);p/=p.sum();bins=a['bin_centers']
      mean=np.rad2deg(np.arctan2(p@np.sin(np.deg2rad(2*bins)),p@np.cos(np.deg2rad(2*bins))))/2%180
      c=np.r_[0,np.cumsum(np.tile(p,2))];choices=[]
      for start in range(len(p)):
       end=int(np.searchsorted(c,c[start]+.95));choices.append((end-start,-(c[end]-c[start]),start,end))
      width,negative_mass,start,end=min(choices);low=start%180;high=end%180
      interval=f'{low}°–{high}°' if low<high else f'{low}°–180° / 0°–{high}°'
      baseline=base[(base.ID==ID)&(base.depth_m==depth)&(base.scenario==('Recorded metadata' if j==0 else 'Borehole breakout' if j==1 else 'Borehole breakout + 2 km'))].iloc[0]
      names=a['modalities'].tolist();share=a[case+'__share'].mean((0,1))*100
      records.append(dict(ID=ID,scenario=label,baseline_mean_deg=baseline.prediction_mean_deg,baseline_interval95=baseline.interval95,excluded_mean_deg=mean,excluded_mode_deg=bins[p.argmax()],excluded_interval95=interval,interval_width_deg=width,focal_attention_percent=sum(share[names.index(n)] for n in focal),nearest_focal_distance_km=t[t.modality.isin(focal)].distance_km.min()))
      ax=axes[i,j];ax.plot(bins,b[case+'__probabilities']*100,color='#128a79',lw=1.6,label='Original context')
      ax.bar(bins,p*100,width=1,color='#8054a6',alpha=.7,label='Both events excluded')
      ax.set_title(f'{ID}\n{label}',fontsize=11);ax.set_xlim(0,180);ax.set_xticks(np.arange(0,181,30));ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
      if i==1:ax.set_xlabel('SHmax azimuth (°)')
      if j==0:ax.set_ylabel('Probability per 1° bin (%)')
      if i==0 and j==0:ax.legend(frameon=False,fontsize=9)
    f=pd.DataFrame(records);f.to_csv(out/'comparison.csv',index=False)
    lines=['| WSM observation | Query | Original mean | Original 95% interval | Excluding both: mean | Excluding both: 95% interval |','|---|---|---:|---|---:|---|']
    for r in f.itertuples():lines.append(f'| {r.ID} | {r.scenario} | {r.baseline_mean_deg:.1f}° | {r.baseline_interval95} | {r.excluded_mean_deg:.1f}° | {r.excluded_interval95} |')
    (out/'comparison.md').write_text('\n'.join(lines)+'\n')
    fig.suptitle('Withholding both nearby earthquakes’ focal mechanisms',fontsize=16,fontweight='bold');fig.savefig(out/'six_prediction_comparison.png',dpi=250)
    print(f.to_string(index=False));print('All non-focal context selections match baseline; all focal modalities retain 8 tokens; excluded rows absent.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plot-pair-exclusion',action='store_true',help='Validate and plot the six cached excluded-event comparisons')
    p.add_argument('--exclude-focal-events',nargs='+',type=int,default=[],help='Exclude these event IDs from P/T/strike context and refill nearest slots')
    p.add_argument('--pair-exclusion-study',action='store_true',help='Run both stress sites at 7 and 2 km using one predictor')
    p.add_argument('--six-histograms',action='store_true',help='Plot cached distributions for the two sites and three metadata/depth cases')
    p.add_argument('--compare-pair-breakout',action='store_true',help='Compare cached FMS/BO predictions and layer attention')
    p.add_argument('--focal-pair-layers',action='store_true',help='Plot layer-resolved attention from the focal-pair cache')
    p.add_argument('--focal-pair',nargs=2,metavar=('WSM_ID_1','WSM_ID_2'))
    p.add_argument('--cohort-distances',action='store_true',help='Distance-attention panels for an existing metadata cohort')
    p.add_argument('--metadata-cohort', type=int, help='Number of diverse FMS/C observations for paired BO/C study (up to 24)')
    p.add_argument('--query-depth-m',type=float,help='Override query depth for the single-observation metadata study')
    p.add_argument('--observation-id', help='Paired C/FMS versus A/FMF query-metadata study')
    p.add_argument('--output',type=Path,default=ROOT/'attention_source_quality')
    p.add_argument('--run-dir',type=Path,default=Path('runs/bigbase5/v04_4node'))
    p.add_argument('--config',type=Path,default=Path('plots/bigbase5/v04_4node_modality_attention/inference_config.yaml'))
    p.add_argument('--devices',default='0,1,2,3,5,7');p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--worker',type=int);p.add_argument('--device',default='cuda:0');p.add_argument('--plot-only',action='store_true')
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True)
    if args.plot_pair_exclusion:plot_pair_exclusion_comparison(args);return
    if args.pair_exclusion_study:pair_exclusion_study(args);return
    if args.six_histograms:plot_six_stress_histograms(args);return
    if args.compare_pair_breakout:compare_focal_pair_breakout(args);return
    if args.focal_pair_layers:plot_focal_pair_layers(args);return
    if args.focal_pair:focal_pair_study(args);return
    if args.cohort_distances:cohort_distance_study(args);return
    if args.metadata_cohort:
        if not 1 <= args.metadata_cohort <= 24:p.error('--metadata-cohort must be between 1 and 24')
        metadata_cohort(args);return
    if args.observation_id:observation_study(args);return
    if args.worker is not None:worker(args);return
    if args.plot_only:summarize(args);return
    config=load_config(args.config)
    protocol=dict(checkpoint=file_fingerprint(args.run_dir/'best.pt'),config=file_fingerprint(args.config),queries=file_fingerprint(ROOT/'predictions.csv'),context_splits=['train'],context_counts=[32,8],devices=args.devices,batch_size=args.batch_size,metric='Query-to-context normalized share divided by modality token count, averaged over queries, heads and layers; missing modalities excluded; Other pooled by token count',groups='FMS/FMA/FMF versus other indicators, crossed with All/A/B/C/D/E',sampling='Existing spatially thinned North America stress test map sample; All includes X quality codes')
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    service=launch_configured_node_local_service(config,args.config,local_rank=0,context_specs_override=(('block',('train',)),))
    processes=[];streams=[]
    try:
        if service is not None:service.wait_ready(config['data']['spatial_index']['startup_timeout_seconds'])
        for i,device in enumerate(args.devices.split(',')):
            stream=(args.output/f'worker-{i}.log').open('w');streams.append(stream)
            cmd=[sys.executable,'-u','-m','plotting.plot_bigbase5_stress_attention_groups','--worker',str(i),'--device',f'cuda:{device}','--devices',args.devices,'--batch-size',str(args.batch_size),'--output',str(args.output),'--run-dir',str(args.run_dir),'--config',str(args.config)]
            processes.append(subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT))
        statuses=[p.wait() for p in processes]
        if any(statuses):raise RuntimeError(f'Attention workers failed: {statuses}')
        summarize(args)
    finally:
        for p in processes:
            if p.poll() is None:p.terminate()
        for p in processes:
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        for stream in streams:stream.close()
        if service is not None:service.close()

if __name__=='__main__':main()
