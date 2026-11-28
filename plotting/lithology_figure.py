"""Corrected-context FORCE probabilities and a four-panel lithology paper figure."""
from __future__ import annotations
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import yaml
from plotting.force_cv_results import DEFAULT_CACHE as FORCE_CV_CACHE, load_force_cv_result

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT/'paper_scripts/lithology_figure'
OUTPUT = ROOT/'plots/lithology_figure/v06_32_8_target_holdout_full_test'
RUN = ROOT/'runs/bigbase5/v06_4node'
CONFIG = OUTPUT/'inference_config.yaml'
WELLS = ('15/9-14', '16/2-7')
GREEN = '#087f68'
INCORRECT = '#e0e3e5'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def input_files(config):
    files={}
    def scan(value):
        if isinstance(value,dict):
            for v in value.values():scan(v)
        elif isinstance(value,list):
            for v in value:scan(v)
        elif isinstance(value,str):
            try:
                path=Path(value)
                if path.is_file():
                    stat=path.stat();files[str(path.resolve())]=[stat.st_size,stat.st_mtime_ns]
            except OSError:pass
    scan(config)
    return files


def signature(args):
    config = yaml.safe_load(CONFIG.read_text())
    assert config['inference']['context_policy'] == 'target_holdout'
    assert config['data']['target_context_points'] == 32
    assert config['data']['context_points_per_modality'] == 8
    return dict(checkpoint=digest(RUN/'best.pt'), config=digest(CONFIG), queries=digest(args.output/'queries.parquet'),
        workers=len(args.devices.split(',')), context_policy='target_holdout', resources=input_files(config),
        target_context_splits=['train','val'], other_context_splits=['train','val','test'],
        sources={str(ROOT/p):digest(ROOT/p) for p in ['plotting/inference.py','model.py','data.py','inference_runtime.py','value_codecs.py']},
        worker_implementation=inspect.getsource(worker), inference_version=1)


def valid(path, expected):
    try:
        m=json.loads(path.with_suffix('.manifest.json').read_text())
        return m['inputs']==expected and m['sha256']==digest(path)
    except (OSError, ValueError, KeyError):
        return False


def seal(path, expected):
    path.with_suffix('.manifest.json').write_text(json.dumps(dict(inputs=expected,sha256=digest(path)),indent=2)+'\n')


def worker(args):
    import torch
    from plotting.analyze_bigbase5_modality_attention import load_predictor
    torch.set_num_threads(2)
    _, predictor=load_predictor(SimpleNamespace(config=CONFIG,run_dir=RUN,
        device=args.device,context_splits=('train','val')))
    labels=np.asarray(predictor._table('force_lithology').codec.categories,dtype=str)
    frame=pd.read_parquet(args.output/'queries.parquet').iloc[args.worker::args.workers]
    values=[]
    for start in range(0,len(frame),args.batch_size):
        b=frame.iloc[start:start+args.batch_size]
        result=predictor.predict_points('force_lithology',b.lat.to_numpy(),b.lon.to_numpy(),b.depth.to_numpy(),
            context_lookup_depths_m=b.depth.to_numpy(),batch_size=args.batch_size,
            context_build_batch_size=args.batch_size,context_query_workers=1,use_recorded_context_metadata=True)
        values.append(np.asarray(result.probabilities,dtype=np.float32))
        if start % (args.batch_size*64)==0:print(f'worker {args.worker}: {start+len(b)}/{len(frame)}',flush=True)
    probs=np.concatenate(values)
    assert np.isfinite(probs).all() and (probs>=0).all()
    np.testing.assert_allclose(probs.sum(1),1,atol=1e-5)
    path=args.output/f'probabilities_{args.worker}.npz'
    np.savez_compressed(path,query_id=frame.query_id.to_numpy(),labels=labels,probabilities=probs)
    seal(path,json.loads((args.output/'protocol.json').read_text()))


def reuse_cv_probabilities(args, expected):
    """Reuse audited full fold-1 PMFs only under the identical inference config."""
    from plotting import evaluate_force_v06_cross_validation as cv
    folder=args.force_cv_dir/'fold01'
    try:
        first=json.loads((folder/'force_lithology_shard00.json').read_text())
        sig=cv.signature(1,first['shards'])
        if sig['checkpoint']!=expected['checkpoint'] or sig['config']!=expected['config']:
            return False
        paths=[folder/f'force_lithology_shard{i:02d}.npz' for i in range(first['shards'])]
        if not all(cv.valid(p,sig) for p in paths):return False
        query=pd.read_parquet(args.output/'queries.parquet')
        labels=None;probabilities=None;seen=np.zeros(len(query),dtype=bool)
        for path in paths:
            with np.load(path) as z:
                ids=z['query_index']
                if seen[ids].any():raise ValueError('Repeated FORCE query')
                seen[ids]=True
                for column,source in [('lat','latitude'),('lon','longitude'),('depth','depth'),('observed','truth'),('well_id','well_id')]:
                    np.testing.assert_array_equal(query.iloc[ids][column].to_numpy(),z[source])
                if labels is None:
                    labels=z['categories'];probabilities=np.empty((len(query),len(labels)),dtype=np.float32)
                np.testing.assert_array_equal(labels,z['categories'])
                probabilities[ids]=z['probabilities']
        assert seen.all()
        np.testing.assert_allclose(probabilities.sum(1),1,atol=1e-5)
        for i in range(expected['workers']):
            dest=args.output/f'probabilities_{i}.npz'
            if valid(dest,expected):continue
            ids=np.arange(len(query))[i::expected['workers']]
            np.savez_compressed(dest,query_id=query.iloc[ids].query_id.to_numpy(),labels=labels,probabilities=probabilities[ids])
            seal(dest,expected)
        (args.output/'imported_force_cv.json').write_text(json.dumps(dict(
            protocol=sig,sources={str(p):digest(p) for p in paths}),indent=2)+'\n')
        print(f'Reused {len(query):,} verified full-test FORCE probability predictions',flush=True)
        return True
    except (OSError,KeyError,ValueError,AssertionError) as error:
        print(f'Cannot reuse fold-1 PMFs, running inference instead: {error}',flush=True)
        return False


def infer(args):
    from spatial_index_service import launch_configured_node_local_service
    args.output.mkdir(parents=True,exist_ok=True)
    from plotting.evaluate_force_v06_cross_validation import force_frame
    query=force_frame(1).rename(columns={'depth_m':'depth','lithology':'observed'}).reset_index(drop=True)
    query['query_id']=np.arange(len(query))
    path=args.output/'queries.parquet'
    if not path.exists() or not pd.read_parquet(path).equals(query):
        query.to_parquet(path,index=False)
    # The paper entry point can construct its inference config from the checkpoint.
    if not CONFIG.exists():
        config=yaml.safe_load((RUN/'config.yaml').read_text())
        config['data']['target_context_points']=32
        config['data']['context_points_per_modality']=8
        config.setdefault('inference',{})['context_policy']='target_holdout'
        config['data']['spatial_index']['service_processes']=12
        config['data']['spatial_index']['threads_per_process']=2
        config['training']['eval_batch_size']=16
        CONFIG.parent.mkdir(parents=True,exist_ok=True)
        CONFIG.write_text(yaml.safe_dump(config,sort_keys=False))
    expected=signature(args)
    (args.output/'protocol.json').write_text(json.dumps(expected,indent=2)+'\n')
    devices=args.devices.split(',')
    missing=[i for i in range(len(devices)) if not valid(args.output/f'probabilities_{i}.npz',expected)]
    if missing and reuse_cv_probabilities(args,expected):missing=[]
    print(f'FORCE probabilities: {len(devices)-len(missing)}/{len(devices)} valid shards',flush=True)
    service=None; processes=[]; streams=[]
    try:
        if missing:
            config=yaml.safe_load(CONFIG.read_text())
            service=launch_configured_node_local_service(config,CONFIG,local_rank=0,
                context_specs_override=(('block',('train','val')),))
            if service is not None:service.wait_ready(1800)
        for i in missing:
            stream=(args.output/f'gpu-{i}.log').open('w');streams.append(stream)
            processes.append(subprocess.Popen([sys.executable,'-u','-m','plotting.lithology_figure',
                '--worker',str(i),'--workers',str(len(devices)),'--device',f'cuda:{devices[i]}',
                '--output',str(args.output),'--batch-size',str(args.batch_size)],
                stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT))
        statuses=[p.wait() for p in processes]
        if any(statuses):raise RuntimeError(f'FORCE worker failures: {statuses}')
    finally:
        for p in processes:
            if p.poll() is None:p.terminate()
        for p in processes:p.wait()
        for stream in streams:stream.close()
        if service is not None:service.close()
    assemble(args)


def assemble(args):
    expected=json.loads((args.output/'protocol.json').read_text())
    query=pd.read_parquet(args.output/'queries.parquet').sort_values('query_id').reset_index(drop=True)
    probability=None;labels=None
    for i in range(expected['workers']):
        path=args.output/f'probabilities_{i}.npz'
        if not valid(path,expected):raise ValueError(f'Invalid shard: {path}')
        with np.load(path) as z:
            if probability is None:
                labels=z['labels'];probability=np.empty((len(query),len(labels)),dtype=np.float32)
            np.testing.assert_array_equal(z['labels'],labels)
            positions=pd.Index(query.query_id).get_indexer(z['query_id'])
            np.testing.assert_array_equal(positions,np.arange(len(query))[i::expected['workers']])
            probability[positions]=z['probabilities']
    frame=query.copy(); ranks=np.argsort(-probability,axis=1,kind='stable')
    true=pd.Index(labels).get_indexer(frame.observed);assert (true>=0).all()
    frame['prediction']=labels[ranks[:,0]]
    frame['correct']=frame.prediction.eq(frame.observed)
    frame['top3_correct']=(ranks[:,:3]==true[:,None]).any(1)
    frame['true_probability']=probability[np.arange(len(frame)),true]
    for i in range(3):
        frame[f'top{i+1}_label']=labels[ranks[:,i]]
        frame[f'top{i+1}_probability']=probability[np.arange(len(frame)),ranks[:,i]]
    assert len(frame)==len(query) and frame.query_id.is_unique
    frame.to_parquet(args.output/'predictions.parquet',index=False)
    np.savez_compressed(args.output/'probabilities.npz',query_id=frame.query_id,labels=labels,probabilities=probability)
    per=frame.dropna(subset=['well_id']).groupby('well_id').agg(samples=('correct','size'),accuracy=('correct','mean'),top3_accuracy=('top3_correct','mean')).sort_values('accuracy',ascending=False)
    per.insert(0,'rank',np.arange(1,len(per)+1));per.to_csv(args.output/'per_well_metrics.csv')
    region=frame[frame.well_id.eq(WELLS[0]) & frame.depth.between(1311,2048)]
    region.to_csv(args.output/'15_9_14_top3_1311_2048m.csv',index=False)
    stats=dict(samples=len(frame),accuracy=float(frame.correct.mean()),top3_accuracy=float(frame.top3_correct.mean()),
        wells=per.reset_index().to_dict(orient='records'),interval=dict(well=WELLS[0],depth_m=[1311,2048],samples=len(region),
        accuracy=float(region.correct.mean()),top3_accuracy=float(region.top3_correct.mean())))
    (args.output/'statistics.json').write_text(json.dumps(stats,indent=2)+'\n')
    files=['predictions.parquet','probabilities.npz','statistics.json','per_well_metrics.csv','15_9_14_top3_1311_2048m.csv']
    (args.output/'manifest.json').write_text(json.dumps(dict(inputs=expected,outputs={f:digest(args.output/f) for f in files}),indent=2)+'\n')
    print(f'Cached {len(frame):,} queries; accuracy {100*frame.correct.mean():.3f}%',flush=True)


def load_cache(args):
    m=json.loads((args.output/'manifest.json').read_text())
    for name,checksum in m['outputs'].items():
        if digest(args.output/name)!=checksum:raise ValueError(f'Cache invalid: {name}')
    frame=pd.read_parquet(args.output/'predictions.parquet')
    return frame,json.loads((args.output/'statistics.json').read_text())


def categorical_track(ax,frame,column):
    from plotting.plot_force_lithology_test import profile_intervals
    from plotting.lithology_texture_tracks import draw_track
    lower,upper=profile_intervals(frame.depth.to_numpy(),5.)
    draw_track(ax,frame[column].to_numpy(),lower,upper,0,1)
    ax.set_xlim(0,1);ax.set_xticks([])


def well_panel(fig,frame,box,title,letter):
    from matplotlib.collections import PolyCollection
    from plotting.plot_force_lithology_test import profile_intervals
    frame=frame.sort_values('depth').drop_duplicates('depth')
    left,bottom,width,height=box
    widths=np.array([1,1,.45,.45]); gap=.018
    widths=widths/widths.sum()*(width-3*gap)
    lower,upper=profile_intervals(frame.depth.to_numpy(),5.)
    headers=['FORCE label','Predicted','Top-1\ncorrect','Top-3\ncorrect']
    axes=[];x=left
    for j,w in enumerate(widths):
        ax=fig.add_axes([x,bottom,w,height]);axes.append(ax);x+=w+gap
        ax.set_ylim(upper.max(),lower.min());ax.set_xlim(0,1)
        if j<2:categorical_track(ax,frame,['observed','prediction'][j])
        else:
            right=np.ones(len(frame))
            vertices=np.empty((len(frame),4,2));vertices[:,:,0]=np.column_stack([np.zeros(len(frame)),right,right,np.zeros(len(frame))])
            vertices[:,:,1]=np.column_stack([lower,lower,upper,upper])
            colors=np.where(frame['correct' if j==2 else 'top3_correct'],GREEN,INCORRECT)
            ax.add_collection(PolyCollection(vertices,facecolors=colors,edgecolors='none',rasterized=True))
            ax.set_xticks([])
        ax.set_title(headers[j],fontsize=8,pad=5)
        ax.tick_params(labelsize=8,length=2)
        if j==0:ax.set_ylabel('Depth (m)',fontsize=8)
        else:ax.set_yticks([])
        for spine in ax.spines.values():spine.set_color('#c5ced2');spine.set_linewidth(.5)
    fig.text(left-.025,bottom+height+.090,f'({letter})  {title}',fontsize=10,fontweight='bold')
    fig.text(left-.025,bottom+height+.045,f'Accuracy {frame.correct.mean():.1%} · Top-3 {frame.top3_correct.mean():.1%}',fontsize=8.5,color=GREEN)
    return axes


def single_benchmark(args, query):
    """Reuse verified single-modality predictions on the identical FORCE cohort."""
    columns=['query_id','lat','lon','depth','observed']
    query=query.sort_values('query_id').reset_index(drop=True)
    query_hash=hashlib.sha256(pd.util.hash_pandas_object(query[columns],index=False).values.tobytes()).hexdigest()
    expected=dict(query_hash=query_hash,target_context=32,context_splits=['train','val'],
                  model='runs/single_modality/v01/force_lithology/best.pt',
                  checkpoint=digest(ROOT/'runs/single_modality/v01/force_lithology/best.pt'),
                  implementation=inspect.getsource(single_benchmark),
                  training_config=digest(ROOT/'runs/single_modality/v01/force_lithology/config.yaml'),
                  resources=input_files(yaml.safe_load((ROOT/'runs/single_modality/v01/force_lithology/config.yaml').read_text())))
    dest=args.output/'single_benchmark.json'
    if valid(dest,expected):
        return json.loads(dest.read_text())
    import torch
    from plotting.analyze_bigbase5_modality_attention import load_predictor
    from spatial_index_service import launch_configured_node_local_service
    run=ROOT/'runs/single_modality/v01/force_lithology'
    config=yaml.safe_load((run/'config.yaml').read_text())
    config['data']['target_context_points']=32
    config['data']['context_points_per_modality']=0
    config_path=args.output/'single_inference_config.yaml'
    config_path.write_text(yaml.safe_dump(config,sort_keys=False))
    service=launch_configured_node_local_service(config,config_path,local_rank=0,
        context_specs_override=(('block',('train','val')),))
    try:
        if service:service.wait_ready(1800)
        _,predictor=load_predictor(SimpleNamespace(config=config_path,run_dir=run,
            device=f'cuda:{args.devices.split(",")[0]}',context_splits=('train','val')))
        labels=np.asarray(predictor._table('force_lithology').codec.categories,dtype=str)
        predictions=[]
        for start in range(0,len(query),args.batch_size):
            batch=query.iloc[start:start+args.batch_size]
            result=predictor.predict_points('force_lithology',batch.lat.to_numpy(),batch.lon.to_numpy(),batch.depth.to_numpy(),
                context_lookup_depths_m=batch.depth.to_numpy(),context_modalities=['force_lithology'],
                batch_size=args.batch_size,context_build_batch_size=args.batch_size,context_query_workers=1,
                use_recorded_context_metadata=True)
            predictions.extend(labels[np.asarray(result.probabilities).argmax(1)])
        frame=query.copy();frame['prediction']=predictions
        frame.to_parquet(args.output/'single_predictions.parquet',index=False)
        result=dict(method='Transparent Earth single modality',accuracy_percent=100*float(frame.prediction.eq(frame.observed).mean()),
            samples=len(frame),checkpoint=dict(path=str(run/'best.pt'),sha256=digest(run/'best.pt')),
            protocol=expected,sources={str(args.output/'single_predictions.parquet'):digest(args.output/'single_predictions.parquet')})
    finally:
        if service:service.close()
    dest.write_text(json.dumps(result,indent=2)+'\n');seal(dest,expected)
    return result


def render(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle, FancyBboxPatch
    from plotting.lithology_texture_tracks import legend_handles
    frame,stats=load_cache(args)
    single=single_benchmark(args,frame)
    cv=load_force_cv_result(args.force_cv_dir, devices=args.devices, batch_size=args.batch_size,
                            cached_only=args.stage=='plot')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig=plt.figure(figsize=(7.2,7.4),facecolor='white')
    # All ten Carvalho Table 3 FORCE classifiers, plus pooled five-fold TE.
    refs=pd.read_csv(PAPER/'external_benchmarks.csv')
    single_label = 'TE single modality'
    bars=pd.concat([refs[['method','accuracy_percent']],pd.DataFrame([dict(method='Transparent Earth',accuracy_percent=cv['accuracy_percent']),dict(method=single_label,accuracy_percent=single['accuracy_percent'])])]).sort_values('accuracy_percent',kind='stable')
    ax=fig.add_axes([.26,.675,.210,.245])
    ax.barh(np.arange(len(bars)),bars.accuracy_percent,color=[GREEN if n=='Transparent Earth' else '#64bc8c' if n==single_label else '#b6b6b6' for n in bars.method],height=.72)
    ax.set_yticks(np.arange(len(bars)),bars.method,fontsize=7.4);ax.set_xlim(0,86);ax.tick_params(axis='y',length=0)
    # Match Carvalho's whole-percentage precision for every benchmark bar.
    for i,row in enumerate(bars.itertuples()):ax.text(row.accuracy_percent+1,i,f'{row.accuracy_percent:.0f}',va='center',fontsize=7.5)
    for t in ax.get_yticklabels():
        if t.get_text()=='Transparent Earth':t.set_weight('bold');t.set_color(GREEN)
    ax.set_xlabel('Accuracy (%) ↑',fontsize=8.5)
    fig.text(.025,.957,'(a)  FORCE benchmark',fontsize=10,fontweight='bold')
    # Match the enlarged panel background to the full-well interval outline.
    interval_color='#8054a6'
    fig.add_artist(FancyBboxPatch((.497,.658),.480,.325,
        boxstyle='round,pad=0.005,rounding_size=0.008',transform=fig.transFigure,
        facecolor='#f1ebf6',edgecolor=interval_color,linewidth=1.5,zorder=-1))
    # Rank-ordered predictions for the requested interval, including ground truth.
    focus=frame[frame.well_id.eq(WELLS[0]) & frame.depth.between(1311,2048)].sort_values('depth').drop_duplicates('depth')
    for j,col in enumerate(['observed','top1_label','top2_label','top3_label']):
        ax=fig.add_axes([.575+j*.095,.735,.075,.165])
        categorical_track(ax,focus,col);ax.set_ylim(2048,1311)
        if j>0:
            from matplotlib.collections import PolyCollection
            from plotting.plot_force_lithology_test import profile_intervals
            lower,upper=profile_intervals(focus.depth.to_numpy(),5.)
            strip=fig.add_axes([.575+j*.095+.078,.735,.010,.165])
            vertices=np.empty((len(focus),4,2))
            vertices[:,:,0]=[0,1,1,0]
            vertices[:,:,1]=np.column_stack([lower,lower,upper,upper])
            colors=np.where(focus[col].eq(focus.observed),GREEN,INCORRECT)
            strip.add_collection(PolyCollection(vertices,facecolors=colors,edgecolors='none',rasterized=True))
            strip.set(xlim=(0,1),ylim=(2048,1311),xticks=[],yticks=[])
            for spine in strip.spines.values():spine.set_visible(False)
        ax.set_title(['FORCE label','1st','2nd','3rd'][j],fontsize=8,pad=5)
        ax.set_yticks([1400,1600,1800,2000] if j==0 else [])
        ax.tick_params(labelsize=7.5,length=2)
        if j==0:
            ax.set_ylabel('Depth (m)',fontsize=8)
            ax.yaxis.set_label_coords(-.70,.5)
        for spine in ax.spines.values():spine.set_color('#c5ced2');spine.set_linewidth(.5)
    fig.text(.535,.722,'Well report: “claystones with stringers of\ncarbonates and traces of sand…”',
        fontsize=8,color='#41364e',va='top',linespacing=1.3)
    fig.legend(handles=[Patch(facecolor=GREEN,label='Teal strip: this rank matches the FORCE label')],
        loc='lower center',bbox_to_anchor=(.75,.654),frameon=False,fontsize=7,handlelength=1)
    fig.text(.545,.957,'(b)  Top-three predictions',fontsize=10,fontweight='bold',color=interval_color)
    fig.text(.575,.935,'15/9-14 · 1311–2048 m',fontsize=8.5,color=interval_color)
    well_ranks = {row['well_id']: row['rank'] for row in stats['wells']}
    second_rank = f'rank {well_ranks[WELLS[1]]} of {len(well_ranks)}'
    for letter,well,left in [('c',WELLS[0],.085),('d',WELLS[1],.575)]:
        selected=frame[frame.well_id.eq(well)]
        assert len(selected)>0
        description='Lowest model accuracy' if well==WELLS[0] else f'Model accuracy: {second_rank}'
        axes=well_panel(fig,selected,[left,.19,.385,.328],well,letter)
        fig.text(left-.025,.586,description,fontsize=8.5,color='#454c52')
        if well==WELLS[0]:
            # One continuous rectangle spans all four tracks and their gaps.
            ys=fig.transFigure.inverted().transform(axes[0].transData.transform([[0,1311],[0,2048]]))[:,1]
            x0=axes[0].get_position().x0-.004
            x1=axes[-1].get_position().x1+.004
            fig.add_artist(Rectangle((x0,ys.min()),x1-x0,abs(ys[1]-ys[0]),
                transform=fig.transFigure,facecolor='none',edgecolor=interval_color,
                linewidth=2,zorder=10))
    handles,handlers=legend_handles()
    fig.legend(handles,handles,handler_map=handlers,loc='lower center',bbox_to_anchor=(.5,.015),ncol=4,frameon=False,
        fontsize=7.5,handlelength=2.2,handleheight=1.2,columnspacing=1.2)
    fig.legend(handles=[Patch(facecolor=GREEN,label='Correct'),Patch(facecolor=INCORRECT,label='Incorrect')],
        loc='lower center',bbox_to_anchor=(.5,.125),ncol=2,frameon=False,fontsize=7.5)
    dest=PAPER/'lithology_figure.png'
    fig.savefig(dest,dpi=450,facecolor='white',bbox_inches='tight')
    fig.savefig(dest.with_suffix('.pdf'),dpi=450,facecolor='white',bbox_inches='tight')
    plt.close(fig)
    caption=('(a) FORCE accuracy: Carvalho et al. (2026), Table 3, fivefold cross-validation means for all ten classifiers; '
        f'Transparent Earth uses pooled out-of-fold predictions from five full-model trainings on {cv["samples"]:,} observations across {cv["well_count"]} wells. Each well is predicted only by the model that excluded its lithology labels from training and validation. '
        f'TE single modality is the separately trained FORCE-only model, evaluated on all {single["samples"]:,} original fold-1 test observations with 32 train+validation lithology context observations. It is not a five-fold result. '
        'The Carvalho folds differ from ours. Published SDs are retained in external_benchmarks.csv. '
        '(b) Observed lithology and rank-ordered model predictions at observed depths in well 15/9-14, 1311–2048 m; '
        'ranks are computed independently at each depth, not aggregate classes for the interval. The narrow teal strip beside each rank marks agreement with the FORCE label at that depth; this is rank-specific correctness, not cumulative top-k accuracy. '
        'The well-report annotation excerpts: “From 1311 m to 2048 m the Hordaland Group comprises claystones with stringers of carbonates and traces of sand, glauconite, pyrite, and shell fragments.” The shale-dominated predictions are broadly consistent with this claystone-dominated description, suggesting that exact-label accuracy can understate geological agreement. This does not establish that the benchmark labels are wrong or that claystone and shale are interchangeable. '
        f'(b,c,d) Well examples use the original fold-1 model. Panels c and d show the full test depth profiles of {WELLS[0]} (lowest model accuracy among the {len(well_ranks)} fold-1 test wells) and {WELLS[1]} ({second_rank} by model accuracy, highest first). '
        'All new probabilities use 32 target observations from train+validation and up to 8 observations per other modality from train+validation+test; '
        'test lithology labels are withheld. The four tracks are FORCE lithology labels, predicted lithology, top-1 correctness, and top-3 correctness. Teal indicates a correct prediction (or the FORCE label appearing in the top three), and grey indicates an incorrect prediction. '
        'The purple outline spans the selected interval across all four tracks in (c); the matching purple border and shaded background identify its enlarged view in (b). White gaps represent unsampled depths; sample support is capped at 5 m. '
        'Rock textures are AI-generated illustrations, not core photographs. Well accuracies are sample-weighted within each well.\n')
    (args.output/'caption.txt').write_text(caption)
    (args.output/'figure_data.json').write_text(json.dumps(dict(well_example_statistics=stats,force_cross_validation=cv,single_benchmark=single,external_benchmarks=refs.to_dict(orient='records'),
        selected_wells=list(WELLS),interval=[1311,2048],external_benchmarks_sha256=digest(PAPER/'external_benchmarks.csv')),indent=2)+'\n')
    print(f'Wrote {dest}',flush=True)
    print(f'Wrote {dest.with_suffix(".pdf")}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['infer','plot','all'],default='all')
    p.add_argument('--output',type=Path,default=OUTPUT)
    p.add_argument('--devices',default='0,1,2,3,4,5,6,7')
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--force-cv-dir',type=Path,default=FORCE_CV_CACHE)
    p.add_argument('--worker',type=int);p.add_argument('--workers',type=int);p.add_argument('--device',default='cuda:0')
    args=p.parse_args();os.chdir(ROOT)
    if args.worker is not None:return worker(args)
    if args.stage in ['infer','all']:infer(args)
    if args.stage=='infer':
        load_force_cv_result(args.force_cv_dir, devices=args.devices, batch_size=args.batch_size)
    if args.stage in ['plot','all']:render(args)

if __name__=='__main__':main()
