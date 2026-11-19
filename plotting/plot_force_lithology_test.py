"""Explore cached full-V06 FORCE test predictions as lithology well profiles."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'plots/multimodal_single_target/three_training_setups_bigbase5_v06_context_32_8'
OUTPUT = ROOT/'plots/force_lithology/bigbase5_v06_test_context_32_8'
COLORS = {
    'Sandstone':'#eac54c','Sandstone/Shale':'#c99545','Shale':'#8b9297',
    'Marl':'#89ac77','Limestone':'#489ac5','Chalk':'#b9dce9','Dolomite':'#8878b0',
    'Coal':'#292e34','Tuff':'#d36561','Anhydrite':'#e5a2ca','Halite':'#cbb9e4',
}


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(args):
    from plotting.audit_force_geolink_wells import force_geometry_keys,identify_force,normalize
    meta_path = args.source/'metrics_bigbase5_v06_context_32_8.json'
    meta = json.loads(meta_path.read_text())
    assert meta['context_splits'] == ['train','val']
    assert meta['target_context'] == 32 and meta['other_context_multimodal'] == 8
    checkpoint = meta['all_to_all_checkpoint']
    assert fingerprint(checkpoint['path']) == checkpoint['sha256']
    query_path = args.source/'force_lithology_queries.parquet'
    assert fingerprint(query_path) == meta['query_files']['force_lithology']['sha256']
    paths = [args.source/f'all_to_all_bigbase5_v06_force_lithology_{i}.parquet' for i in range(8)]
    geometry_source = ROOT/'data/parquet/force2020_gamma_ray_AI_ready.parquet'
    signature = dict(checkpoint=checkpoint,metadata=fingerprint(meta_path),
        source_files={str(p):fingerprint(p) for p in [query_path,geometry_source,*paths]},
        well_mapping_code=[inspect.getsource(f) for f in (force_geometry_keys,identify_force,normalize)])
    output = args.output/'predictions_with_wells.parquet'
    manifest_path = args.output/'manifest.json'
    if output.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['inputs'] == signature and manifest['sha256'] == fingerprint(output):
            print('Matched prediction/well cache: hit',flush=True)
            return
    query = pd.read_parquet(query_path)
    frame = pd.concat([pd.read_parquet(path) for path in paths]).sort_values('query_id').reset_index(drop=True)
    np.testing.assert_array_equal(frame.query_id,np.arange(len(query)))
    for col in ('lat','lon','depth','observed'):
        np.testing.assert_array_equal(frame[col],query[col])
    assert set(frame.observed) | set(frame.prediction) <= set(COLORS)
    keys,ambiguous = force_geometry_keys()
    mapped = identify_force(query,keys)
    np.testing.assert_array_equal(mapped.row_id,np.arange(len(frame)))
    # Retain original precise query geometry; the mapper rounds only its join keys.
    frame['well_id'] = mapped.well_id.to_numpy()
    frame['correct'] = frame.observed.eq(frame.prediction)
    frame.to_parquet(output,index=False)
    manifest_path.write_text(json.dumps(dict(inputs=signature,sha256=fingerprint(output),
        ambiguous_source_geometry_keys=ambiguous),indent=2)+'\n')
    print(f'Well identities: {frame.well_id.notna().sum():,}/{len(frame):,} rows matched',flush=True)


def profile_intervals(depth,max_gap=5.):
    """Midpoint support around actual samples; large gaps remain blank."""
    depth = np.asarray(depth,dtype=float)
    if len(depth) == 0 or not np.isfinite(depth).all() or (np.diff(depth)<=0).any():
        raise ValueError('Profile depths must be finite, unique and increasing')
    delta = np.diff(depth)
    typical = float(np.median(delta)) if len(delta) else .152
    before = np.r_[typical,delta]/2
    after = np.r_[delta,typical]/2
    return depth-np.minimum(before,max_gap/2),depth+np.minimum(after,max_gap/2)


def draw_well(axis,frame,max_gap,style="color",five_tracks=False,six_tracks=False):
    from matplotlib.collections import PolyCollection
    from matplotlib.ticker import MaxNLocator
    five_tracks = five_tracks or six_tracks
    frame = frame.sort_values('depth').copy()
    if frame.depth.duplicated().any():
        unique = frame.groupby('depth')[['observed','prediction']].nunique()
        if unique.to_numpy().max()>1:
            raise ValueError('Conflicting labels at the same well/depth; cannot draw an unambiguous track')
        frame = frame.drop_duplicates('depth')
    lower,upper = profile_intervals(frame.depth.to_numpy(),max_gap)
    tracks = [(0.,1.,[COLORS[v] for v in frame.observed]),
              (1.18,2.18,[COLORS[v] for v in frame.prediction]),
              (2.36,2.52,np.where(frame.correct,'#e8ecee','#ce4949'))]
    if five_tracks:
        tracks[-1]=(2.38,2.60,np.where(frame.correct,'#e8ecee','#ce4949'))
        tracks.append((2.88,3.10,np.where(frame.top3_correct,'#e8ecee','#ce4949')))
    for track_index,(left,right,colors) in enumerate(tracks):
        vertices = np.empty((len(frame),4,2))
        vertices[:,:,0] = [left,right,right,left]
        vertices[:,:,1] = np.column_stack([lower,lower,upper,upper])
        if style=='texture' and track_index<2:
            from plotting.lithology_texture_tracks import draw_track
            draw_track(axis,frame['observed' if track_index==0 else 'prediction'].to_numpy(),lower,upper,left,right)
        else:
            axis.add_collection(PolyCollection(vertices,facecolors=colors,edgecolors='none',rasterized=True))
        axis.plot([left,left,right,right,left],[lower.min(),upper.max(),upper.max(),lower.min(),lower.min()],
                  color='#bac2c7',linewidth=.6)
    axis.set(xlim=(-.03,2.55),ylim=(upper.max(),lower.min()),
             xticks=[.5,1.68,2.44],xticklabels=['True','Predicted','Error'],ylabel='Depth (m)')
    if five_tracks:
        left,right=3.43,4.43
        for value in [0,.5,1]:
            axis.plot([left+value,left+value],[lower.min(),upper.max()],color='#cbd4d9',lw=.6,zorder=0)
        vertices=np.empty((len(frame),4,2))
        endpoint=left+frame.true_probability.to_numpy()
        vertices[:,:,0]=np.column_stack([np.full(len(frame),left),endpoint,endpoint,np.full(len(frame),left)])
        vertices[:,:,1]=np.column_stack([lower,lower,upper,upper])
        axis.add_collection(PolyCollection(vertices,facecolors='#218c91',edgecolors='none',rasterized=True))
        axis.set(xlim=(-.03,4.48),xticks=[.5,1.68,2.49,2.99,3.93],
                 xticklabels=['True','Predicted','Top-1\nerror','Top-3\nerror','P(true)'])
        bottom=axis.secondary_xaxis('bottom')
        bottom.set_xticks([left,left+.5,right],labels=['0','0.5','1'])
        if six_tracks:
            entropy_left=4.78
            for value in [0,.5,1]:
                axis.plot([entropy_left+value]*2,[lower.min(),upper.max()],color='#cbd4d9',lw=.6,zorder=0)
            endpoint=entropy_left+frame.entropy_normalized.to_numpy()
            vertices[:,:,0]=np.column_stack([np.full(len(frame),entropy_left),endpoint,endpoint,np.full(len(frame),entropy_left)])
            axis.add_collection(PolyCollection(vertices.copy(),facecolors='#9566ab',edgecolors='none',rasterized=True))
            axis.set(xlim=(-.03,5.83),xticks=[.5,1.68,2.49,2.99,3.93,5.28],
                     xticklabels=['True','Predicted','Top-1\nerror','Top-3\nerror','P(true)','Entropy'])
            bottom.set_xticks([left,left+.5,right,entropy_left,entropy_left+.5,entropy_left+1],labels=['0','0.5','1','0','0.5','1'])
        bottom.tick_params(labelsize=8,length=2,pad=2)
        for spine in bottom.spines.values():spine.set_visible(False)
    axis.xaxis.tick_top();axis.tick_params(axis='x',length=0,pad=4)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
    scores = (f'Accuracy {frame.correct.mean():.1%} · Top-3 accuracy {frame.top3_correct.mean():.1%}'
              if five_tracks else f'{frame.correct.mean():.1%} accuracy · {len(frame):,} rows')
    axis.set_title(f'{frame.well_id.iloc[0]}\n{scores}',
                   fontsize=10,pad=34 if five_tracks else 24)
    for spine in axis.spines.values():
        spine.set_visible(False)


def render_profiles(args,frame,wells,path,columns,detail=False):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    rows = math.ceil(len(wells)/columns)
    fig,axes = plt.subplots(rows,columns,figsize=(columns*4.1,rows*(7.0 if detail else 5.1)),squeeze=False)
    for axis,well in zip(axes.flat,wells):
        draw_well(axis,frame.loc[frame.well_id==well],args.max_gap_m,args.style)
    for axis in list(axes.flat)[len(wells):]:
        axis.set_visible(False)
    fig.suptitle('FORCE test wells · true vs predicted lithology\n'
        f'Full V06 model · 32+8 train+validation context · full test accuracy {frame.correct.mean():.2%}',
        fontsize=16,y=.985)
    handlers={}
    if args.style=='texture':
        from plotting.lithology_texture_tracks import legend_handles
        handles,handlers=legend_handles()
    else:
        handles = [Patch(facecolor=color,label=label) for label,color in COLORS.items()]
    handles.append(Patch(facecolor='#ce4949',label='Incorrect prediction (error track)'))
    fig.legend(handles=handles,labels=list(COLORS)+['Incorrect prediction (error track)'],handler_map=handlers,**({'handlelength':3,'handleheight':1.8} if args.style=='texture' else {}),loc='lower center',bbox_to_anchor=(.5,.025),ncol=4,frameon=False,fontsize=10)
    fig.text(.5,.012,f'White gaps: no plotted sample coverage. Profiles use mapped well identities; '
        f'{frame.well_id.isna().sum():,} unmapped rows remain in the full-test accuracy. '
        f'Maximum support per sample: {args.max_gap_m:g} m.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.055,right=.985,top=.88 if detail else .92,
                        bottom=.10 if detail else .08,wspace=.48,hspace=.25 if detail else .40)
    if args.style=='texture':
        path=path.with_stem(path.stem+'_textures')
        fig.text(.5,.002,'AI-generated illustrative rock textures; not photographs of these wells.',ha='center',fontsize=9)
    fig.savefig(path,dpi=180,bbox_inches='tight',facecolor='white');plt.close(fig)
    print(f'Wrote {path}',flush=True)



def add_cached_entropy(frame,cache):
    """Shannon entropy normalized by log(K), aligned by the original query IDs."""
    metadata=json.loads((cache/'manifest.json').read_text())
    if fingerprint(cache/'probabilities.npz')!=metadata['probabilities_sha256']:
        raise ValueError('Class probability matrix checksum differs')
    with np.load(cache/'probabilities.npz') as stored:
        probabilities=stored['probabilities'].astype(np.float64)
        positions=pd.Index(stored['query_id']).get_indexer(frame.query_id)
        if (positions<0).any():raise ValueError('Queries missing from probability cache')
        probabilities=probabilities[positions]
    np.testing.assert_allclose(probabilities.sum(1),1,atol=1e-5)
    logs=np.zeros_like(probabilities)
    np.log(probabilities,out=logs,where=probabilities>0)
    result=frame.copy()
    result['entropy_normalized']=np.clip(-(probabilities*logs).sum(1)/np.log(probabilities.shape[1]),0,1)
    return result


def render_five_tracks(args,frame):
    """Five quantitative tracks per well, on an exact 16:9 canvas."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    six_tracks=getattr(args,'six_tracks',False)
    wells=sorted(frame.well_id.dropna().unique())
    rows=math.ceil(len(wells)/5)
    fig,axes=plt.subplots(rows,5,figsize=(32,18),squeeze=False)
    for axis,well in zip(axes.flat,wells):
        draw_well(axis,frame[frame.well_id==well],args.max_gap_m,args.style,five_tracks=True,six_tracks=six_tracks)
        axis.tick_params(axis='x',labelsize=9)
        axis.tick_params(axis='y',labelsize=9)
    for axis in list(axes.flat)[len(wells):]:axis.set_visible(False)
    fig.suptitle('FORCE test wells · true and predicted lithology',fontsize=22,y=.985)
    protocol = ('32+8 context; measured test-well logs available; lithology labels withheld'
                if getattr(args,'context_protocol','spatial-holdout')=='measured-logs'
                else '32+8 train+validation context; spatially held-out logs excluded')
    fig.text(.5,.958,f'Base V06 · {protocol} · '
             f'Top-1 accuracy {frame.correct.mean():.2%} · Top-3 accuracy {frame.top3_correct.mean():.2%}',
             ha='center',fontsize=13)
    handlers={}
    if args.style=='texture':
        from plotting.lithology_texture_tracks import legend_handles
        handles,handlers=legend_handles()
    else:handles=[Patch(facecolor=color) for color in COLORS.values()]
    handles += [Patch(facecolor='#ce4949'),Patch(facecolor='#e8ecee'),Patch(facecolor='#218c91')]
    labels=list(COLORS)+['True class outside top 1 / top 3','True class inside top 1 / top 3','Probability of true class']
    if six_tracks:
        handles.append(Patch(facecolor='#9566ab'));labels.append('Normalized predictive entropy')
    fig.legend(handles,labels,handler_map=handlers,loc='lower center',bbox_to_anchor=(.5,.028),
               ncol=7,frameon=False,fontsize=11,handlelength=3,handleheight=1.7,columnspacing=1.6)
    note='White gaps: no plotted samples. Error tracks: red = incorrect. P(true): probability assigned to the observed lithology.'
    if args.style=='texture':note+=' Rock textures are AI-generated illustrations.'
    if six_tracks:note+=' Entropy: 0 = one class certain; 1 = all 11 classes equally probable.'
    fig.text(.5,.012,note,ha='center',fontsize=10)
    fig.subplots_adjust(left=.035,right=.985,top=.885,bottom=.12,wspace=.32,hspace=.59)
    suffix='_textures' if args.style=='texture' else ''
    if getattr(args,'context_protocol','measured-logs')=='spatial-holdout':suffix+='_spatial_holdout_context'
    path=args.output/f'force_test_true_vs_prediction_all_wells_{6 if six_tracks else 5}tracks{suffix}.png'
    fig.savefig(path,dpi=180,facecolor='white');plt.close(fig)
    per=frame.dropna(subset=['well_id']).groupby('well_id').agg(samples=('correct','size'),top1_accuracy=('correct','mean'),top3_accuracy=('top3_correct','mean'),mean_true_probability=('true_probability','mean'))
    per.to_csv(args.output/'per_well_probability_metrics.csv')
    print(f'Wrote {path}',flush=True)


def render(args):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/ten-force-lithology-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frame_path = args.output/'predictions_with_wells.parquet'
    manifest = json.loads((args.output/'manifest.json').read_text())
    if fingerprint(frame_path) != manifest['sha256']:
        raise ValueError('Prediction/well cache checksum differs; run --stage prepare')
    frame = pd.read_parquet(frame_path)
    if args.five_tracks or args.six_tracks:
        if args.context_protocol=='measured-logs':
            from plotting.correct_force_plot_context import corrected_frame
            render_five_tracks(args,corrected_frame(args.output))
            return
        cache=args.output/'class_probabilities'
        metadata=json.loads((cache/'manifest.json').read_text())
        if metadata['inputs']['queries_sha256']!=fingerprint(frame_path) or metadata['enriched_sha256']!=fingerprint(cache/'predictions_with_probabilities.parquet'):
            raise ValueError('Class probability cache is stale; rerun plotting.cache_force_lithology_probabilities')
        enriched=pd.read_parquet(cache/'predictions_with_probabilities.parquet')
        cols=['query_id','lat','lon','depth','observed','prediction']
        pd.testing.assert_frame_equal(frame[cols].sort_values('query_id').reset_index(drop=True),enriched[cols].sort_values('query_id').reset_index(drop=True))
        if args.six_tracks:enriched=add_cached_entropy(enriched,cache)
        render_five_tracks(args,enriched)
        return
    assert frame.correct.eq(frame.observed.eq(frame.prediction)).all()
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    per_well = frame.dropna(subset=['well_id']).groupby('well_id').agg(
        samples=('correct','size'),accuracy=('correct','mean'),
        min_depth_m=('depth','min'),max_depth_m=('depth','max')).reset_index()
    per_well.to_csv(args.output/'per_well_metrics.csv',index=False)
    wells = per_well.sort_values('well_id').well_id.tolist()
    render_profiles(args,frame,wells,args.output/'force_test_true_vs_prediction_all_wells.png',columns=5)
    if args.well:
        unknown = set(args.well)-set(wells)
        if unknown:
            raise ValueError(f'Unknown wells {unknown}; available: {wells}')
        selected = args.well
    else:
        ranked = per_well.sort_values(['accuracy','well_id'])
        selected = ranked.iloc[np.unique(np.round(np.linspace(0,len(ranked)-1,min(6,len(ranked)))).astype(int))].well_id.tolist()
    render_profiles(args,frame,selected,args.output/'force_test_true_vs_prediction_detail.png',
                    columns=min(3,len(selected)),detail=True)
    if args.style=='texture':
        return
    labels = list(COLORS)
    confusion = pd.crosstab(frame.observed,frame.prediction).reindex(index=labels,columns=labels,fill_value=0)
    confusion.to_csv(args.output/'confusion_counts.csv')
    fraction = confusion.to_numpy()/confusion.sum(axis=1).to_numpy()[:,None]*100
    fig,axis = plt.subplots(figsize=(11.5,10))
    image = axis.imshow(fraction,cmap='Blues',vmin=0,vmax=100)
    axis.set(xticks=range(len(labels)),yticks=range(len(labels)),xticklabels=labels,
        yticklabels=[f'{label} ({confusion.loc[label].sum():,})' for label in labels],
        xlabel='Predicted lithology',ylabel='True lithology (sample count)',
        title=f'Full FORCE test sample · V06 · accuracy {frame.correct.mean():.2%}')
    plt.setp(axis.get_xticklabels(),rotation=45,ha='right')
    for i in range(len(labels)):
        for j in range(len(labels)):
            count = confusion.iloc[i,j]
            if count:
                axis.text(j,i,f'{count:,}\n{fraction[i,j]:.1f}%',ha='center',va='center',
                    fontsize=7.5,color='white' if fraction[i,j]>50 else '#24333b')
    fig.colorbar(image,ax=axis,label='Percentage within true class')
    fig.tight_layout()
    path = args.output/'force_test_confusion.png'
    fig.savefig(path,dpi=180,bbox_inches='tight',facecolor='white');plt.close(fig)
    totals = dict(model='runs/bigbase5/v06_4node/best.pt',context_splits=['train','val'],
        target_context=32,other_context=8,test_rows=len(frame),accuracy=float(frame.correct.mean()),
        identified_rows=int(frame.well_id.notna().sum()),unidentified_rows=int(frame.well_id.isna().sum()),
        named_wells=len(wells),detail_wells=selected,
        detail_selection='User-selected' if args.well else 'Six evenly spaced ranks across per-well accuracy, including both extremes',
        max_sample_support_m=args.max_gap_m)
    (args.output/'summary.json').write_text(json.dumps(totals,indent=2)+'\n')
    print(json.dumps(totals,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--six-tracks',action='store_true',help='Add normalized predictive entropy to the five-track overview')
    parser.add_argument('--context-protocol',choices=['measured-logs','spatial-holdout'],default='measured-logs',help='Five/six-track plots default to verified measured test-well log context; legacy spatial holdout uses a distinct filename')
    parser.add_argument('--five-tracks',action='store_true',help='16:9 overview with top-1/top-3 errors and true-class probability; requires probability cache')
    parser.add_argument('--style',choices=['color','texture'],default='color')
    parser.add_argument('--stage',choices=['prepare','plot','all'],default='all')
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--well',action='append',help='Named well to include in the detailed view; repeat for several')
    parser.add_argument('--max-gap-m',type=float,default=5.)
    args = parser.parse_args();os.chdir(ROOT)
    if args.max_gap_m<=0:
        parser.error('--max-gap-m must be positive')
    args.output.mkdir(parents=True,exist_ok=True)
    if args.stage in ('prepare','all'):
        prepare(args)
    if args.stage in ('plot','all'):
        render(args)


if __name__ == '__main__':
    main()
