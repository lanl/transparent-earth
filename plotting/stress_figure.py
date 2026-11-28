"""V06 stress paper figure: held-out predictions and metadata interventions."""
from pathlib import Path
from types import SimpleNamespace
import argparse, hashlib, inspect, json, os, subprocess, sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT/'paper_scripts/stress_figure'
OUT=ROOT/'plots/stress_figure/v06_32_8_target_holdout'
RUN=ROOT/'runs/bigbase5/v06_4node'
CONFIG=ROOT/'configs/bigbase5/v06_evaluation.yaml'
COHORT=ROOT/'plots/bigbase5/v06_stress_metadata_diverse24'
SOURCE=ROOT/'data/parquet/stress_AI_ready.parquet'
FM=('FMS','FMA','FMF')

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def queries():
    f=pd.read_parquet(SOURCE);f['row_id']=np.arange(len(f))
    return f[f.lat.between(7,84)&f.lon.between(-180,-50)&f.QUALITY.isin(list('ABC'))&f.TYPE.isin((*FM,'BO'))].copy()

def signature(devices):
    return dict(checkpoint=digest(RUN/'best.pt'),config=digest(CONFIG),source=digest(SOURCE),workers=len(devices.split(',')),
        selection=inspect.getsource(queries),worker=inspect.getsource(worker),
        dependencies={p:digest(ROOT/p) for p in ['plotting/inference.py','plotting/analyze_bigbase5_modality_attention.py','inference_runtime.py','data.py','model.py']})

def valid(path,sig):
    try:
        m=json.loads(path.with_suffix('.json').read_text());return m['inputs']==sig and m['sha256']==digest(path)
    except (OSError,KeyError,ValueError):return False

def worker(args):
    import torch
    from plotting.analyze_bigbase5_modality_attention import load_predictor,build_regular_context
    from evaluations.evaluate_bigbase2_benchmarks import configured_target_context_exclusions
    from inference_runtime import decode_values
    torch.set_num_threads(2)
    cfg,p=load_predictor(SimpleNamespace(config=CONFIG,run_dir=RUN,device=args.device,context_splits=('train','val')))
    t=p._table('stress_azi');f=queries().iloc[args.worker::len(args.devices.split(','))].copy();ids=f.row_id.to_numpy()
    assert np.isin(ids,t.rows_for_split('test','block')).all()
    for col,values in [('lat',t.lat),('lon',t.lon),('depth_m',t.depth)]:np.testing.assert_allclose(f[col],values[ids],rtol=1e-6)
    f['lat']=t.lat[ids];f['lon']=t.lon[ids];f['depth']=t.depth[ids]
    excluded=configured_target_context_exclusions(cfg).get('stress_azi',[]);probs=[]
    for start in range(0,len(f),16):
        b=f.iloc[start:start+16];built=build_regular_context(p,t,b,excluded)
        with torch.inference_mode():probs.append(p._predict_pmf_built_batch(t.name,t,built,True))
        if start%256==0:print(start+len(b),'/',len(f),flush=True)
    pmf=np.concatenate(probs);np.testing.assert_allclose(pmf.sum(1),1,atol=1e-5)
    dest=OUT/f'worker_{args.worker}.npz'
    np.savez_compressed(dest,row_id=ids,probabilities=pmf,bin_centers=t.codec.bin_centers,prediction=decode_values(t,pmf))
    dest.with_suffix('.json').write_text(json.dumps(dict(inputs=signature(args.devices),sha256=digest(dest)),indent=2))

def infer(args):
    from train import load_config
    from spatial_index_service import launch_configured_node_local_service
    OUT.mkdir(parents=True,exist_ok=True);sig=signature(args.devices);devices=args.devices.split(',')
    missing=[i for i in range(len(devices)) if not valid(OUT/f'worker_{i}.npz',sig)]
    print('Stress inference cache:',len(devices)-len(missing),'/',len(devices),'shards valid',flush=True)
    svc=None;procs=[];streams=[]
    try:
        if missing:
            cfg=load_config(CONFIG);svc=launch_configured_node_local_service(cfg,CONFIG,local_rank=0,context_specs_override=(('block',('train','val')),('block',('train','val','test'))))
            if svc:svc.wait_ready(1800)
        for i in missing:
            stream=(OUT/f'gpu_{i}.log').open('w');streams.append(stream)
            procs.append(subprocess.Popen([sys.executable,'-u','-m','plotting.stress_figure','--worker',str(i),'--devices',args.devices,'--device',f'cuda:{devices[i]}'],stdout=stream,stderr=subprocess.STDOUT))
        statuses=[p.wait() for p in procs]
        if any(statuses):raise RuntimeError(f'Inference workers failed: {statuses}')
    finally:
        for p in procs:
            if p.poll() is None:p.terminate()
        for p in procs:p.wait()
        for s in streams:s.close()
        if svc:svc.close()
    arrays=[]
    for i in range(len(devices)):
        path=OUT/f'worker_{i}.npz';assert valid(path,sig)
        with np.load(path) as z:arrays.append({k:z[k].copy() for k in z.files})
    ids=np.concatenate([a['row_id'] for a in arrays]);order=np.argsort(ids);f=queries().sort_values('row_id').reset_index(drop=True)
    np.testing.assert_array_equal(ids[order],f.row_id)
    f['prediction']=np.concatenate([a['prediction'] for a in arrays])[order]
    diff=abs(f.prediction-f.AZI)%180;f['absolute_error_degrees']=np.minimum(diff,180-diff)
    f['group']=np.where(f.TYPE.isin(FM),'Focal mechanism','Borehole breakout')
    f.to_csv(OUT/'predictions.csv',index=False)
    np.savez_compressed(OUT/'probabilities.npz',row_id=f.row_id,probabilities=np.concatenate([a['probabilities'] for a in arrays])[order],bin_centers=arrays[0]['bin_centers'])
    # Existing diversity cohort is a separate, cached experiment; verify its model/protocol.
    cohort_command = [sys.executable, '-m', 'plotting.plot_bigbase5_stress_attention_groups',
                      '--run-dir', str(RUN), '--config', str(CONFIG), '--output', str(COHORT),
                      '--device', 'cuda:' + args.devices.split(',')[0]]
    subprocess.run([*cohort_command, '--metadata-cohort', '24'], check=True)
    subprocess.run([*cohort_command, '--cohort-distances'], check=True)
    m=json.loads((COHORT/'cohort_protocol.json').read_text())
    assert m['inputs']['checkpoint']['sha256']==digest(RUN/'best.pt') and m['inputs']['config']['sha256']==digest(CONFIG)
    assert m['cache']['sha256']==digest(COHORT/'cohort_predictions_attention.npz')
    (OUT/'protocol.json').write_text(json.dumps(dict(inputs=sig,predictions_sha256=digest(OUT/'predictions.csv'),metadata_cohort_sha256=digest(COHORT/'cohort_predictions_attention.npz'),point_prediction='axial circular mean, 180-degree periodicity',context='32+8 target_holdout; recorded query and context metadata'),indent=2))

def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cf
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from pyproj import Geod
    f=pd.read_csv(OUT/'predictions.csv');cohort=pd.read_csv(COHORT/'paired_results.csv');z=np.load(COHORT/'cohort_predictions_attention.npz')
    np.testing.assert_array_equal(cohort.row_id,z['row_id'])
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert protocol['predictions_sha256']==digest(OUT/'predictions.csv')
    assert protocol['metadata_cohort_sha256']==digest(COHORT/'cohort_predictions_attention.npz')
    # Common quality-C comparison alongside the full accepted A-C cohort.
    metrics=[]
    for quality in ['A–C','C']:
        for group in ['Focal mechanism','Borehole breakout']:
            sub=f[(f.group==group)&(True if quality=='A–C' else f.QUALITY.eq('C'))]
            metrics.append(dict(quality=quality,group=group,count=len(sub),mae_degrees=float(sub.absolute_error_degrees.mean()),median_error_degrees=float(sub.absolute_error_degrees.median())))
    metrics=pd.DataFrame(metrics);metrics.to_csv(OUT/'performance_by_indicator.csv',index=False);print(metrics.to_string(index=False),flush=True)
    mapped=f[f.TYPE.isin(FM)].sort_values('row_id').copy()
    assert set(cohort.row_id).issubset(set(mapped.row_id)), 'Every circled site must have plotted observations and predictions'
    mapped.to_csv(OUT/'map_observations.csv',index=False)
    teal='#128a79';orange='#ca7839';blue='#315b80';purple='#8054a6';breakout_charcoal='#55565a'
    site_colors={site:purple for site in cohort.ID}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.titlesize':9,'axes.labelsize':8.5,'xtick.labelsize':8,'ytick.labelsize':8})
    fig=plt.figure(figsize=(7.2,8.1),layout='constrained');grid=fig.add_gridspec(3,2,height_ratios=[1,1,1.25],hspace=.07,wspace=.10)
    proj=ccrs.LambertConformal(central_longitude=-110,central_latitude=45,standard_parallels=(30,60));geo=ccrs.PlateCarree();geod=Geod(ellps='WGS84')
    ax=fig.add_subplot(grid[:2,:],projection=proj);ax.set_extent([-150,-50,8,80],crs=geo)
    ax.add_feature(cf.OCEAN.with_scale('50m'),facecolor='#edf3f6');ax.add_feature(cf.LAND.with_scale('50m'),facecolor='#f7f5f0');ax.coastlines('50m',color='#808b91',linewidth=.35);ax.add_feature(cf.BORDERS.with_scale('50m'),edgecolor='#a8b0b3',linewidth=.35)
    gl=ax.gridlines(draw_labels=True,linewidth=.3,color='#b6c3ca',alpha=.55,x_inline=False,y_inline=False);gl.top_labels=False;gl.right_labels=False;gl.rotate_labels=False;gl.xlabel_style={'size':7};gl.ylabel_style={'size':7}
    # Unequal lengths and widths leave the observed orientation visible beneath agreement.
    for col,color,length,width,layer in [('AZI',blue,150000,1.05,3),('prediction',orange,78000,.50,4)]:
        lon=mapped.lon.to_numpy();lat=mapped.lat.to_numpy();angle=mapped[col].to_numpy()
        x1,y1,_=geod.fwd(lon,lat,angle,np.full(len(mapped),length/2));x2,y2,_=geod.fwd(lon,lat,angle+180,np.full(len(mapped),length/2))
        a=proj.transform_points(geo,x1,y1)[:,:2];b=proj.transform_points(geo,x2,y2)[:,:2]
        ax.add_collection(LineCollection(np.stack([a,b],axis=1),colors=color,linewidths=width,alpha=.95,zorder=layer))
    ax.set_title('(a) North American stress: observations and predictions on test data',loc='left',fontweight='bold',pad=8)
    ax.legend(handles=[Line2D([0],[0],color=blue,lw=1.7,label='Observed SHmax'),Line2D([0],[0],color=orange,lw=1.3,label='Transparent Earth')],loc='lower left',fontsize=7,framealpha=.88,edgecolor='none',title='Focal-mechanism stress · A–C',title_fontsize=7,borderpad=.4,labelspacing=.35,handlelength=2)
    # Mark the worked example without obscuring the orientation segments.
    example=cohort[cohort.ID.eq('wsm205019')].iloc[0]
    for r in cohort.itertuples():
        marker_size=130 if r.ID=='wsm205019' else 95
        ax.scatter([r.lon],[r.lat],transform=geo,s=marker_size,facecolors='none',edgecolors='white',linewidths=4.4,alpha=.5,zorder=5)
        ax.scatter([r.lon],[r.lat],transform=geo,s=marker_size,facecolors='none',edgecolors=[site_colors[r.ID]],linewidths=1.5,alpha=1,zorder=5.1)
    xy=proj.transform_point(example.lon,example.lat,geo)
    ax=fig.add_subplot(grid[2,1])
    ranked=cohort.sort_values('FMS_fm_share_percent',ascending=False);y=np.arange(len(ranked));height=.36
    ax.barh(y-height/2,ranked.FMS_fm_share_percent,height=height,color=teal,label='Single focal mechanism')
    ax.barh(y+height/2,ranked.BO_fm_share_percent,height=height,color=breakout_charcoal,label='Borehole breakout')
    location_labels=[f"{abs(r.lat):.1f}°{'N' if r.lat>=0 else 'S'}, {abs(r.lon):.1f}°{'E' if r.lon>=0 else 'W'}" for r in ranked.itertuples()]
    ax.set_yticks(y,location_labels,fontsize=7);ax.invert_yaxis();ax.set_ylim(len(ranked)-.4,-1.5)
    for tick in ax.get_yticklabels():
        tick.set_color('#333333')
    ax.set_xlabel('Focal-mechanism attention (%)');ax.set_title('(c) Breakout metadata reduces\nfocal-mechanism attention',loc='left',fontweight='bold',fontsize=8.5)
    ax.legend(frameon=False,fontsize=7,loc='lower right')
    ax=fig.add_subplot(grid[2,0])
    distance_protocol=json.loads((COHORT/'focal_distance_protocol.json').read_text())
    assert distance_protocol['csv']['sha256']==digest(COHORT/'focal_attention_by_distance.csv')
    assert distance_protocol['inputs']['checkpoint']['sha256']==digest(RUN/'best.pt')
    assert distance_protocol['inputs']['config']['sha256']==digest(CONFIG)
    raw=pd.read_csv(COHORT/'focal_attention_by_distance.csv')
    assert set(raw.ID)==set(cohort.ID)
    edges=np.array([0,.1,.3,1,3,10,30,100,300,1000,3000,10000,20000])
    raw['bin']=pd.cut(raw.distance_km,edges,right=False,labels=False)
    assert raw['bin'].notna().all()
    # Total attention mass per distance bin, averaged over all 24 queries.
    # Sites with no focal tokens in a bin contribute zero.
    site=raw.groupby(['ID','bin']).FMS_attention_percent.sum().unstack(fill_value=0)
    curve=site.mean(axis=0)
    np.testing.assert_allclose(curve.sum(),raw.groupby('ID').FMS_attention_percent.sum().mean())
    left=edges[curve.index.to_numpy(dtype=int)];right=edges[curve.index.to_numpy(dtype=int)+1]
    distance=np.where(left==0,right/2,np.sqrt(left*right))
    ax.plot(distance,curve,color=teal,lw=2,marker='o',ms=4)
    ax.fill_between(distance,0,curve,color=teal,alpha=.10)
    ax.set_xscale('symlog',linthresh=1)
    ax.set(xlim=(0,700),ylim=(0,None),xlabel='Distance to focal mechanism (km)\nLinear below 1 km, logarithmic above',ylabel='Combined focal-mechanism attention (%)')
    ax.set_xticks([0,1,10,100],['0','1','10','100'])
    ax.set_title('(b) Attention concentrates on\nnearby focal mechanisms',loc='left',fontweight='bold',fontsize=8.5)
    for ax in fig.axes[1:]:ax.spines[['top','right']].set_visible(False);ax.grid(axis='x' if ax is fig.axes[1] else 'y',alpha=.14);ax.set_axisbelow(True)
    # Frame the complete attention panel, including its title and tick labels.
    from matplotlib.patches import FancyBboxPatch
    fig.get_layout_engine().set(w_pad=.10,h_pad=.10)
    fig.canvas.draw()
    fig.set_layout_engine('none')
    # Bring the metadata panel closer to the distance panel.
    panel_c=fig.axes[1]
    position=panel_c.get_position()
    panel_c.set_position([position.x0-.045,position.y0,position.width,position.height])
    # Keep the distance-panel axis label inside the shared page alignment.
    panel_b=fig.axes[2]
    position=panel_b.get_position()
    panel_b.set_position([position.x0+.045,position.y0,position.width-.045,position.height])
    # Map and lower-panel frame share the same left and right edges.
    map_ax=fig.axes[0]
    map_ax.set_position([.055,.465,.925,.50])
    # Fill the allocated width without stretching the geographic projection.
    # Trim the northern/southern margins rather than add empty Pacific ocean.
    x0,x1=map_ax.get_xlim();y0,y1=map_ax.get_ylim()
    height=(x1-x0)/(.925*7.2/(.50*8.1))
    center=(y0+y1)/2
    site_xy=proj.transform_points(geo,cohort.lon.to_numpy(),cohort.lat.to_numpy())
    lower=min(center-height/2,float(site_xy[:,1].min())-180000)
    upper=max(center+height/2,float(site_xy[:,1].max())+180000)
    map_ax.set_ylim(lower,upper)
    # Keep circled sites fully inside the frame while preserving map aspect.
    required_width=(upper-lower)*(.925*7.2/(.50*8.1))
    map_ax.set_xlim(x0,x0+required_width)
    map_ax.set_anchor('N')
    fig.canvas.draw()
    from matplotlib.transforms import Bbox
    bounds=Bbox.union([panel.get_tightbbox(fig.canvas.get_renderer()) for panel in fig.axes[1:3]]).transformed(fig.transFigure.inverted())
    pad=.007
    for panel in fig.axes[1:3]:panel.set_facecolor('none')
    # FancyBboxPatch expands by its 0.003 padding on either side.
    map_bounds=map_ax.get_position()
    frame_left=map_bounds.x0+.003;frame_right=map_bounds.x1-.003
    fig.add_artist(FancyBboxPatch((frame_left,bounds.y0-pad),frame_right-frame_left,bounds.height+2*pad,
        boxstyle='round,pad=0.003,rounding_size=0.006',transform=fig.transFigure,
        facecolor='#f1ebf6',edgecolor=purple,linewidth=1.5,zorder=-1,clip_on=False))
    ax=fig.add_axes([.735,.775,.235,.155],facecolor='white')
    bins=z['bin_centers']
    arc_widths = {}
    for c,col,label in [('FMS',teal,'Single focal mechanism'),('BO',breakout_charcoal,'Borehole breakout')]:
        prob = z[c+'__probabilities'][example.name]
        ax.plot(bins,100*prob,color=col,label=label,lw=1.5)
        ax.fill_between(bins,0,100*prob,color=col,alpha=.13)
        # Duplicate the circle so candidate intervals can cross 180°.
        cumulative = np.r_[0., np.cumsum(np.tile(prob, 2), dtype=np.float64)]
        starts = np.arange(len(prob))
        ends = np.searchsorted(cumulative, cumulative[starts] + 0.5 * cumulative[len(prob)])
        arc_widths[c] = (ends - starts).min() * (bins[1] - bins[0])
    ax.set(xlim=(0,180),xticks=[0,45,90,135,180])
    ax.legend(frameon=False,fontsize=6,loc='upper right',bbox_to_anchor=(1.055,1),handlelength=1.3,handletextpad=.5)
    widths=(f"50% interval width\nFocal mechanism: {arc_widths['FMS']:g}°"
            f"\nBreakout: {arc_widths['BO']:g}°")
    ax.text(.97,.64,widths,transform=ax.transAxes,ha='right',va='top',fontsize=6.5,color='#444444')
    ax.set_xlabel('SHmax azimuth (°)',fontsize=7);ax.set_ylabel('Probability per 1° bin (%)',fontsize=7)
    ax.tick_params(labelsize=7);ax.spines[['top','right']].set_visible(False)
    ax.patch.set_alpha(1)
    fig.canvas.draw()
    inset_bounds=ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    fig.add_artist(FancyBboxPatch((inset_bounds.x0-.005,inset_bounds.y0-.005),inset_bounds.width+.01,inset_bounds.height+.01,
        boxstyle='round,pad=0.003,rounding_size=0.006',transform=fig.transFigure,
        facecolor='white',edgecolor='#bfc4c8',linewidth=.7,zorder=0.5,clip_on=False))
    ax.set_zorder(1)
    from matplotlib.patches import ConnectionPatch
    site_figure=fig.transFigure.inverted().transform(fig.axes[0].transData.transform(xy))
    fig.add_artist(ConnectionPatch(xyA=xy,coordsA=fig.axes[0].transData,
        xyB=(inset_bounds.x0-.008,site_figure[1]),coordsB=fig.transFigure,
        color=purple,linewidth=1.2,shrinkA=6,zorder=2,clip_on=False))

    PAPER.mkdir(parents=True,exist_ok=True)
    fig.savefig(PAPER/'stress_figure.png',dpi=1200)
    # Preserve vector text, map strokes, and curves for publication.
    with plt.rc_context({'pdf.fonttype':42}):
        fig.savefig(PAPER/'stress_figure.pdf')
    plt.close(fig);z.close()
    print('Wrote',PAPER/'stress_figure.png','map sites',len(mapped),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['all','infer','plot'],default='all');p.add_argument('--devices',default='0,1,2,3,4,5,6,7');p.add_argument('--worker',type=int);p.add_argument('--device',default='cuda:0');args=p.parse_args();os.chdir(ROOT)
    if args.worker is not None:return worker(args)
    if args.stage in ('all','infer'):infer(args)
    if args.stage in ('all','plot'):plot()
if __name__=='__main__':main()
