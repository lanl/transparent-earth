"""Cached V06 global SHmax prediction and plotting on a one-degree grid."""
from pathlib import Path
from types import SimpleNamespace
import argparse,json,hashlib,subprocess,sys,os,inspect
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
INDICATOR='FMS'
INDICATOR_LABEL='Single focal mechanism'
OUT=ROOT/'plots/bigbase5/v06_global_shmax_1deg_3km_FMS_C'
RUN=ROOT/'runs/bigbase5/v06_4node'
CONFIG=ROOT/'configs/bigbase5/v06_evaluation.yaml'

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def grid():
    lon,lat=np.meshgrid(np.arange(-179.5,180,1),np.arange(-89.5,90,1))
    return lat.ravel(),lon.ravel()

def embedding():
    from train import load_config
    from modality_catalog import load_configured_row_metadata,render_row_metadata_description
    from scripts.build_modality_embeddings import ENCODERS,encoder_prompt
    c=load_config(CONFIG);r=load_configured_row_metadata(c['model'],c['data']['modalities'],config_path=CONFIG)
    mid=[s['name'] for s in c['data']['modalities']].index('stress_azi')
    fields=[f for f in r['catalog']['modalities']['stress_azi'] if f['type']=='categorical']
    values={'TYPE':INDICATOR,'QUALITY':'C'}
    text=render_row_metadata_description(r['descriptions'][r['fallback_ids'][mid]],fields,[values.get(f['column'],r['catalog']['missing_value']) for f in fields])
    enc=ENCODERS['embeddinggemma-2'];sig=dict(description=text,encoder=enc)
    p=OUT/'query_embedding.npz';m=OUT/'query_embedding.json'
    if p.exists() and m.exists() and json.loads(m.read_text())==sig:return
    from sentence_transformers import SentenceTransformer
    model=SentenceTransformer(enc['model'],revision=enc['revision'],device='cuda:0',model_kwargs=enc.get('model_kwargs'),config_kwargs=enc.get('config_kwargs'),local_files_only=True)
    prompt_name,_=encoder_prompt(model,enc)
    vector=model.encode([text],prompt_name=prompt_name,normalize_embeddings=True,convert_to_numpy=True).astype(np.float32)
    assert np.isfinite(vector).all()
    np.savez_compressed(p,embedding=vector);m.write_text(json.dumps(sig,indent=2))
    print('Cached query text embedding',text,flush=True)

def signature():
    return dict(checkpoint=digest(RUN/'best.pt'),config=digest(CONFIG),query_embedding=digest(OUT/'query_embedding.npz'),code=hashlib.sha256((inspect.getsource(grid)+inspect.getsource(worker)).encode()).hexdigest(),resolution_degrees=1,depth_m=3000,metadata={'TYPE':INDICATOR,'QUALITY':'C','REGIME':None,'METHOD':None,'CRUST':None,'SD':None},context='32 target train+val, 8 per other modality train+val+test',point_estimate='axial circular mean')

def valid(i,sig):
    p=OUT/f'worker_{i}.npz';m=p.with_suffix('.json')
    return p.exists() and m.exists() and json.loads(m.read_text())==sig

def worker(args):
    import torch
    from plotting.analyze_bigbase5_modality_attention import load_predictor
    from evaluations.evaluate_bigbase2_benchmarks import configured_target_context_exclusions
    from inference_runtime import decode_values
    torch.set_num_threads(2)
    _,p=load_predictor(SimpleNamespace(config=CONFIG,run_dir=RUN,device=f'cuda:{args.worker}',context_splits=('train','val')))
    t=p._table('stress_azi');assert t.spec.periodic_period==180
    v=np.load(OUT/'query_embedding.npz')['embedding'];qid=p.model.row_text_embeddings.shape[0]
    p.model.row_text_embeddings=torch.cat([p.model.row_text_embeddings,torch.as_tensor(v,device=p.device)],dim=0)
    lat,lon=grid();ids=np.arange(len(lat))[args.worker::8];lat=lat[ids];lon=lon[ids]
    excluded=configured_target_context_exclusions(p.config).get('stress_azi',[])
    mids=[i for i,n in enumerate(p.modalities) if n not in excluded];probs=[]
    for start in range(0,len(ids),4):
        a=lat[start:start+4];b=lon[start:start+4]
        built=p._build_context(a,b,np.full(len(a),3000.),t,mids,return_row_metadata=True,query_row_text_ids=np.full(len(a),qid),context_query_workers=1)
        with torch.inference_mode():probs.append(p._predict_pmf_built_batch(t.name,t,built,True))
        if start%512==0:print(start,'/',len(ids),flush=True)
    pmf=np.concatenate(probs);np.testing.assert_allclose(pmf.sum(1),1,atol=1e-5)
    np.savez_compressed(OUT/f'worker_{args.worker}.npz',grid_index=ids,probabilities=pmf,bin_centers=t.codec.bin_centers,prediction=decode_values(t,pmf))
    (OUT/f'worker_{args.worker}.json').write_text(json.dumps(signature(),indent=2))

def infer():
    from train import load_config
    from spatial_index_service import launch_configured_node_local_service
    sig=signature();missing=[i for i in range(8) if not valid(i,sig)]
    svc=None;procs=[];logs=[]
    try:
        if missing:
            c=load_config(CONFIG);svc=launch_configured_node_local_service(c,CONFIG,local_rank=0,context_specs_override=(('block',('train','val')),('block',('train','val','test'))))
            if svc:svc.wait_ready(1800)
        for i in missing:
            stream=(OUT/f'gpu_{i}.log').open('w');logs.append(stream)
            procs.append(subprocess.Popen([sys.executable,'-u','-m','plotting.global_shmax','--worker',str(i),'--indicator',INDICATOR],stdout=stream,stderr=subprocess.STDOUT))
        statuses=[p.wait() for p in procs]
        if any(statuses):raise RuntimeError(f'Workers failed: {statuses}')
    finally:
        for p in procs:
            if p.poll() is None:p.terminate()
        for p in procs:p.wait()
        for f in logs:f.close()
        if svc:svc.close()
    shards=[np.load(OUT/f'worker_{i}.npz') for i in range(8)]
    ids=np.concatenate([s['grid_index'] for s in shards]);order=np.argsort(ids);np.testing.assert_array_equal(ids[order],np.arange(64800))
    pmf=np.concatenate([s['probabilities'] for s in shards])[order];mean=np.concatenate([s['prediction'] for s in shards])[order]
    centers=shards[0]['bin_centers'];ang=centers*np.pi/90
    strength=np.hypot(pmf@np.cos(ang),pmf@np.sin(ang));lat,lon=grid()
    pd.DataFrame(dict(latitude=lat,longitude=lon,depth_m=3000,shmax_degrees=mean,axial_resultant_length=strength)).to_csv(OUT/'predictions.csv',index=False)
    np.savez_compressed(OUT/'probabilities.npz',probabilities=pmf,bin_centers=centers)
    (OUT/'protocol.json').write_text(json.dumps(sig,indent=2))

def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    import cartopy.crs as ccrs
    import cartopy.feature as cf
    from pyproj import Geod
    f=pd.read_csv(OUT/'predictions.csv');geo=ccrs.PlateCarree();proj=ccrs.Robinson()
    fig=plt.figure(figsize=(24,13));ax=fig.add_axes([.025,.12,.95,.78],projection=proj);ax.set_global()
    ax.add_feature(cf.OCEAN.with_scale('110m'),facecolor='#f4f7f9');ax.add_feature(cf.LAND.with_scale('110m'),facecolor='#e9e7e2')
    ax.coastlines('110m',linewidth=.45,color='#444b53',zorder=3)
    ax.gridlines(linewidth=.35,color='#87919a',alpha=.3,xlocs=np.arange(-180,181,30),ylocs=np.arange(-60,61,30))
    g=Geod(ellps='WGS84');half=np.full(len(f),35000.)
    x1,y1,_=g.fwd(f.longitude.to_numpy(),f.latitude.to_numpy(),f.shmax_degrees.to_numpy(),half)
    x2,y2,_=g.fwd(f.longitude.to_numpy(),f.latitude.to_numpy(),f.shmax_degrees.to_numpy()+180,half)
    p1=proj.transform_points(geo,x1,y1)[:,:2];p2=proj.transform_points(geo,x2,y2)[:,:2]
    good=np.isfinite(p1).all(1)&np.isfinite(p2).all(1)&(np.linalg.norm(p1-p2,axis=1)<1e6)
    lc=LineCollection(np.stack([p1[good],p2[good]],axis=1),cmap='twilight',norm=plt.Normalize(0,180),linewidths=.48,zorder=2)
    lc.set_array(f.shmax_degrees.to_numpy()[good]);ax.add_collection(lc)
    cb=fig.colorbar(lc,cax=fig.add_axes([.27,.075,.46,.018]),orientation='horizontal',ticks=[0,45,90,135,180])
    cb.ax.set_xticklabels(['0° / N–S','45° / NE–SW','90° / E–W','135° / NW–SE','180° / N–S']);cb.ax.tick_params(labelsize=11)
    cb.set_label('SHmax orientation clockwise from north (180° periodic)',fontsize=12)
    fig.text(.5,.95,'Global maximum horizontal stress orientation',ha='center',fontsize=24,weight='bold')
    fig.text(.5,.918,f'Transparent Earth 2 (V06) · 3 km depth · {INDICATOR_LABEL}, quality C · 1° grid',ha='center',fontsize=15)
    fig.text(.5,.025,'Axial circular mean · Other query metadata unspecified · 32+8 context with test stress labels withheld',ha='center',fontsize=11,color='#49525b')
    path=OUT/'global_shmax.png';fig.savefig(path,dpi=300,facecolor='white');plt.close(fig);print(path,flush=True)

def plot_probability_glyphs():
    """Render cached PMFs with approximately equal-area geographic sampling."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Wedge
    import cartopy.crs as ccrs
    import cartopy.feature as cf
    from pyproj import Geod
    frame=pd.read_csv(OUT/'predictions.csv')
    with np.load(OUT/'probabilities.npz') as cache:
        pmf=cache['probabilities'];centers=cache['bin_centers']
    lat,lon=grid()
    np.testing.assert_allclose(frame.latitude,lat);np.testing.assert_allclose(frame.longitude,lon)
    np.testing.assert_allclose(centers,np.arange(.5,180,1))
    np.testing.assert_allclose(pmf.sum(1),1,atol=1e-5)
    # Choose existing grid cells, thinning each latitude row by cos(latitude).
    selected=[]
    for row in range(1,180,3):
        if abs(lat[row*360])>80:continue
        count=max(1,round(120*np.cos(np.deg2rad(lat[row*360]))))
        desired=-180+(np.arange(count)+.5)*360/count
        columns=np.clip(np.rint(desired+179.5).astype(int),0,359)
        assert len(np.unique(columns))==count
        selected.extend((row*360+columns).tolist())
    ids=np.array(selected);f=frame.iloc[ids].copy();f.insert(0,'grid_index',ids)
    f.to_csv(OUT/'probability_glyph_locations.csv',index=False)
    # Sum three one-degree bins for readable glyphs, retaining multimodal shape.
    masses=pmf[ids].reshape(len(ids),60,3).sum(2)
    opacity=lambda probability: np.clip(np.asarray(probability)/.10,0,1)
    alpha=np.tile(opacity(masses),(1,2))
    bearings=np.arange(0,361,3,dtype=float)
    geo=ccrs.PlateCarree();proj=ccrs.Robinson();geod=Geod(ellps='WGS84')
    xy=proj.transform_points(geo,f.longitude.to_numpy(),f.latitude.to_numpy())[:,:2]
    # Project short geodesics to obtain the correct local bearing on this map,
    # then normalize their lengths so each displayed glyph is a circle.
    lons=np.broadcast_to(f.longitude.to_numpy()[:,None],(len(f),len(bearings)))
    lats=np.broadcast_to(f.latitude.to_numpy()[:,None],lons.shape)
    angles=np.broadcast_to(bearings,lons.shape)
    ex,ey,_=geod.fwd(lons.ravel(),lats.ravel(),angles.ravel(),np.full(lons.size,1000.))
    directions=proj.transform_points(geo,ex,ey)[:,:2].reshape(len(f),len(bearings),2)-xy[:,None,:]
    directions/=np.linalg.norm(directions,axis=2,keepdims=True)
    radius=95000.
    rim=xy[:,None,:]+radius*directions
    vertices=np.stack([np.broadcast_to(xy[:,None,:],rim[:,:-1,:].shape),rim[:,:-1,:],rim[:,1:,:]],axis=2).reshape(-1,3,2)
    color='#244d70';rgba=np.empty((alpha.size,4));rgba[:,:3]=to_rgb(color);rgba[:,3]=alpha.ravel()
    fig=plt.figure(figsize=(24,13));ax=fig.add_axes([.025,.16,.95,.74],projection=proj);ax.set_extent([-180,180,-80,80],crs=geo)
    ax.add_feature(cf.OCEAN.with_scale('110m'),facecolor='#f8fafb');ax.add_feature(cf.LAND.with_scale('110m'),facecolor='#eeece7')
    ax.add_collection(PolyCollection(vertices,facecolors=rgba,edgecolors='none',antialiased=False,zorder=2))
    ax.coastlines('110m',linewidth=.45,color='#6f777d',zorder=3)
    ax.gridlines(linewidth=.3,color='#87919a',alpha=.22,xlocs=np.arange(-180,181,30),ylocs=np.arange(-60,61,30))
    fig.text(.5,.952,'Global stress orientation and uncertainty',ha='center',fontsize=24,weight='bold')
    fig.text(.5,.918,f'Transparent Earth 2 (V06) · 3 km depth · {INDICATOR_LABEL}, quality C',ha='center',fontsize=15)
    fig.text(.5,.145,'Full directional distributions · 80°S–80°N · Approximately 3° spacing, thinned toward the poles',ha='center',fontsize=13)
    # Illustrative distributions use exactly the same opacity function as the map.
    for i,(label,kappa) in enumerate([('Broad uncertainty',0),('Moderate concentration',3),('Strong concentration',20)]):
        a=fig.add_axes([.22+i*.205,.045,.055,.072]);a.set_aspect('equal');a.set_xlim(-1.05,1.05);a.set_ylim(-1.05,1.05);a.axis('off')
        theta=np.deg2rad(np.arange(1.5,180,3));mass=np.exp(kappa*(np.cos(2*(theta-np.pi/4))-1));mass/=mass.sum()
        for b,al in zip(np.arange(0,360,3),np.tile(opacity(mass),2)):
            a.add_patch(Wedge((0,0),1,90-b-3,90-b,facecolor=color,alpha=float(al),edgecolor='none'))
        fig.text(.277+i*.205,.078,label,va='center',fontsize=12)
    fig.text(.5,.027,'Opacity proportional to probability per 3° sector · Fully opaque at 10% or higher · Opposite directions represent the same stress axis',ha='center',fontsize=11,color='#49525b')
    output=OUT/'global_shmax_probability_glyphs_3deg.png'
    fig.savefig(output,dpi=300,facecolor='white');plt.close(fig)
    (OUT/'probability_glyph_plot.json').write_text(json.dumps(dict(glyphs=len(ids),latitude_limits=[-80,80],spacing_degrees=3,longitude_count='round(120*cos(latitude))',angular_bins_degrees=3,alpha='min(1, sector_probability / 0.10)',radius_projected_m=radius,source_probabilities_sha256=digest(OUT/'probabilities.npz')),indent=2))
    print(output,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--stage',choices=['all','embedding','plot','glyphs'],default='all');ap.add_argument('--worker',type=int);ap.add_argument('--indicator',choices=['FMS','BO'],default='FMS');args=ap.parse_args()
    INDICATOR=args.indicator;INDICATOR_LABEL={'FMS':'Single focal mechanism','BO':'Borehole breakout'}[INDICATOR]
    OUT=ROOT/f'plots/bigbase5/v06_global_shmax_1deg_3km_{INDICATOR}_C'
    OUT.mkdir(parents=True,exist_ok=True)
    if args.worker is not None:worker(args)
    elif args.stage=='embedding':embedding()
    elif args.stage=='plot':plot()
    elif args.stage=='glyphs':plot_probability_glyphs()
    else:
        subprocess.run([sys.executable,'-u','-m','plotting.global_shmax','--stage','embedding','--indicator',INDICATOR],check=True)
        infer();plot();plot_probability_glyphs()
