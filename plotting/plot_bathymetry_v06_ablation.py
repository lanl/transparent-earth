"""Nine V06 bathymetry panels: full context and cumulative modality-removal differences."""
from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import yaml

from plotting.bathymetry_figure import (
    ROOT, OUTPUT as SOURCE, LABELS, TARGET, cache_valid, config_identity, digest, grid_axes,
    predictions, reference_colormap, seal,
)

RUN = ROOT/'runs/bigbase5/v06_4node'
OUTPUT = ROOT/'plots/bigbase5/v06_4node_bathymetry_modality_ablation'
EXTRA = (1,2,4,6,7,8)


def worker(args):
    import torch
    from inference_runtime import configure_cuda_memory_from_environment, decode_values
    from plotting.plot_bathymetry_attention_ablation import compact_context, load_model
    from plotting.plot_bathymetry_modality_ablation import remove_modalities
    configure_cuda_memory_from_environment(args.device)
    torch.set_num_threads(2)
    plan = json.loads((args.output/'inference_plan.json').read_text())
    assert digest(RUN/'best.pt') == plan['base_protocol']['checkpoint']
    for path,checksum in plan['base_protocol']['sources'].items():
        assert digest(path) == checksum, f'Inference source changed: {path}'
    _,predictor = load_model(RUN,args.source/'inference_config.yaml',args.device,['train','val'])
    table = predictor._table(TARGET)
    lat,lon = [np.asarray(axis) for axis in plan['base_protocol']['grid']]
    xx,yy = np.meshgrid(lon,lat)
    indices = np.arange(xx.size)[args.worker::args.workers]
    ranking = json.loads((args.source/'ranking.json').read_text())['top_names']
    top_ids = [predictor.dataset.name_to_id[name] for name in ranking]
    allowed = predictor.dataset._allowed_context_modality_ids[predictor.dataset.name_to_id[TARGET]]
    values = np.empty((len(EXTRA),len(indices)))
    counts = np.empty((len(indices),8),dtype=np.int16)
    for start in range(0,len(indices),args.batch_size):
        stop = min(start+args.batch_size,len(indices)); selected = indices[start:stop]
        built = compact_context(predictor._build_context(yy.ravel()[selected],xx.ravel()[selected],
            np.zeros(len(selected)),table,allowed,return_row_metadata=False,context_query_workers=1))
        with torch.inference_mode():
            for k in range(1,9):
                changed,removed = remove_modalities(built,top_ids[:k],len(predictor.modalities))
                counts[start:stop,k-1] = removed
                if k not in EXTRA:
                    continue
                pmf = predictor._predict_pmf_built_batch(TARGET,table,compact_context(changed),False)
                values[EXTRA.index(k),start:stop] = decode_values(table,pmf.astype(np.float64))
        if start % (16*args.batch_size) == 0:
            print(f'Extra ablations: {stop}/{len(indices)} queries',flush=True)
    assert np.isfinite(values).all()
    assert (np.diff(counts,axis=1)>=0).all()
    path = args.output/f'extra_{args.worker}.npz'
    np.savez_compressed(path,indices=indices,prediction=values,removed_counts=counts)
    seal(path,plan)


def infer(args):
    from spatial_index_service import launch_configured_node_local_service
    base = json.loads((args.source/'protocol.json').read_text())
    assert digest(RUN/'best.pt') == base['checkpoint']
    assert base['context_splits'] == ['train','val']
    assert config_identity(args.source/'inference_config.yaml') == base['config']
    for path,checksum in base['resources'].items():
        assert digest(path) == checksum, f'Model input resource changed: {path}'
    plan = dict(base_protocol=base,ranking_sha256=digest(args.source/'ranking.json'),
                worker_implementation=inspect.getsource(worker),removal_counts=list(EXTRA),workers=args.workers)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'inference_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    missing = [i for i in range(args.workers) if not cache_valid(args.output/f'extra_{i}.npz',plan)]
    print(f'Missing removal cases {EXTRA}: {args.workers-len(missing)}/{args.workers} cached shards',flush=True)
    if not missing:
        return
    config_path = args.source/'inference_config.yaml'
    config = yaml.safe_load(config_path.read_text())
    service = None
    processes,streams = [],[]
    try:
        service = launch_configured_node_local_service(config,config_path,local_rank=0,
            context_specs_override=(('block',('train','val')),))
        if service is not None:
            service.wait_ready(1800)
        for i in missing:
            stream = (args.output/f'extra_worker{i}.log').open('w');streams.append(stream)
            processes.append(subprocess.Popen([sys.executable,'-u','-m','plotting.plot_bathymetry_v06_ablation',
                '--worker',str(i),'--workers',str(args.workers),'--device',f'cuda:{args.devices.split(",")[i]}',
                '--source',str(args.source),'--output',str(args.output),'--batch-size',str(args.batch_size)],
                stdout=stream,stderr=subprocess.STDOUT))
        statuses = [process.wait() for process in processes]
        if any(statuses):
            raise RuntimeError(f'V06 ablation worker failures: {statuses}')
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for stream in streams:
            stream.close()
        if service is not None:
            service.close()


def assemble(args):
    from types import SimpleNamespace
    source_protocol = json.loads((args.source/'protocol.json').read_text())
    source_args = SimpleNamespace(output=args.source,workers=source_protocol['workers'],stage='plot')
    lat,lon = grid_axes(source_args); total = len(lat)*len(lon)
    values = np.empty((9,total))
    values[0] = predictions(source_args,'attention','region',total)[0]
    values[[3,5]] = predictions(source_args,'maps','region',total)
    plan = json.loads((args.output/'inference_plan.json').read_text())
    assert plan['base_protocol'] == source_protocol
    assert plan['ranking_sha256'] == digest(args.source/'ranking.json')
    counts = np.empty((total,8),dtype=np.int16)
    for i in range(plan['workers']):
        path = args.output/f'extra_{i}.npz'
        if not cache_valid(path,plan):
            raise ValueError(f'Invalid ablation shard {path}; run --stage infer')
        with np.load(path) as part:
            np.testing.assert_array_equal(part['indices'],np.arange(total)[i::plan['workers']])
            values[np.ix_(EXTRA,part['indices'])] = part['prediction']
            counts[part['indices']] = part['removed_counts']
    assert np.isfinite(values).all() and (np.diff(counts,axis=1)>=0).all()
    ranking = json.loads((args.source/'ranking.json').read_text())
    with np.load(args.source/'attention_region_0.npz') as part:
        names = part['names']
    top_ids = np.array([list(names).index(name) for name in ranking['top_names']])
    shares = np.empty((total,8))
    for i in range(source_protocol['workers']):
        with np.load(args.source/f'attention_region_{i}.npz') as part:
            shares[part['indices']] = part['scores'][:,top_ids]
    path = args.output/'prediction.npz'
    np.savez_compressed(path,latitude=lat,longitude=lon,
        depth_below_sea_level_m=-values.reshape(9,len(lat),len(lon)),
        removed_modality_ids=np.broadcast_to(top_ids,(total,8)),removed_attention_share=shares,
        removed_token_counts=counts,modality_names=names)
    seal(path,plan)
    (args.output/'ranking.json').write_text(json.dumps(ranking,indent=2)+'\n')
    return lat,lon,-values.reshape(9,len(lat),len(lon)),ranking


def render(args):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/ten-bathymetry-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource, Normalize
    import cartopy.crs as ccrs
    from pyproj import Geod
    from scipy.ndimage import gaussian_filter
    lat,lon,depth,ranking = assemble(args)
    difference = depth[1:]-depth[0]
    limit = max(500.,float(np.ceil(abs(difference).max()/500)*500))
    cmap,norm = reference_colormap(),Normalize(1000,6500)
    diff_cmap,diff_norm = plt.get_cmap('RdBu_r'),Normalize(-limit,limit)
    geo = ccrs.PlateCarree()
    projection = ccrs.Mercator(central_longitude=float(lon.mean()),latitude_true_scale=float(lat.mean()))
    fig,axes = plt.subplots(3,3,figsize=(18,30),subplot_kw=dict(projection=projection))
    fig.subplots_adjust(left=.06,right=.88,bottom=.065,top=.95,hspace=.12,wspace=.17)
    extent = [lon[0],lon[-1],lat[0],lat[-1]]
    dx = 111195.08*np.cos(np.deg2rad(lat.mean()))*abs(lon[1]-lon[0])
    dy = 111195.08*abs(lat[1]-lat[0])
    levels = np.arange(1000,6501,500)
    for k,axis in enumerate(axes.flat):
        axis.set_extent(extent,crs=geo)
        if k:
            axis.imshow(depth[k]-depth[0],extent=extent,origin='lower',transform=geo,
                cmap=diff_cmap,norm=diff_norm,interpolation='bilinear',regrid_shape=1100)
        else:
            north_up = depth[0,::-1]
            shaded = LightSource(315,45).shade_rgb(cmap(norm(north_up))[...,:3],
                gaussian_filter(-north_up,.65),vert_exag=6,dx=dx,dy=dy,blend_mode='soft',fraction=1.2)
            axis.imshow(shaded,extent=extent,origin='upper',transform=geo,interpolation='bilinear',regrid_shape=1100)
            contour = axis.contour(lon,lat,depth[0],levels=levels,colors='#35453b',linewidths=.35,alpha=.8,transform=geo)
            axis.clabel(contour,levels=levels[::2],fmt='%d',fontsize=6)
        grid = axis.gridlines(draw_labels=True,xlocs=np.arange(88,92),ylocs=np.arange(-14,-7),linewidth=.4,alpha=.25)
        grid.top_labels = grid.right_labels = False
        grid.xlabel_style = grid.ylabel_style = dict(size=8)
        blon,blat = 88.4,-14.4
        elon,_,_ = Geod(ellps='WGS84').fwd(blon,blat,90,100000)
        axis.plot([blon,elon],[blat,blat],transform=geo,color='white',lw=4)
        axis.plot([blon,elon],[blat,blat],transform=geo,color='black',lw=1.5)
        axis.text((blon+elon)/2,blat+.1,'100 km',transform=geo,ha='center',fontsize=8)
        title = 'Full context' if not k else f'Remove top {k} '+('modality' if k==1 else 'modalities')
        if k:
            name = ranking['top_names'][k-1]
            title += '\n+ '+textwrap.fill(LABELS.get(name,name.replace('_',' ')),43)
        axis.set_title(title,fontsize=12)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),
        cax=fig.add_axes([.92,.77,.015,.16]),label='Full-context depth (m)',ticks=levels[::2])
    fig.colorbar(plt.cm.ScalarMappable(norm=diff_norm,cmap=diff_cmap),
        cax=fig.add_axes([.92,.11,.015,.50]),
        label='Ablated depth − full-context depth (m)\nPositive = deeper; negative = shallower')
    fig.suptitle('V06 bathymetry differences: removal of highest-attention modalities',fontsize=22)
    notes = ('bigbase5/v06_4node · best.pt · predicted mean · train + validation context · 32 target / 8 other\n'
        'One region-wide ranking: full-context attention share per token, averaged over queries, layers and heads.\n'
        'Remove all observation tokens of the top k modalities; titles name each additional removal.\n'
        'First panel: full-context shaded bathymetry. Others: ablated − full context; red = deeper, blue = shallower; shared symmetric scale.')
    fig.text(.06,.025,'\n'.join(textwrap.fill(line,155) for line in notes.splitlines()),fontsize=11)
    path = args.output/'bathymetry_attention_ablation_differences.png'
    fig.savefig(path,dpi=args.dpi,bbox_inches='tight',facecolor='white');plt.close(fig)
    (args.output/'settings.json').write_text(json.dumps(dict(
        run=str(RUN),checkpoint='best.pt',context_splits=['train','val'],target_context=32,other_context=8,
        grid_shape=[len(lat),len(lon)],removal_order=ranking['top_names'],
        difference_definition='ablated depth minus full-context depth (m)',
        difference_limits_m=[-limit,limit],colormap='RdBu_r',
        reused_source=str(args.source),reused_removal_counts=[0,3,5]),indent=2)+'\n')
    print(f'Wrote {path}',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['infer','plot','all'],default='all')
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--devices',default='0,3,6,7')
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--workers',type=int)
    parser.add_argument('--worker',type=int)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--dpi',type=int,default=200)
    args = parser.parse_args();os.chdir(ROOT)
    args.workers = args.workers or len(args.devices.split(','))
    if args.worker is not None:
        worker(args);return
    if args.stage in ('infer','all'):
        infer(args)
    if args.stage in ('plot','all'):
        render(args)


if __name__ == '__main__':
    main()
