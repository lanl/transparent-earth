"""Nine matched bathymetry maps after dropping highest-attention observations."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
import textwrap
from pathlib import Path
import numpy as np
import torch
from plotting.query_attention_capture import capture_query_attention
from inference_runtime import decode_values
from modality_catalog import load_configured_row_metadata
from plotting.inference import TENPredictor
from spatial_index_service import launch_configured_node_local_service
from table_cache import configured_table_cache_path, load_table_cache
from train import load_config


def compact_context(built):
    """Discard columns padded for every query; keep observations and metadata aligned."""
    keep = (built[1] >= 0).any(axis=0)
    return tuple(a[:, keep] if i in (0, 1, 3, 5) and a is not None else a
                 for i, a in enumerate(built))


def token_ranking(attention, values):
    weights = attention[..., :values.shape[1]].float()
    valid = torch.as_tensor(values >= 0, device=weights.device)
    weights = weights.masked_fill(~valid[None, :, None, :], 0)
    weights /= weights.sum(-1, keepdim=True).clamp_min(1e-30)
    scores = weights.mean((0, 2)).cpu().numpy()
    return np.argsort(-np.where(values >= 0, scores, -np.inf), axis=1, kind='stable'), scores


def load_model(run, config_path, device, splits):
    config = load_config(config_path)
    metadata = load_configured_row_metadata(config['model'], config['data']['modalities'], config_path=config_path)
    tables = load_table_cache(configured_table_cache_path(config, config_path=config_path), config, metadata)
    predictor = TENPredictor(run / 'best.pt', config=config_path, device=device, context_splits=splits,
                             preloaded_tables=tables, row_metadata_resources=metadata,
                             diagnostics=False, prebuild_context_trees=False)
    return config, predictor


def reference_grid(args):
    with np.load(args.reference / 'prediction.npz') as grid:
        lat, lon = grid['latitude'], grid['longitude']
    def thin(axis):
        indices = np.unique(np.append(np.arange(0, len(axis), args.grid_stride), len(axis)-1))
        return axis[indices]
    return thin(lat), thin(lon)


def worker(args):
    torch.set_num_threads(4)
    config, p = load_model(args.run, args.run / 'config.yaml', args.device, ['train', 'val'])
    name = 'swot_workshop_bathymetry'
    table = p._table(name)
    tid = p.dataset.name_to_id[name]
    ids = p.dataset._allowed_context_modality_ids[tid]
    lat, lon = reference_grid(args)
    lo, la = np.meshgrid(lon, lat)
    indices = np.array_split(np.arange(la.size), args.workers)[args.worker]
    depth = np.full((9, len(indices)), np.nan, np.float32)
    removed_ids = np.empty((len(indices), 8), np.int16)
    removed_weights = np.empty((len(indices), 8), np.float32)
    validation = {}
    started = time.monotonic()
    for start in range(0, len(indices), args.batch_size):
        end = min(start + args.batch_size, len(indices))
        idx = indices[start:end]
        if start % (args.batch_size*8) == 0:
            block_start = start
            block_idx = indices[start:start+args.batch_size*8]
            block = p._build_context(la.ravel()[block_idx], lo.ravel()[block_idx], np.zeros(len(block_idx)), table,
                                     ids, return_row_metadata=True, context_query_workers=1)
        offset = start-block_start
        built = compact_context(tuple(None if a is None else a[offset:offset+len(idx)] for a in block))
        with torch.inference_mode():
            with capture_query_attention(p.model) as capture:
                base = p._predict_pmf_built_batch(name, table, built, True)
            ranking, weights = token_ranking(capture.stacked(), built[1])
            if (built[1] >= 0).sum(1).min() < 8:
                raise ValueError('Fewer than 8 observations in a query')
            if start == 0:
                ordinary = p._predict_pmf_built_batch(name, table, built, True)
                validation['capture_pmf_max_absolute_difference'] = float(np.max(np.abs(base-ordinary)))
                if not np.allclose(base, ordinary, rtol=2e-4, atol=2e-5):
                    raise ValueError('Attention capture changes predictions')
            depth[0, start:end] = -decode_values(table, base)
            rows = np.arange(len(idx))[:, None]
            top = ranking[:, :8]
            mids = built[0][..., -len(p.modalities):].argmax(-1)
            removed_ids[start:end] = mids[rows, top]
            removed_weights[start:end] = weights[rows, top]
            for k in range(1, 9):
                y = built[1].copy()
                y[rows, top[:, :k]] = -1
                pmf = p._predict_pmf_built_batch(name, table, (built[0], y, *built[2:]), True)
                depth[k, start:end] = -decode_values(table, pmf)
        if start % (args.batch_size * 8) == 0:
            print(f'{end}/{len(indices)} points; elapsed {time.monotonic()-started:.1f}s', flush=True)
    np.savez_compressed(args.output / f'shard-{args.worker}.npz', indices=indices, depth=depth,
                        removed_modality_ids=removed_ids, removed_attention_share=removed_weights,
                        modality_names=np.array(p.modalities))
    (args.output / f'validation-{args.worker}.json').write_text(json.dumps(validation, indent=2))


def render(args):
    import cartopy.crs as ccrs
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource, LinearSegmentedColormap, ListedColormap, Normalize, rgb_to_hsv, hsv_to_rgb
    from scipy.ndimage import gaussian_filter
    from pyproj import Geod
    differences = getattr(args, 'plot_differences', False)
    image_suffix = getattr(args, 'image_suffix', '')
    with np.load(getattr(args, 'prediction_path', args.output / 'prediction.npz')) as data:
        lat, lon, depths = data['latitude'], data['longitude'], data['depth_below_sea_level_m']
        removed_ids = data['removed_modality_ids']
        removed_weights = data['removed_attention_share']
        names = data['modality_names']
    modality_ablation = getattr(args, 'modality_ablation', False)
    summary_name = ('removed_modality_summary' if modality_ablation else 'removed_item_summary')+image_suffix+'.csv'
    with (args.output / summary_name).open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['removal_step' if getattr(args, 'reverse', False) else 'rank', 'modality', 'query_count',
                         'mean_attention_share_per_token' if modality_ablation else 'mean_attention_share'])
        for rank in range(8):
            for modality_id in np.unique(removed_ids[:, rank]):
                mask = removed_ids[:, rank] == modality_id
                writer.writerow([rank+1, names[modality_id], int(mask.sum()), float(removed_weights[mask, rank].mean())])
    style = json.loads((args.reference / 'shaded_map_settings.json').read_text())
    cmap = LinearSegmentedColormap.from_list('reference', [(0, '#d6ac70'), (.14, '#e5c487'), (.26, '#dfd68d'),
        (.43, '#a1ca78'), (.55, '#79bfaa'), (.68, '#84c9dc'), (.84, '#829bcd'), (1, '#8174b7')])
    palette = cmap(np.linspace(0, 1, 256))
    hsv = rgb_to_hsv(palette[:, :3]); hsv[:, 1] = np.clip(hsv[:, 1]*style['saturation_multiplier'], 0, 1)
    palette[:, :3] = hsv_to_rgb(hsv); cmap = ListedColormap(palette)
    norm = Normalize(*style['color_limits_m'])
    delta_limit = getattr(args, 'difference_limit_m', None)
    if differences:
        delta_limit = delta_limit or max(500., float(np.ceil(np.abs(depths[1:]-depths[0]).max()/500)*500))
        delta_norm = Normalize(-delta_limit, delta_limit)
        delta_cmap = plt.get_cmap('RdBu_r')
    levels = np.arange(norm.vmin, norm.vmax+1, style['contour_interval_m'])
    geo = ccrs.PlateCarree()
    projection = ccrs.Mercator(central_longitude=float(lon.mean()), latitude_true_scale=float(lat.mean()))
    fig, axes = plt.subplots(3, 3, figsize=(18, 30), subplot_kw={'projection': projection})
    fig.subplots_adjust(left=.06, right=.88, bottom=.065, top=.95, hspace=.12, wspace=.17)
    extent = [lon[0], lon[-1], lat[0], lat[-1]]
    dx = 111195.08*np.cos(np.deg2rad(lat.mean()))*np.mean(np.diff(lon)); dy = 111195.08*np.mean(np.diff(lat))
    for k, ax in enumerate(axes.flat):
        ax.set_extent(extent, crs=geo)
        if differences and k:
            delta = depths[k]-depths[0]
            ax.imshow(delta, extent=extent, origin='lower', transform=geo, cmap=delta_cmap,
                      norm=delta_norm, interpolation='bilinear', regrid_shape=1100)
        else:
            depth = depths[k]; north_up = depth[::-1]
            shade = LightSource(315, 45).shade_rgb(cmap(norm(north_up))[..., :3], gaussian_filter(-north_up, .65),
                vert_exag=style['vertical_exaggeration'], dx=dx, dy=dy, blend_mode='soft', fraction=1.2)
            ax.imshow(shade, extent=extent, origin='upper', transform=geo, interpolation='bilinear', regrid_shape=1100)
            cs = ax.contour(lon, lat, depth, levels=levels, colors='#35453b', linewidths=.35, alpha=.8, transform=geo)
            ax.clabel(cs, levels=levels[::2], fmt='%d', fontsize=6)
        gl = ax.gridlines(draw_labels=True, xlocs=np.arange(88, 92), ylocs=np.arange(-14, -7), linewidth=.4, alpha=.25)
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {'size': 8}
        blon, blat = lon[0]+.4, lat[0]+.4
        elon, _, _ = Geod(ellps='WGS84').fwd(blon, blat, 90, 100000)
        ax.plot([blon, elon], [blat, blat], transform=geo, color='white', lw=4)
        ax.plot([blon, elon], [blat, blat], transform=geo, color='black', lw=1.5)
        ax.text((blon+elon)/2, blat+.1, '100 km', transform=geo, ha='center', fontsize=8)
        if modality_ablation:
            title = 'Full context' if k == 0 else f'Remove top {k} '+('modality' if k == 1 else 'modalities')
            if k:
                title += '\n+ '+textwrap.fill(args.ranked_names[k-1].replace('_', ' '), 37)
            if getattr(args, 'panel_titles', None):
                title = args.panel_titles[k]
            ax.set_title(title, fontsize=12)
        else:
            ax.set_title('Full context' if k == 0 else f'Remove top {k} context '+('item' if k == 1 else 'items'), fontsize=14)
    cax = fig.add_axes([.92, .77, .015, .16] if differences else [.92, .25, .015, .5])
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                 label='Full-context depth (m)' if differences else 'Predicted depth below sea level (m)', ticks=levels[::2])
    title = getattr(args, 'figure_title', None) or 'Bathymetry: removal of highest-attention context '+('modalities' if modality_ablation else 'observations')
    if differences:
        cax_delta = fig.add_axes([.92, .11, .015, .50])
        fig.colorbar(plt.cm.ScalarMappable(norm=delta_norm, cmap=delta_cmap), cax=cax_delta,
                     label='Ablated depth − full-context depth (m)\nPositive = deeper; negative = shallower')
        title = 'Bathymetry differences: '+('modality removal from rank 8 to rank 1' if getattr(args, 'reverse', False)
                                           else 'removal of highest-attention modalities')
    fig.suptitle(title, fontsize=22, y=.98)
    ranking_note = ('One region-wide ranking: full-context attention share per token, averaged over queries, layers and heads.'
                    if modality_ablation else 'Per-query ranking: full-context query attention, context-normalized per layer/head, then averaged.')
    notes = ('bigbase5/v04_4node · best.pt · predicted mean · train + validation context\n'
        +ranking_note+'\n'+
        (getattr(args, 'ablation_description', None) or ('Remove all observation tokens of the top k modalities; titles name each additional removal. ' if modality_ablation else 'Fixed ranking for all removals; remaining observations and metadata held constant. '))
        +('First panel: full-context shaded bathymetry. Others: ablated − full context; red = deeper, blue = shallower; shared symmetric scale.'
          if differences else '500 m contours; shared color scale.'))
    fig.text(.06, .025, '\n'.join(textwrap.fill(line,155) for line in notes.splitlines()), fontsize=11)
    filename = 'bathymetry_attention_ablation'+('_differences' if differences else '')+image_suffix+'.png'
    fig.savefig(args.output / filename, dpi=args.dpi, bbox_inches='tight')
    plt.close(fig)
    if differences:
        (args.output / ('difference_plot_settings'+image_suffix+'.json')).write_text(json.dumps(dict(
            first_panel='full-context shaded depth below sea level (m)',
            other_panels='ablated depth below sea level minus full-context depth below sea level (m)',
            positive='deeper after removal', negative='shallower after removal',
            color_limits_m=[-delta_limit,delta_limit], colormap='RdBu_r',
            difference_shading='none; signed depth differences are plotted directly'),indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('runs/bigbase5/v04_4node'))
    parser.add_argument('--reference', type=Path, default=Path('plots/bathymetry_88E_91p5E_north_791km_2x'))
    parser.add_argument('--output', type=Path, default=Path('plots/bigbase5/v04_4node_bathymetry_attention_ablation'))
    parser.add_argument('--devices', default='0,1,2,3')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--worker', type=int)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--dpi', type=int, default=250)
    parser.add_argument('--grid-stride', type=int, default=3)
    parser.add_argument('--render-only', action='store_true')
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    if args.grid_stride < 1:
        parser.error('Grid stride must be positive')
    if args.render_only:
        render(args); return
    if args.worker is not None:
        worker(args); return
    plan = dict(run=str(args.run.resolve()),
                checkpoint_sha256=hashlib.sha256((args.run / 'best.pt').read_bytes()).hexdigest(),
                config_sha256=hashlib.sha256((args.run / 'config.yaml').read_bytes()).hexdigest(),
                reference=str(args.reference.resolve()), grid_stride=args.grid_stride,
                devices=args.devices, context_splits=['train', 'val'])
    plan_path = args.output / 'inference_plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError('Existing output uses different inference settings; choose a new output directory')
    plan_path.write_text(json.dumps(plan, indent=2)+'\n')
    config = load_config(args.run / 'config.yaml')
    service = launch_configured_node_local_service(config, args.run / 'config.yaml', local_rank=0,
        context_specs_override=(('block', ('train', 'val')),))
    processes, streams = [], []
    devices = args.devices.split(',')
    try:
        if service is not None:
            service.wait_ready(1800)
        for i, device in enumerate(devices):
            if (args.output / f'shard-{i}.npz').exists():
                continue
            cmd = [sys.executable, '-u', '-m', 'plotting.plot_bathymetry_attention_ablation', '--run', str(args.run),
                   '--reference', str(args.reference), '--output', str(args.output), '--worker', str(i),
                   '--workers', str(len(devices)), '--device', f'cuda:{device}', '--batch-size', str(args.batch_size), '--grid-stride', str(args.grid_stride)]
            stream = (args.output / f'worker-{i}.log').open('w'); streams.append(stream)
            processes.append(subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT))
        statuses = [p.wait() for p in processes]
        if any(statuses):
            raise RuntimeError(f'Workers failed: {statuses}')
        lat, lon = reference_grid(args)
        depth = np.empty((9, len(lat)*len(lon)), np.float32)
        removed_ids = np.empty((len(lat)*len(lon), 8), np.int16)
        removed_weights = np.empty_like(removed_ids, dtype=np.float32)
        for i in range(len(devices)):
            with np.load(args.output / f'shard-{i}.npz') as shard:
                expected = np.array_split(np.arange(len(lat)*len(lon)), len(devices))[i]
                if not np.array_equal(shard['indices'], expected):
                    raise ValueError('Existing shard uses a different grid or worker partition')
                depth[:, shard['indices']] = shard['depth']
                removed_ids[shard['indices']] = shard['removed_modality_ids']
                removed_weights[shard['indices']] = shard['removed_attention_share']
                names = shard['modality_names']
        if not np.isfinite(depth).all():
            raise ValueError('Nonfinite predictions')
        np.savez_compressed(args.output / 'prediction.npz', latitude=lat, longitude=lon,
            depth_below_sea_level_m=depth.reshape(9, len(lat), len(lon)), removed_modality_ids=removed_ids,
            removed_attention_share=removed_weights, modality_names=names)
        settings = dict(run=str(args.run), checkpoint='best.pt', config_sha256=hashlib.sha256((args.run / 'config.yaml').read_bytes()).hexdigest(),
                        reference=str(args.reference), grid_stride=args.grid_stride, context_splits=['train', 'val'], grid_shape=[len(lat), len(lon)],
                        target_context_points=64, other_context_points_per_modality=16,
                        ranking='per-query context-normalized full-context query attention averaged over layers and heads',
                        removal='fixed ranking; mask top k observation tokens, k=0..8; no context replenishment')
        (args.output / 'settings.json').write_text(json.dumps(settings, indent=2)+'\n')
        render(args)
    finally:
        for p in processes:
            if p.poll() is None: p.terminate()
        for stream in streams: stream.close()
        if service is not None: service.close()

if __name__ == '__main__':
    main()
