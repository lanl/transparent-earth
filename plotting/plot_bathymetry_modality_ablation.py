"""Bathymetry maps after cumulative removal of globally ranked context modalities."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import textwrap
import time
from pathlib import Path
import numpy as np
import torch
from inference_runtime import decode_values
from plotting.plot_bathymetry_attention_ablation import compact_context, load_model, reference_grid, render, token_ranking
from plotting.query_attention_capture import capture_query_attention
from spatial_index_service import launch_configured_node_local_service
from train import load_config


def removal_order(ranking, reverse=False):
    indices = list(range(7, -1, -1)) if reverse else list(range(8))
    return ([ranking['top8_names'][i] for i in indices],
            [ranking['top8_ids'][i] for i in indices],
            [ranking['top8_scores'][i] for i in indices])


def attention_directory(args):
    return args.reuse_from if args.reverse else args.output


def result_file(args, name):
    """Keep both removal orders together without overwriting either result."""
    path = Path(name)
    suffix = '_reverse' if args.reverse else ''
    return args.output / (path.stem + suffix + path.suffix)


def modality_scores(attention, built, modality_count):
    """Same share/token statistic as benchmark per-token all-layer figures.

    Token counts do not depend on layer/head, so grouping their mean weights
    before dividing by count is equivalent to averaging share/count afterward.
    """
    _, weights = token_ranking(attention, built[1])
    ids = built[0][..., -modality_count:].argmax(-1)
    valid = built[1] >= 0
    share = np.zeros((len(ids), modality_count), np.float64)
    count = np.zeros_like(share, dtype=np.int32)
    rows = np.broadcast_to(np.arange(len(ids))[:, None], ids.shape)
    np.add.at(share, (rows[valid], ids[valid]), weights[valid])
    np.add.at(count, (rows[valid], ids[valid]), 1)
    per_token = np.divide(share, count, out=np.full_like(share, np.nan), where=count > 0)
    return per_token, share, count


def remove_modalities(built, top_ids, modality_count):
    ids = built[0][..., -modality_count:].argmax(-1)
    mask = np.isin(ids, top_ids) & (built[1] >= 0)
    values = built[1].copy()
    values[mask] = -1
    return (built[0], values, *built[2:]), mask.sum(1)


def worker(args):
    torch.set_num_threads(4)
    _, p = load_model(args.run, args.run/'config.yaml', args.device, ['train', 'val'])
    name = 'swot_workshop_bathymetry'; table = p._table(name)
    ids = p.dataset._allowed_context_modality_ids[p.dataset.name_to_id[name]]
    lat, lon = reference_grid(args); lo, la = np.meshgrid(lon, lat)
    indices = np.array_split(np.arange(la.size), args.workers)[args.worker]
    count_modalities = len(p.modalities)
    if args.phase == 'attention':
        depth = np.empty(len(indices), np.float32)
        scores = np.empty((len(indices), count_modalities), np.float64)
        shares = np.empty_like(scores)
        counts = np.empty_like(scores, dtype=np.int16)
    else:
        ranking = json.loads(result_file(args,'ranking.json').read_text())
        ordered_names, _, _ = removal_order(ranking, args.reverse)
        top_ids = np.array([p.dataset.name_to_id[n] for n in ordered_names])
        depth = np.empty((8, len(indices)), np.float32)
        removed_counts = np.empty((len(indices), 8), np.int16)
        if args.reverse:
            with np.load(args.reuse_from/'prediction.npz') as prior:
                depth[7] = prior['depth_below_sea_level_m'][8].ravel()[indices]
    start_time = time.monotonic()
    validation = {}
    for start in range(0, len(indices), args.batch_size):
        end = min(start+args.batch_size, len(indices)); idx = indices[start:end]
        if start % (args.batch_size*8) == 0:
            block_start = start; block_idx = indices[start:start+args.batch_size*8]
            block = p._build_context(la.ravel()[block_idx], lo.ravel()[block_idx], np.zeros(len(block_idx)),
                                     table, ids, return_row_metadata=True, context_query_workers=1)
        offset = start-block_start
        built = compact_context(tuple(None if a is None else a[offset:offset+len(idx)] for a in block))
        with torch.inference_mode():
            if args.phase == 'attention':
                with capture_query_attention(p.model) as capture:
                    pmf = p._predict_pmf_built_batch(name, table, built, True)
                score, share, count = modality_scores(capture.stacked(), built, count_modalities)
                scores[start:end], shares[start:end], counts[start:end] = score, share, count
                depth[start:end] = -decode_values(table, pmf)
                if start == 0:
                    ordinary = p._predict_pmf_built_batch(name, table, built, True)
                    validation['capture_pmf_max_absolute_difference'] = float(np.abs(ordinary-pmf).max())
                    if not np.allclose(ordinary, pmf, rtol=2e-4, atol=2e-5):
                        raise ValueError('Attention capture changes predictions')
            else:
                for k in range(1, 9):
                    changed, changed_count = remove_modalities(built, top_ids[:k], count_modalities)
                    removed_counts[start:end, k-1] = changed_count
                    if args.reverse and k == 8:
                        continue  # Identical all-eight-removed endpoint already computed.
                    # No replacement context: eliminate only now-invalid columns
                    # to reduce inference cost while keeping metadata aligned.
                    compact = compact_context(changed)
                    pmf = p._predict_pmf_built_batch(name, table, compact, True)
                    if start == 0 and k == 1:
                        padded = p._predict_pmf_built_batch(name, table, changed, True)
                        validation['compaction_pmf_max_absolute_difference'] = float(np.abs(padded-pmf).max())
                        if not np.allclose(padded, pmf, rtol=2e-4, atol=2e-5):
                            raise ValueError('Padding compaction changes predictions')
                    depth[k-1, start:end] = -decode_values(table, pmf)
        if start % (args.batch_size*8) == 0:
            print(args.phase, f'{end}/{len(indices)} points; elapsed {time.monotonic()-start_time:.1f}s', flush=True)
    if args.phase == 'attention':
        np.savez_compressed(result_file(args,f'attention-{args.worker}.npz'), indices=indices, depth=depth,
                            per_token=scores, share=shares, token_count=counts, modality_names=np.array(p.modalities))
        result_file(args,f'validation-{args.worker}.json').write_text(json.dumps(validation, indent=2)+'\n')
    else:
        np.savez_compressed(result_file(args,f'ablation-{args.worker}.npz'), indices=indices, depth=depth, removed_counts=removed_counts)
        result_file(args,f'ablation-validation-{args.worker}.json').write_text(json.dumps(validation, indent=2)+'\n')


def make_ranking(args, workers):
    lat, lon = reference_grid(args); total = len(lat)*len(lon)
    baseline = np.empty(total, np.float32)
    score = share = counts = None
    for i in range(workers):
        with np.load(args.output/f'attention-{i}.npz') as d:
            expected = np.array_split(np.arange(total), workers)[i]
            if not np.array_equal(d['indices'], expected): raise ValueError('Invalid attention shard partition')
            names = d['modality_names']
            if score is None:
                score = np.empty((total, len(names)), np.float64)
                share = np.empty_like(score); counts = np.empty_like(score, dtype=np.int16)
            baseline[d['indices']] = d['depth']; score[d['indices']] = d['per_token']
            share[d['indices']] = d['share']; counts[d['indices']] = d['token_count']
    # Absent modalities stay unranked, exactly as finite_mean in the reference.
    finite = np.isfinite(score)
    global_scores = np.divide(np.nansum(score, axis=0), finite.sum(0), out=np.full(len(names), np.nan), where=finite.sum(0)>0)
    order = np.argsort(-np.where(np.isfinite(global_scores), global_scores, -np.inf), kind='stable')
    top = order[:8]
    if not np.isfinite(global_scores[top]).all(): raise ValueError('Fewer than eight available modalities')
    ranking = dict(statistic='context-normalized query attention share per token; mean over grid queries, layers, heads',
                   source='full-context BigBase5 predictions over the plotted region', query_count=total,
                   top8_names=names[top].tolist(), top8_ids=top.tolist(), top8_scores=global_scores[top].tolist(),
                   include_target_modality=True, fixed_for_all_queries_and_removals=True)
    (args.output/'ranking.json').write_text(json.dumps(ranking, indent=2)+'\n')
    with (args.output/'modality_ranking.csv').open('w', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(['rank', 'modality', 'mean_attention_share_per_token', 'mean_attention_share', 'mean_tokens', 'queries_with_context'])
        for rank, mid in enumerate(order, 1):
            writer.writerow([rank, names[mid], global_scores[mid], share[:,mid].mean(), counts[:,mid].mean(), int(finite[:,mid].sum())])
    np.savez_compressed(args.output/'full_context_attention.npz', latitude=lat, longitude=lon, baseline_depth=baseline,
                        per_token=score, share=share, token_count=counts, modality_names=names)
    print('Fixed top eight modalities:', ', '.join(names[top]), flush=True)
    return ranking


def assemble(args, workers, ranking):
    ordered_names, ordered_ids, ordered_scores = removal_order(ranking, args.reverse)
    with np.load(attention_directory(args)/'full_context_attention.npz') as d:
        lat, lon = d['latitude'], d['longitude']; names = d['modality_names']
        depths = np.empty((9, len(lat)*len(lon)), np.float32); depths[0] = d['baseline_depth']
        top = np.asarray(ordered_ids); scores = d['per_token'][:, top]
    removed_counts = np.empty((depths.shape[1], 8), np.int16)
    for i in range(workers):
        with np.load(result_file(args,f'ablation-{i}.npz')) as d:
            expected = np.array_split(np.arange(depths.shape[1]), workers)[i]
            if not np.array_equal(d['indices'], expected): raise ValueError('Invalid ablation shard partition')
            depths[1:, d['indices']] = d['depth']; removed_counts[d['indices']] = d['removed_counts']
    if not np.isfinite(depths).all(): raise ValueError('Nonfinite bathymetry')
    if (np.diff(removed_counts, axis=1) < 0).any(): raise ValueError('Non-nested modality removals')
    np.savez_compressed(result_file(args,'prediction.npz'), latitude=lat, longitude=lon,
        depth_below_sea_level_m=depths.reshape(9, len(lat), len(lon)),
        removed_modality_ids=np.broadcast_to(top, (depths.shape[1], 8)), removed_attention_share=scores,
        removed_token_counts=removed_counts, modality_names=names)
    settings = dict(run=str(args.run), checkpoint='best.pt', grid_shape=[len(lat), len(lon)], grid_stride=args.grid_stride,
                    context_splits=['train','val'], target_context_points=64, other_context_points_per_modality=16,
                    ranking=ranking, reverse=args.reverse, removal_order=ordered_names,
                    removal=('Remove ranks 8, then 7-8, then 6-8, through 1-8; all tokens; no replenishment'
                             if args.reverse else 'Remove ALL observation tokens of the same top k modalities at every query; k=0..8; no replenishment'))
    result_file(args,'settings.json').write_text(json.dumps(settings, indent=2)+'\n')
    args.modality_ablation = True; args.ranked_names = ordered_names
    args.image_suffix = '_reverse' if args.reverse else ''
    args.prediction_path = result_file(args,'prediction.npz')
    # Both directions use the same signed difference scale when both exist.
    limit = float(np.abs(depths[1:]-depths[0]).max())
    other = args.output / ('prediction.npz' if args.reverse else 'prediction_reverse.npz')
    if other.exists():
        with np.load(other) as d:
            z = d['depth_below_sea_level_m']
            limit = max(limit, float(np.abs(z[1:]-z[0]).max()))
    args.difference_limit_m = max(500., float(np.ceil(limit/500)*500))
    settings.update(difference_definition='ablated depth minus full-context depth (m)',
                    difference_color_limits_m=[-args.difference_limit_m,args.difference_limit_m])
    result_file(args,'settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    if args.reverse:
        args.panel_titles = ['Full context'] + [
            ('Remove rank 8' if k == 1 else f'Remove ranks {9-k}–8')+'\n+ '+textwrap.fill(ordered_names[k-1].replace('_',' '),37)
            for k in range(1,9)]
        args.figure_title = 'Bathymetry: cumulative modality removal from rank 8 to rank 1'
        args.ablation_description = 'Remove all observations from rank 8, then ranks 7–8, and so on; titles name each additional removal. '
    args.plot_differences = False
    render(args)
    args.plot_differences = True
    render(args)
    # Small companion figure makes the exact removal order reviewable.
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
    ax.barh(np.arange(8), ordered_scores, color='#397b9c')
    ranks = list(range(8,0,-1)) if args.reverse else list(range(1,9))
    ax.set_yticks(np.arange(8), [f'Rank {rank}. {n}' for rank,n in zip(ranks,ordered_names)]); ax.invert_yaxis()
    ax.set_xlabel('Mean attention share per observation token')
    ax.set_title('Bathymetry context modalities: fixed removal order\nFull-context mean over this grid, all layers and heads')
    fig.savefig(result_file(args,'modality_removal_order.png'), dpi=200); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('runs/bigbase5/v04_4node'))
    parser.add_argument('--reference',type=Path,default=Path('plots/bathymetry_88E_91p5E_north_791km_2x'))
    parser.add_argument('--output',type=Path)
    parser.add_argument('--reverse',action='store_true',help='Remove rank 8 first, then 7-8, through all eight.')
    parser.add_argument('--reuse-from',type=Path,default=Path('plots/bigbase5/v04_4node_bathymetry_modality_ablation'))
    parser.add_argument('--devices',default='0,1,2,3,4,5,6,7');parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--worker',type=int);parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--phase',choices=['attention','ablation'],default='attention')
    parser.add_argument('--batch-size',type=int,default=16);parser.add_argument('--grid-stride',type=int,default=3)
    parser.add_argument('--dpi',type=int,default=250);parser.add_argument('--render-only',action='store_true')
    args=parser.parse_args()
    args.output = args.output or Path('plots/bigbase5/v04_4node_bathymetry_modality_ablation')
    args.output.mkdir(parents=True,exist_ok=True)
    if args.batch_size<1 or args.grid_stride<1:parser.error('Batch size and grid stride must be positive')
    if args.worker is not None:worker(args);return
    workers=len(args.devices.split(','))
    if args.render_only:
        assemble(args,workers,json.loads(result_file(args,'ranking.json').read_text()));return
    plan=dict(run=str(args.run.resolve()),checkpoint_sha256=hashlib.sha256((args.run/'best.pt').read_bytes()).hexdigest(),
              config_sha256=hashlib.sha256((args.run/'config.yaml').read_bytes()).hexdigest(),
              reference=str(args.reference.resolve()),grid_stride=args.grid_stride,workers=workers,
              ranking='global region mean attention share per token; all layers and heads',removal='entire modalities')
    if args.reverse:
        prior_plan=json.loads((args.reuse_from/'inference_plan.json').read_text())
        for key in ['run','checkpoint_sha256','config_sha256','reference','grid_stride']:
            if prior_plan[key]!=plan[key]:raise ValueError(f'Reused result differs in {key}')
        plan.update(reverse=True,reuse_from=str(args.reuse_from.resolve()))
        ranking=json.loads((args.reuse_from/'ranking.json').read_text())
        result_file(args,'ranking.json').write_text(json.dumps(ranking,indent=2)+'\n')
    path=result_file(args,'inference_plan.json')
    if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Existing output has different inference settings')
    path.write_text(json.dumps(plan,indent=2)+'\n')
    config=load_config(args.run/'config.yaml')
    service=launch_configured_node_local_service(config,args.run/'config.yaml',local_rank=0,context_specs_override=(('block',('train','val')),))
    processes=[];streams=[]
    try:
        if service is not None:service.wait_ready(1800)
        for phase in (['ablation'] if args.reverse else ['attention','ablation']):
            processes=[]
            for i,device in enumerate(args.devices.split(',')):
                if result_file(args,f'{phase}-{i}.npz').exists():continue
                stream=result_file(args,f'{phase}-worker-{i}.log').open('w');streams.append(stream)
                cmd=[sys.executable,'-u','-m','plotting.plot_bathymetry_modality_ablation','--run',str(args.run),
                     '--reference',str(args.reference),'--output',str(args.output),'--worker',str(i),'--workers',str(workers),
                     '--phase',phase,'--device',f'cuda:{device}','--batch-size',str(args.batch_size),'--grid-stride',str(args.grid_stride)]
                if args.reverse:cmd+=['--reverse','--reuse-from',str(args.reuse_from)]
                processes.append(subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT))
            statuses=[p.wait() for p in processes]
            if any(statuses):raise RuntimeError(f'{phase} workers failed: {statuses}')
            if phase=='attention':ranking=make_ranking(args,workers)
        assemble(args,workers,ranking)
        print('Saved corrected modality-ablation figures.',flush=True)
    finally:
        for p in processes:
            if p.poll() is None:p.terminate()
        for stream in streams:stream.close()
        if service is not None:service.close()

if __name__=='__main__':main()
