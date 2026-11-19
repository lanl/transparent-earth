"""Cached full-V06 bathymetry benchmarks, regional attention and modality ablations."""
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

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'plots/bathymetry_figure/v06_32_8_target_holdout_full_test'
FIGURE = ROOT / 'paper_scripts/bathymetry_figure/bathymetry_figure.png'
TARGET = 'swot_workshop_bathymetry'
LABELS = {
    TARGET: 'Workshop: Bathymetry context', 'swot_workshop_low_pass_topography': 'Workshop: Low-pass topography',
    'swot_workshop_band_pass_gravity': 'Workshop: Band-pass gravity',
    'swot_workshop_band_pass_vertical_gravity_gradient': 'Workshop: Band-pass vertical gravity gradient',
    'swot_workshop_vertical_gravity_gradient': 'Workshop: Vertical gravity gradient',
    'swot_workshop_gravity_anomaly': 'Workshop: Gravity anomaly',
    'sandro_low_pass_gravity_anomaly': 'Low-pass gravity', 'gravity_anomaly': 'Gravity anomaly',
    'swot_workshop_east_vertical_deflection': 'Workshop: East vertical deflection',
    'swot_workshop_north_vertical_deflection': 'Workshop: North vertical deflection',
    'ecm1_water_thickness': 'Water thickness', 'elevation': 'Elevation',
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config_identity(path):
    config = yaml.safe_load(Path(path).read_text())
    # A validated table cache is an implementation detail, not an inference setting.
    # Moving identical tables from the temporary cache to disk must not rerun inference.
    config['data'].pop('table_cache',None)
    return hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()


def cache_valid(path, signature):
    try:
        manifest = json.loads(path.with_suffix('.manifest.json').read_text())
        return manifest['signature'] == signature and manifest['sha256'] == digest(path)
    except (OSError, ValueError, KeyError):
        return False


def seal(path, signature):
    path.with_suffix('.manifest.json').write_text(json.dumps(
        dict(signature=signature, sha256=digest(path)), indent=2) + '\n')


def grid_axes(args):
    if args.stage == 'plot' and (args.output/'protocol.json').exists():
        return [np.asarray(axis) for axis in json.loads((args.output/'protocol.json').read_text())['grid']]
    if not (args.reference / 'prediction.npz').exists():
        # The paper grid is reproducible without an older exploratory plot.
        return [np.linspace(-14.8,-7.649245292010964,240),np.linspace(88.,91.5,118)]
    with np.load(args.reference / 'prediction.npz') as data:
        axes = [data['latitude'], data['longitude']]
    # A regular grid is required by the supplied template's raster schema.
    return [np.linspace(axis[0], axis[-1], int(np.ceil((len(axis)-1)/3)) + 1) for axis in axes]


def worker(args):
    expected = json.loads(args.signature)
    assert digest(args.run/'best.pt') == expected['checkpoint']
    assert config_identity(args.output/'inference_config.yaml') == expected['config']
    assert inspect.getsource(worker) == expected['worker_implementation']
    for path,checksum in expected['sources'].items():
        assert digest(path) == checksum, f'Inference source changed: {path}'
    import torch
    from inference_runtime import configure_cuda_memory_from_environment, decode_values
    from plotting.plot_bathymetry_attention_ablation import compact_context, load_model
    from plotting.plot_bathymetry_modality_ablation import modality_scores, remove_modalities
    from plotting.query_attention_capture import capture_query_attention
    torch.set_num_threads(2)
    configure_cuda_memory_from_environment(args.device)
    _, predictor = load_model(args.run, args.output/'inference_config.yaml', args.device, ['train', 'val'])
    table = predictor._table(TARGET)
    names = predictor.modalities
    allowed = predictor.dataset._allowed_context_modality_ids[predictor.dataset.name_to_id[TARGET]]
    if args.phase in ('attention', 'maps'):
        lat, lon = grid_axes(args)
        xx, yy = np.meshgrid(lon, lat)
        frame = pd.DataFrame(dict(lat=yy.ravel(), lon=xx.ravel(), depth_m=0.))
    else:
        frame = pd.read_parquet(args.output/f'{args.benchmark}_queries.parquet')
    indices = np.arange(len(frame))[args.worker::args.workers]
    frame = frame.iloc[indices]
    if args.phase == 'attention':
        predictions = np.empty((1, len(frame)))
        scores = np.empty((len(frame), len(names)))
        shares = np.empty_like(scores)
        counts = np.empty_like(scores, dtype=np.int16)
    else:
        ranking = json.loads((args.output/'ranking.json').read_text())['top_names']
        top_ids = [predictor.dataset.name_to_id[name] for name in ranking]
        removals = [3, 5] if args.phase == 'maps' else ([0, 1, 2, 3, 4, 5] if args.benchmark == 'gebco' else [0])
        predictions = np.empty((len(removals), len(frame)))
    checks = {}
    resume_path=args.output/f'{args.phase}_{args.benchmark}_{args.worker}_progress.npz'
    completed=0
    if args.phase=='benchmark' and cache_valid(resume_path,expected):
        with np.load(resume_path) as saved:
            completed=int(saved['completed']);predictions[:,:completed]=saved['prediction']
            np.testing.assert_array_equal(saved['indices'],indices[:completed])
    for start in range(completed, len(frame), args.batch_size):
        stop = min(start+args.batch_size, len(frame))
        batch = frame.iloc[start:stop]
        built = compact_context(predictor._build_context(
            batch.lat.to_numpy(), batch.lon.to_numpy(), batch.depth_m.to_numpy(),
            table, allowed, return_row_metadata=False, context_query_workers=1))
        with torch.inference_mode():
            if args.phase == 'attention':
                with capture_query_attention(predictor.model) as capture:
                    pmf = predictor._predict_pmf_built_batch(TARGET, table, built, False)
                scores[start:stop], shares[start:stop], counts[start:stop] = modality_scores(capture.stacked(), built, len(names))
                predictions[0, start:stop] = decode_values(table, pmf.astype(np.float64))
                if start == 0:
                    ordinary = predictor._predict_pmf_built_batch(TARGET, table, built, False)
                    checks['capture_max_pmf_difference'] = float(np.max(np.abs(ordinary-pmf)))
                    np.testing.assert_allclose(ordinary, pmf, rtol=2e-4, atol=2e-5)
            else:
                for row, k in enumerate(removals):
                    changed = built if not k else remove_modalities(built, top_ids[:k], len(names))[0]
                    compact = compact_context(changed)
                    pmf = predictor._predict_pmf_built_batch(TARGET, table, compact, False)
                    predictions[row, start:stop] = decode_values(table, pmf.astype(np.float64))
                    if start == 0 and k == 3:
                        padded = predictor._predict_pmf_built_batch(TARGET, table, changed, False)
                        checks['compaction_max_pmf_difference'] = float(np.max(np.abs(padded-pmf)))
                        np.testing.assert_allclose(padded, pmf, rtol=2e-4, atol=2e-5)
        if args.phase=='benchmark' and (stop % (args.batch_size*256)==0 or stop==len(frame)):
            temp=resume_path.with_suffix('.tmp.npz')
            np.savez_compressed(temp,completed=stop,indices=indices[:stop],prediction=predictions[:,:stop])
            temp.replace(resume_path);seal(resume_path,expected)
        if start % (args.batch_size*16) == 0:
            print(args.phase, args.benchmark, f'{stop}/{len(frame)}', flush=True)
    data = dict(indices=indices, prediction=predictions, checks=json.dumps(checks))
    if args.phase == 'attention':
        data.update(scores=scores, shares=shares, counts=counts, names=np.asarray(names))
    assert np.isfinite(predictions).all()
    path = args.output/f'{args.phase}_{args.benchmark}_{args.worker}.npz'
    np.savez_compressed(path, **data)
    seal(path, json.loads(args.signature))


def assemble_ranking(args):
    names, scores, shares, counts = None, [], [], []
    for i in range(args.workers):
        with np.load(args.output/f'attention_region_{i}.npz') as part:
            if names is None:
                names = part['names']
            np.testing.assert_array_equal(names, part['names'])
            scores.append(part['scores']); shares.append(part['shares']); counts.append(part['counts'])
    scores, shares, counts = np.concatenate(scores), np.concatenate(shares), np.concatenate(counts)
    finite = np.isfinite(scores)
    means = np.divide(np.nansum(scores, axis=0), finite.sum(0), out=np.full(len(names), np.nan), where=finite.sum(0)>0)
    order = np.argsort(-np.where(np.isfinite(means), means, -np.inf), kind='stable')
    assert np.isfinite(means[order[:8]]).all()
    remainder = order[8:]
    other = np.divide(shares[:, remainder].sum(1), counts[:, remainder].sum(1),
                      out=np.zeros(len(scores)), where=counts[:, remainder].sum(1)>0).mean()
    ranking = dict(top_names=names[order[:8]].tolist(), top_scores=means[order[:8]].tolist(),
                   other_pooled_per_token=float(other),
                   protocol='Full-context regional mean share per token, all layers and heads; fixed for every removal')
    (args.output/'ranking.json').write_text(json.dumps(ranking, indent=2)+'\n')
    pd.DataFrame(dict(rank=np.arange(1, len(names)+1), modality=names[order],
                     mean_share_per_token=means[order], queries_with_context=finite.sum(0)[order])).to_csv(
                         args.output/'attention_ranking.csv', index=False)
    print('Fixed modality ranking:', ranking['top_names'], flush=True)


def infer(args):
    from evaluations.evaluate_bath2_paper import benchmark_frame, audit_no_test_leakage
    from spatial_index_service import launch_configured_node_local_service
    from train import load_config
    args.output.mkdir(parents=True, exist_ok=True)
    config = load_config(args.run/'config.yaml')
    if args.table_cache is not None:
        config['data']['table_cache']['path'] = str(args.table_cache)
    config['data']['target_context_points'] = 32
    config['data']['context_points_per_modality'] = 8
    config.setdefault('inference', {})['context_policy'] = 'target_holdout'
    config['data']['spatial_index']['service_processes'] = 12
    config['data']['spatial_index']['threads_per_process'] = 2
    audit_no_test_leakage(config)
    config_path = args.output/'inference_config.yaml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    for benchmark in ('gebco', 'seamounts', 'deeps'):
        frame = benchmark_frame(benchmark, shard_index=0, shard_count=1,
                                max_gebco_rows=None, sample_seed=42)
        path = args.output/f'{benchmark}_queries.parquet'
        if not path.exists() or not pd.read_parquet(path).equals(frame):
            frame.to_parquet(path, index=False)
    resource_files = {}
    def resource_identities(value):
        if isinstance(value,dict):
            for item in value.values():
                resource_identities(item)
        elif isinstance(value,str) and Path(value).is_file():
            resource_files[value] = digest(value)
    resource_identities(config['model'].get('static_text',{}))
    signature = dict(checkpoint=digest(args.run/'best.pt'), config=config_identity(config_path),
        config_identity_implementation=inspect.getsource(config_identity),
        context_splits=['train','val'], predictor_context_splits=['train','val','test'], grid=[axis.tolist() for axis in grid_axes(args)],
        worker_implementation=inspect.getsource(worker), ranking_implementation=inspect.getsource(assemble_ranking),
        sources={str(p):digest(p) for p in [ROOT/'model.py', ROOT/'inference_runtime.py',
            ROOT/'plotting/plot_bathymetry_attention_ablation.py', ROOT/'plotting/plot_bathymetry_modality_ablation.py',
            ROOT/'plotting/query_attention_capture.py', ROOT/'plotting/inference.py', ROOT/'data.py',
            ROOT/'value_codecs.py']}, resources=resource_files,
        queries={k:digest(args.output/f'{k}_queries.parquet') for k in ('gebco','seamounts','deeps')},
        parquet_stats={str(spec['path']):[Path(spec['path']).stat().st_size,
            Path(spec['path']).stat().st_mtime_ns] for spec in config['data']['modalities']},
        workers=args.workers)
    (args.output/'protocol.json').write_text(json.dumps(signature, indent=2)+'\n')
    service = None
    processes = []
    try:
        phases = [('attention','region'), ('maps','region'), ('benchmark','gebco'),
                  ('benchmark','seamounts'), ('benchmark','deeps')]
        for phase, benchmark in phases:
            phase_signature = {**signature, 'phase':phase, 'benchmark':benchmark}
            if phase != 'attention':
                phase_signature['ranking'] = digest(args.output/'ranking.json')
            missing = [i for i in range(args.workers) if not cache_valid(
                args.output/f'{phase}_{benchmark}_{i}.npz', phase_signature)]
            if missing and service is None:
                service = launch_configured_node_local_service(config, config_path, local_rank=0,
                    context_specs_override=(('block',('train','val')),))
                if service is not None:
                    service.wait_ready(1800)
            processes = []
            streams = []
            print(f'{phase}/{benchmark}: {args.workers-len(missing)}/{args.workers} valid cached shards', flush=True)
            try:
                for i in missing:
                    stream = (args.output/f'{phase}_{benchmark}_{i}.log').open('w')
                    streams.append(stream)
                    command = [sys.executable, '-u', '-m', 'plotting.bathymetry_figure', '--worker',str(i),
                        '--workers',str(args.workers), '--phase',phase, '--benchmark',benchmark,
                        '--run',str(args.run), '--output',str(args.output), '--reference',str(args.reference),
                        '--device',f'cuda:{args.devices.split(",")[i]}', '--batch-size',str(args.batch_size),
                        '--signature',json.dumps(phase_signature)]
                    processes.append(subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT))
                statuses = [p.wait() for p in processes]
                if any(statuses):
                    raise RuntimeError(f'{phase}/{benchmark}: worker failures {statuses}; see shard logs')
            finally:
                for stream in streams:
                    stream.close()
            if phase == 'attention':
                assemble_ranking(args)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        if service is not None:
            service.close()


def predictions(args, phase, benchmark, total):
    expected = {**json.loads((args.output/'protocol.json').read_text()),
                'phase':phase, 'benchmark':benchmark}
    if phase != 'attention':
        expected['ranking'] = digest(args.output/'ranking.json')
    result = None
    for i in range(args.workers):
        path = args.output/f'{phase}_{benchmark}_{i}.npz'
        if not cache_valid(path, expected):
            raise ValueError(f'Invalid cached prediction shard: {path}')
        with np.load(path) as part:
            np.testing.assert_array_equal(part['indices'], np.arange(total)[i::args.workers])
            if result is None:
                result = np.empty((part['prediction'].shape[0], total))
            result[:, part['indices']] = part['prediction']
    assert np.isfinite(result).all()
    return result


def single_predictions(args,plan,benchmark,query):
    if digest(args.output/f'{benchmark}_queries.parquet') != plan['queries'][benchmark]:
        raise ValueError('Single-modality results do not match the current benchmark queries')
    path = args.output/f'single_{benchmark}.npz'
    if not cache_valid(path,plan):
        raise ValueError(f'Single-modality cache invalid: {path}; run --stage infer')
    with np.load(path) as cached:
        prediction = cached['prediction']
        if prediction.shape != (len(query),) or not np.isfinite(prediction).all():
            raise ValueError('Invalid single-modality predictions')
        return prediction


def extended_predictions(args,query):
    protocol = json.loads((args.output/'protocol.json').read_text())
    plan = json.loads((args.output/'extended_protocol.json').read_text())
    if (plan['base_protocol'] != protocol or plan['removal_counts'] != [6,7,8] or
            plan['query_sha256'] != digest(args.output/'gebco_queries.parquet') or
            plan['ranking_sha256'] != digest(args.output/'ranking.json')):
        raise ValueError('Extended ablation inputs differ from the original evaluation')
    result = np.empty((3,len(query)))
    for i in range(plan['workers']):
        path = args.output/f'extended_gebco_{i}.npz'
        if not cache_valid(path,plan):
            raise ValueError(f'Invalid extended ablation shard {path}; run --stage infer')
        with np.load(path) as part:
            np.testing.assert_array_equal(part['indices'],np.arange(len(query))[i::plan['workers']])
            result[:,part['indices']] = part['prediction']
    assert np.isfinite(result).all()
    return result


def selected_predictions(args,total):
    plan = json.loads((args.output/'selected_maps_protocol.json').read_text())
    path = args.output/'selected_maps.npz'
    if (plan['base_protocol'] != json.loads((args.output/'protocol.json').read_text()) or
            plan['removal_counts'] != [2,4] or not cache_valid(path,plan)):
        raise ValueError('Selected map cache invalid; run --stage infer')
    with np.load(path) as part:
        values = part['prediction']
    assert values.shape == (2,total) and np.isfinite(values).all()
    return values


def payload(args):
    ranking = json.loads((args.output/'ranking.json').read_text())
    lat, lon = grid_axes(args)
    full = predictions(args, 'attention', 'region', len(lat)*len(lon))[0]
    removed = selected_predictions(args,len(lat)*len(lon))
    metrics, ablations, metric_rows, single_metrics = {}, {}, [], {}
    single_plan = json.loads((args.output/'single_protocol.json').read_text())
    protocol = json.loads((args.output/'protocol.json').read_text())
    for benchmark in ('gebco','seamounts','deeps'):
        if digest(args.output/f'{benchmark}_queries.parquet') != protocol['queries'][benchmark]:
            raise ValueError('Full-model results do not match the current benchmark queries')
        frame = pd.read_parquet(args.output/f'{benchmark}_queries.parquet')
        values = predictions(args, 'benchmark', benchmark, len(frame))
        if benchmark == 'gebco':
            values = np.concatenate((values,extended_predictions(args,frame)))
        errors = np.quantile(np.abs(values-frame.bathymetry_m.to_numpy()[None,:]), .6, axis=1)
        metrics[benchmark] = float(errors[0])
        for k,value in enumerate(errors):
            metric_rows.append(dict(benchmark=benchmark,model='TE',removed_modalities=k,
                p60_absolute_error_m=float(value),count=len(frame),
                removed_names=json.dumps(ranking['top_names'][:k])))
        prediction = single_predictions(args,single_plan,benchmark,frame)
        single_metrics[benchmark] = float(np.quantile(abs(prediction-frame.bathymetry_m.to_numpy()),.6))
        metric_rows.append(dict(benchmark=benchmark,model='TE single',removed_modalities=0,
            p60_absolute_error_m=single_metrics[benchmark],count=len(frame),removed_names='[]'))
        if benchmark == 'gebco':
            ablations = {str(k):float(value) for k,value in enumerate(errors)}
    maps = {key:dict(lon=lon.tolist(), lat=lat.tolist(),
                     z=(-values.reshape(len(lat),len(lon))).tolist())
            for key,values in [('full',full), ('top2',removed[0]), ('top4',removed[1])]}
    data = dict(provenance='Full V06 best.pt; target train+validation context, other modalities train+validation+test; 32 target / 8 other; fixed regional attention ranking; held-out benchmark queries never inserted into context.',
        benchmark_p60=metrics, single_benchmark_p60=single_metrics,
        attention=[dict(label=LABELS.get(name,name.replace('_',' ')),value=100*score)
            for name,score in zip(ranking['top_names'],ranking['top_scores'])] +
            [dict(label='Other (pooled)',value=100*ranking['other_pooled_per_token'])],
        ablation_p60=ablations, map_label='Depth below sea level (m)', maps=maps,
        removal_names=ranking['top_names'], attention_units='Mean context share per token (%)',
        map_removals=[2,4],
        ablation_dataset='Full filtered GEBCO test set',
        benchmark_counts={'gebco':len(pd.read_parquet(args.output/'gebco_queries.parquet')),'seamounts':9292,'deeps':1112})
    (args.output/'te2_data.json').write_text(json.dumps(data)+'\n')
    pd.DataFrame(metric_rows).to_csv(args.output/'metrics.csv',index=False)
    return data


def reference_colormap():
    """Exact depth palette and saturation used by the earlier ablation figures."""
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap, rgb_to_hsv, hsv_to_rgb
    cmap = LinearSegmentedColormap.from_list('reference_bathymetry',[
        (0,'#d6ac70'),(.14,'#e5c487'),(.26,'#dfd68d'),(.43,'#a1ca78'),
        (.55,'#79bfaa'),(.68,'#84c9dc'),(.84,'#829bcd'),(1,'#8174b7')])
    palette = cmap(np.linspace(0,1,256))
    hsv = rgb_to_hsv(palette[:,:3]); hsv[:,1] = np.clip(hsv[:,1]*1.25,0,1)
    palette[:,:3] = hsv_to_rgb(hsv)
    return ListedColormap(palette,name='reference_bathymetry_saturated')


def render(args, data):
    """Keep the template's panels; arrange the statistics for legible paper text."""
    import importlib.util
    os.environ.setdefault('MPLCONFIGDIR','/tmp/ten-bathymetry-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource, Normalize, TwoSlopeNorm
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import to_rgba
    from matplotlib.patches import FancyBboxPatch
    from scipy.ndimage import gaussian_filter
    template_path = ROOT/'paper_scripts/bathymetry_figure/figure_template.py'
    spec = importlib.util.spec_from_file_location('bathymetry_paper_template', template_path)
    template = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(template)
    template.validate_data(data)
    # Its grid validator also checks orientation, regular spacing and exact alignment.
    grids = [template.normalize_grid(data['maps'][key]) for key in ('full','top2','top4')]
    for grid in grids[1:]:
        assert grid['lon'] == grids[0]['lon'] and grid['lat'] == grids[0]['lat']
    references = pd.read_csv(ROOT/'paper_scripts/bathymetry_figure/external_benchmarks.csv')
    assert set(references.benchmark) == {'gebco','seamounts','deeps'}
    assert references.p60_m.ge(0).all() and references.source.notna().all()
    green, single_green, orange, gray = '#087f6c', '#64bc8c', '#bc6637', '#b8b8b8'
    multimodal_label = 'Transparent Earth'
    plt.rcParams.update({'font.size':8, 'axes.titlesize':9, 'axes.labelsize':8,
                         'xtick.labelsize':8, 'ytick.labelsize':8,
                         'pdf.fonttype':42,
                         'axes.spines.top':False, 'axes.spines.right':False})
    fig = plt.figure(figsize=(7.2,7.6))
    for i,(key,title) in enumerate(zip(('gebco','seamounts','deeps'),
                                     ('GEBCO test set','Seamount summits','Deeps'))):
        axis = fig.add_axes([.135+.315*i,.805,.17,.145])
        rows = [(r.model,r.p60_m) for r in references.loc[references.benchmark == key].itertuples()]
        rows.append((multimodal_label,data['benchmark_p60'][key]))
        rows.append(('TE single',data['single_benchmark_p60'][key]))
        rows.sort(key=lambda row:row[1],reverse=True)
        row_heights = np.array([2. if row[0]==multimodal_label else 1. for row in rows])
        positions = np.cumsum(row_heights)-row_heights/2
        display_labels = [multimodal_label.replace(' ', '\n') if row[0]==multimodal_label else row[0] for row in rows]
        bars = axis.barh(positions,[r[1] for r in rows],height=.65,tick_label=display_labels,
                         color=[green if r[0]==multimodal_label else single_green if r[0]=='TE single' else gray for r in rows])
        axis.set_ylim(row_heights.sum()+.15,-.15)
        axis.bar_label(bars, fmt='%.0f', padding=2, fontsize=8)
        axis.set_xlim(0,max(r[1] for r in rows)*1.30)
        axis.set_xlabel('P60 error (m) ↓',labelpad=0)
        axis.tick_params(axis='x',pad=1)
        axis.set_title(f'({"abc"[i]})  {title}', x=-.65,loc='left',fontweight='bold',pad=10)
        for label in axis.get_yticklabels():
            if label.get_text().replace('\n',' ') == multimodal_label:
                label.set_color(green); label.set_fontweight('bold')
                label.set_linespacing(.95)
            elif label.get_text() == 'TE single':
                label.set_color(green)
    attention = fig.add_axes([.405,.555,.125,.165])
    entries = data['attention']
    attention.barh(np.arange(len(entries)),[row['value'] for row in entries],height=.65,color=green)
    attention.set_yticks(np.arange(len(entries)),[f'{i+1}  {row["label"]}' if i<8 else row['label']
                        for i,row in enumerate(entries)])
    attention.invert_yaxis()
    attention.set_xlabel('Context share / token (%)')
    attention.tick_params(axis='y',length=0)
    fig.text(.035,.737,'(d)  Attention allocation',fontweight='bold',fontsize=9)
    ablation = fig.add_axes([.665,.555,.285,.165])
    keys = list(range(9))
    values = [data['ablation_p60'][str(k)] for k in keys]
    group_colors = {2:'#cc851d',4:'#8054a5'}
    ablation.plot(keys,values,'o-',color=green,markersize=3,linewidth=1.3,zorder=3)
    for k,color in group_colors.items():
        ablation.axvline(k,color=color,linestyle='--',linewidth=1.8,zorder=2)
    ablation.set(xlabel='Top-ranked modalities removed',ylabel='P60 error (m)',xticks=keys)
    ablation.grid(axis='y',alpha=.2)
    ablation.set_ylim(bottom=0)
    fig.text(.57,.737,'(e)  Cumulative ablation · GEBCO test',fontweight='bold',fontsize=9)
    arrays = [np.asarray(grid['z'],dtype=float) for grid in grids]
    full, top2, top4 = arrays
    d2, d4 = top2-full, top4-full
    limits = (float(np.floor(np.min(arrays)/500)*500),float(np.ceil(np.max(arrays)/500)*500))
    limit = max(1.,float(np.ceil(max(np.abs(d2).max(),np.abs(d4).max())/100)*100))
    cmap = reference_colormap()
    diff_cmap = plt.get_cmap('RdBu_r')
    depth_norm, diff_norm = Normalize(*limits), TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
    lon,lat = grids[0]['lon'],grids[0]['lat']
    dx,dy = abs(lon[1]-lon[0])/2,abs(lat[1]-lat[0])/2
    extent = [min(lon)-dx,max(lon)+dx,min(lat)-dy,max(lat)+dy]
    cell_dx = 111195.08*np.cos(np.deg2rad(np.mean(lat)))*abs(lon[1]-lon[0])
    cell_dy = 111195.08*abs(lat[1]-lat[0])
    for k,left in ((2,.249),(4,.617)):
        fig.add_artist(FancyBboxPatch((left,.112),.359,.383,
            boxstyle='round,pad=.003,rounding_size=.006',transform=fig.transFigure,
            facecolor=to_rgba(group_colors[k],.10),edgecolor=group_colors[k],
            linewidth=.9,zorder=-1))
    for i,(array,difference) in enumerate(zip((full,top2,d2,top4,d4),(False,False,True,False,True))):
        axis = fig.add_axes([.07+.184*i,.125,.165,.315])
        image = array if difference else LightSource(315,45).shade_rgb(
            cmap(depth_norm(array))[...,:3],gaussian_filter(-array,.65),vert_exag=6,
            dx=cell_dx,dy=cell_dy,blend_mode='soft',fraction=1.2)
        axis.imshow(image,origin='upper',extent=extent,interpolation='bilinear',
                    aspect=1/np.cos(np.deg2rad(np.mean(lat))),
                    cmap=diff_cmap if difference else None,norm=diff_norm if difference else None)
        if not difference:
            axis.contour(lon,lat,array,levels=np.arange(limits[0],limits[1]+1,500),
                         colors='black',linewidths=.2,alpha=.22)
        if i == 0:
            axis.set_xticks([89,90,91])
            axis.set_yticks([-14,-12,-10,-8],labels=['14','12','10','8'])
            axis.set_xlabel('Longitude (°E)',labelpad=2)
            axis.set_ylabel('Latitude (°S)',labelpad=2)
            axis.tick_params(length=2,pad=2)
        else:
            axis.set_xticks([]);axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(True); spine.set_color('#cad3d8'); spine.set_linewidth(.5)
        axis.set_title(f'({"fghij"[i]})  {"Difference" if difference else "Prediction"}',fontsize=8,pad=6,loc='left')
    fig.text(.1525,.47,'All modalities',ha='center',color=green,fontweight='bold',fontsize=9)
    fig.text(.4285,.47,'Remove top 2',ha='center',color=group_colors[2],fontweight='bold',fontsize=9)
    fig.text(.7965,.47,'Remove top 4',ha='center',color=group_colors[4],fontweight='bold',fontsize=9)
    for bounds,norm,color,label in (([.10,.06,.32,.012],depth_norm,cmap,'Depth below sea level (m)'),
                                   ([.58,.06,.32,.012],diff_norm,diff_cmap,'Ablated − full (m)')):
        colorbar = fig.colorbar(ScalarMappable(norm=norm,cmap=color),cax=fig.add_axes(bounds),orientation='horizontal')
        colorbar.set_label(label)
    fig.savefig(FIGURE,dpi=500,facecolor='white',bbox_inches='tight')
    fig.savefig(FIGURE.with_suffix('.pdf'),dpi=500,facecolor='white',bbox_inches='tight')
    plt.close(fig)
    caption = (f'Full V06 model; checkpoint SHA256 {json.loads((args.output/"protocol.json").read_text())["checkpoint"]}. '
        'Target train+validation context, 32 bathymetry observations and up to 8 per other modality from train+validation+test. '
        'TE single is the separately trained bathymetry-only model, with 32 bathymetry context '
        'observations and the identical benchmark queries. GEBCO predictions are reused from the '
        'verified earlier single-modality evaluation; seamount and deeps predictions are newly cached. '
        'P60 is the 60th percentile of absolute error with linear quantile interpolation. '
        'Benchmarks: filtered GEBCO ≥4 km from training observations (100,000-point sample, seed 42), '
        'all 9,292 seamount summits and 1,112 deeps. Seamounts/deeps follow the source validation benchmark protocol. '
        'Published baselines are Table 4 no-additional-GEBCO-training results; their full GEBCO evaluation '
        'set differs in size from the TE sample. Attention is the regional full-context mean share per '
        'observation token, averaged over queries, all layers and heads. Other pools the remaining tokens. '
        'The Workshop prefix identifies datasets from the public SWOT Bathymetry Workshop release; '
        'unprefixed entries are separate data sources. '
        f'{sum(name.startswith("swot_workshop_") for name in data["removal_names"][:8])} '
        'of the eight highest-ranked modalities are explicitly sourced from that release. '
        'One fixed ranking is used for every query and cumulative ablation; all tokens of removed '
        'modalities are masked without replenishment. The ablation curve uses the exact same 100,000 '
        'GEBCO queries for k=0..8, and includes the full-context k=0 baseline. '
        'Maps cover 88–91.5°E and 14.8–7.649°S on a 240×118 grid. Regional maps are spatial illustrations, '
        'not held-out error estimates. Map values are depth below sea level; differences are ablated '
        'minus full depth, with a common symmetric color scale. The top-2 and top-4 removed modalities '
        'are given by the first 2 and 4 entries of attention_ranking.csv. Orange and purple guide '
        'lines mark removals 2 and 4 and match the corresponding map-group backgrounds. '
        'The full-context map labels longitude in degrees east and latitude in degrees south.\n')
    (args.output/'caption.txt').write_text(caption)
    print(f'Wrote {FIGURE}',flush=True)
    print(f'Wrote {FIGURE.with_suffix(".pdf")}',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['infer','plot','all'], default='all')
    parser.add_argument('--run', type=Path, default=ROOT/'runs/bigbase5/v06_4node')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--reference', type=Path, default=ROOT/'plots/bathymetry_88E_91p5E_north_791km_2x')
    parser.add_argument('--table-cache', type=Path, help='Optional rebuilt backing cache')
    parser.add_argument('--devices', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--worker', type=int)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--phase', choices=['attention','maps','benchmark'], default='attention')
    parser.add_argument('--benchmark', default='region')
    parser.add_argument('--signature')
    args = parser.parse_args()
    os.chdir(ROOT)
    args.workers = args.workers or len(args.devices.split(','))
    if args.worker is not None:
        worker(args); return
    if args.stage in ('infer','all'):
        infer(args)
        from plotting.bathymetry_extended_ablation import prepare as prepare_extended
        prepare_extended(args)
        from plotting.bathymetry_single_model_benchmarks import prepare
        prepare(args)
    if args.stage in ('plot','all'):
        if args.stage == 'plot':
            args.workers = json.loads((args.output/'protocol.json').read_text())['workers']
        render(args, payload(args))


if __name__ == '__main__':
    main()
