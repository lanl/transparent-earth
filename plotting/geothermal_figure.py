"""Real-data geothermal figure: independently cached inference and rendering."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / 'data/benchmarks/bht'
DEFAULT_OUTPUT = ROOT / 'plots/geothermal_figure/v06_32_8_target_holdout'
SCHEMA = 1
ASSETS = ROOT / 'paper_scripts/geothermal_figure/data'
LABELS = {'ice': 'In-Context Earth', 'single': 'TE · single modality', 'multimodal': 'Transparent Earth'}
COLORS = {'ice': '#4169a6', 'single': '#64bc8c', 'multimodal': '#087f68'}
GEYSERS_PURPLE = '#8054a6'
FIGURE_PATH = ROOT / 'paper_scripts/geothermal_figure/geothermal_figure.png'


def fingerprint(path, *, hash_content=True):
    path = Path(path).resolve()
    stat = path.stat()
    result = dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if hash_content:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        result['sha256'] = digest.hexdigest()
    return result


def inputs_for(args, key, run):
    # Saved training configs are materialized. No torch/model imports are needed
    # to validate a cache or to render figures on a CPU-only machine.
    config_path = run / 'config.yaml'
    config = yaml.safe_load(config_path.read_text())
    files = {config_path, run / 'best.pt'}
    def resource_files(value):
        if isinstance(value, dict):
            for item in value.values():
                resource_files(item)
        elif isinstance(value, list):
            for item in value:
                resource_files(item)
        elif isinstance(value, str):
            path = Path(value)
            if path.suffix in ('.npz', '.json', '.yaml', '.joblib') and path.is_file():
                files.add(path)
                if path.suffix == '.npz' and path.with_suffix('.json').is_file():
                    files.add(path.with_suffix('.json'))
    resource_files(config)
    return dict(schema_version=SCHEMA, model=key, context_splits=['train', 'val'],
        target_context=32, other_context=0 if key == 'single' else 8,
        bounds=list(args.bounds), query_policy='all BHT observations within the specified window',
        context_policy='target_holdout; additionally exclude all BHT records exactly matching each query latitude/longitude/depth',
        cdf_convention='uniform probability density within each fitted temperature bin',
        resources=[fingerprint(p) for p in sorted(files)],
        sources=[fingerprint(s['path'], hash_content=False) for s in config['data']['modalities']],
        inference_implementation=hashlib.sha256((inspect.getsource(infer_model) +
                                    inspect.getsource(interval_statistics)).encode()).hexdigest(),
        runtime_implementation=[fingerprint(ROOT / p) for p in
                                ('plotting/inference.py', 'inference_runtime.py', 'model.py',
                                 'data.py', 'value_codecs.py', 'evaluations/evaluate_bath2_paper.py')])


def artifact_matches(path, expected):
    actual = fingerprint(path)
    return all(actual[key] == expected[key] for key in ('size', 'sha256'))


def valid_cache(directory, expected=None):
    try:
        manifest = json.loads((directory / 'manifest.json').read_text())
        if manifest['inputs']['schema_version'] != SCHEMA:
            return False, 'cache schema changed'
        if expected is not None and manifest['inputs'] != expected:
            return False, 'inference inputs or protocol changed'
        if not {'predictions.parquet', 'distributions.npz', 'statistics.json'} <= set(manifest['outputs']):
            return False, 'missing required cached data'
        for name, identity in manifest['outputs'].items():
            if not artifact_matches(directory / name, identity):
                return False, f'{name} changed'
        return True, 'matching inputs and intact outputs'
    except (OSError, ValueError, KeyError, TypeError):
        return False, 'missing or invalid manifest/output'


def interval_statistics(frame):
    for name in ('observed', 'prediction', 'lower95', 'upper95', 'pit'):
        if not np.isfinite(frame[name]).all():
            raise ValueError(f'Nonfinite {name}')
    if (frame.lower95 > frame.upper95).any() or not frame.pit.between(0, 1).all():
        raise ValueError('Invalid predictive interval or PIT')
    n = len(frame)
    if n == 0:
        raise ValueError('No observations in the region')
    pits = np.sort(frame.pit.to_numpy())
    ks = max(np.max(np.arange(1, n + 1) / n - pits), np.max(pits - np.arange(n) / n))
    return dict(count=n, mae_celsius=float(np.abs(frame.prediction - frame.observed).mean()),
                coverage95=float(((frame.observed >= frame.lower95) & (frame.observed <= frame.upper95)).mean()),
                median_interval_width_celsius=float((frame.upper95 - frame.lower95).median()),
                pit_ks=float(ks))


def infer_model(args, key, run, directory, expected):
    import torch
    from plotting.analyze_bigbase5_modality_attention import load_predictor
    from plotting.inference import ContextObservationOverride
    from evaluations.evaluate_bath2_paper import pit_values
    from inference_runtime import decode_values, interpolated_quantile
    from spatial_index_service import launch_configured_node_local_service, SOCKET_ENV, AUTHKEY_ENV, READY_ENV

    class QueryExcludedContext(ContextObservationOverride):
        def nearest_indices(self, query_ecef, *, query_latitudes, query_longitudes, query_depths_m, **kwargs):
            selected = []
            for point, lat, lon, depth in zip(query_ecef, query_latitudes, query_longitudes, query_depths_m, strict=True):
                count = min(len(self.values), self.k + 1)
                while True:
                    _, indices = self.tree.query(point, k=count)
                    indices = np.atleast_1d(indices).astype(np.int64)
                    identical = ((self.latitudes[indices] == lat) & (self.longitudes[indices] == lon)
                                 & (self.depths_m[indices] == depth))
                    kept = indices[~identical][:self.k]
                    if len(kept) == self.k:
                        selected.append(kept)
                        break
                    if count == len(self.values):
                        raise ValueError('Too few distinct BHT context observations')
                    count = min(len(self.values), count * 2)
            return selected

    directory.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((run / 'config.yaml').read_text())
    config['data']['target_context_points'] = 32
    config['data']['context_points_per_modality'] = 0 if key == 'single' else 8
    config.setdefault('inference', {})['context_policy'] = 'target_holdout'
    config['data']['spatial_index']['service_processes'] = 12
    config['data']['spatial_index']['threads_per_process'] = 2
    config_path = directory / 'inference_config.yaml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    previous = {key: os.environ.get(key) for key in (SOCKET_ENV, AUTHKEY_ENV, READY_ENV)}
    service = None
    try:
        service = launch_configured_node_local_service(config, config_path, local_rank=0,
                             context_specs_override=(('block', ('train', 'val')),))
        if service is not None:
            service.wait_ready(config['data']['spatial_index']['startup_timeout_seconds'])
        _, predictor = load_predictor(SimpleNamespace(config=config_path, run_dir=run, device=args.device,
                                                      context_splits=('train', 'val')))
        table = predictor._table('bht_temperature')
        a, b, c, d = args.bounds
        ids = np.flatnonzero((table.lat >= a) & (table.lat <= b) & (table.lon >= c) & (table.lon <= d))
        if not len(ids):
            raise ValueError('No BHT observations in the requested bounds')
        frame = pd.DataFrame(dict(row_id=ids, lat=table.lat[ids], lon=table.lon[ids],
                                  depth_m=table.depth[ids], observed=table.values[ids]))
        frame['source_split'] = 'unknown'
        for split in ('train', 'val', 'test'):
            frame.loc[np.isin(ids, getattr(table, f'{split}_indices')), 'source_split'] = split
        rows = predictor._context_rows(table)
        override = QueryExcludedContext(table.lat[rows], table.lon[rows], table.depth[rows], table.values[rows],
            k=32, row_text_ids=None if table.row_text_ids is None else table.row_text_ids[rows],
            row_numeric_metadata=table.row_numeric_metadata[rows])
        target_id = predictor.dataset.name_to_id[table.name]
        pmfs = []
        for start in range(0, len(frame), args.batch_size):
            batch = frame.iloc[start:start + args.batch_size]
            selected = batch.row_id.to_numpy(np.int64)
            width = predictor.dataset.row_metadata_resources['numeric_field_ids'].shape[1]
            numeric = np.full((len(batch), width), np.nan, dtype=np.float32)
            values = table.row_numeric_metadata[selected]
            numeric[:, :values.shape[1]] = values
            built = predictor._build_context(batch.lat.to_numpy(), batch.lon.to_numpy(), batch.depth_m.to_numpy(),
                table, list(range(len(predictor.modalities))), {target_id: override}, return_row_metadata=True,
                query_row_text_ids=table.row_text_ids[selected], query_row_numeric_values=numeric)
            with torch.inference_mode():
                pmfs.append(predictor._predict_pmf_built_batch(table.name, table, built, True))
            print(f'{key}: {min(start + args.batch_size, len(frame))}/{len(frame)} Geysers observations', flush=True)
        pmf = np.concatenate(pmfs).astype(np.float64)
        pmf /= pmf.sum(axis=1, keepdims=True)
        frame['prediction'] = decode_values(table, pmf)
        frame['lower95'] = interpolated_quantile(pmf, table.codec, .025)
        frame['upper95'] = interpolated_quantile(pmf, table.codec, .975)
        frame['pit'] = pit_values(pmf, frame.observed.to_numpy(), table.codec)
        stats = interval_statistics(frame)
        stats['source_split_counts'] = frame.source_split.value_counts().to_dict()
        stats['checkpoint'] = str(run / 'best.pt')
        frame.to_parquet(directory / 'predictions.parquet', index=False)
        np.savez_compressed(directory / 'distributions.npz', probabilities=pmf,
                            bin_edges_celsius=table.codec.bin_edges * table.codec.value_std + table.codec.value_mean,
                            row_id=ids)
        (directory / 'statistics.json').write_text(json.dumps(stats, indent=2) + '\n')
        outputs = {p: fingerprint(directory / p) for p in
                   ('predictions.parquet', 'distributions.npz', 'statistics.json')}
        manifest = dict(inputs=expected, outputs=outputs)
        temporary = directory / 'manifest.tmp'
        temporary.write_text(json.dumps(manifest, indent=2) + '\n')
        temporary.replace(directory / 'manifest.json')
    finally:
        if service is not None:
            service.close()
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def external_scores(path):
    table = pd.read_csv(path, keep_default_na=False)
    required = {'method', 'mae_celsius', 'source', 'verification_status', 'include', 'comparison_note'}
    if not required <= set(table.columns):
        raise ValueError(f'Benchmark CSV needs columns: {sorted(required)}')
    table = table[table.include.astype(str).str.lower().isin(('true', '1', 'yes'))].copy()
    if not table.verification_status.isin(('verified', 'repository_reference')).all():
        raise ValueError('Included external benchmarks need verified or repository_reference status')
    table['mae_celsius'] = pd.to_numeric(table.mae_celsius)
    if not np.isfinite(table.mae_celsius).all() or (table.mae_celsius < 0).any() or not table.source.str.strip().all():
        raise ValueError('External benchmarks need finite nonnegative scores and sources')
    return table


def cache_benchmark(args, runs):
    from types import SimpleNamespace
    from shutil import copyfile
    from plotting.compare_single_modality_benchmarks import stage

    # Score the frozen US cohort with the newly trained single-modality model.
    single_run = ROOT / 'runs/single_modality/v01/bht'
    work = args.output / 'cache/test_single'
    work.mkdir(parents=True, exist_ok=True)
    query_path = BASELINE / 'bht_queries.parquet'
    options = SimpleNamespace(output=work, devices=args.devices, batch_size=args.test_batch_size)
    paths = [work / f'single_bht_{i}.parquet' for i in range(len(args.devices.split(',')))]
    inputs = dict(model=inputs_for(args, 'single', single_run), queries=fingerprint(query_path),
                  workers=len(paths), batch_size=options.batch_size,
                  implementation=[fingerprint(ROOT / 'plotting' / name) for name in
                                  ('compare_single_modality_benchmarks.py', 'analyze_bigbase5_modality_attention.py')])
    manifest_path = work / 'shards.json'
    try:
        manifest = json.loads(manifest_path.read_text())
        reusable = manifest['inputs'] == inputs and all(
            artifact_matches(path, manifest['outputs'][path.name]) for path in paths)
    except (OSError, KeyError, TypeError, ValueError):
        reusable = False
    if not reusable:
        copyfile(query_path, work / query_path.name)
        stage(options, 'single', single_run, ['bht'], other_context=0, target_context=32)
    frame = pd.concat(pd.read_parquet(path) for path in paths).sort_values('query_id')
    query = pd.read_parquet(query_path)
    np.testing.assert_array_equal(frame.query_id, np.arange(len(query)))
    for col in ('lat', 'lon', 'depth', 'observed'):
        np.testing.assert_array_equal(frame[col], query[col])
    if not reusable:
        temporary = manifest_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(inputs=inputs, outputs={p.name: fingerprint(p) for p in paths})))
        temporary.replace(manifest_path)
    count = len(query)
    scores = {'single': float(np.abs(frame.prediction - frame.observed).mean())}
    provenance = [fingerprint(single_run / 'best.pt'), fingerprint(query_path),
                  *(fingerprint(path) for path in paths)]
    directory = args.output / 'cache/test_multimodal'
    valid, reason = valid_cache(directory)
    if not valid:
        raise ValueError(f'Corrected test predictions required for benchmark: {reason}')
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest['inputs'] != test_inputs(args):
        raise ValueError('Test prediction protocol does not match current inputs')
    frame = pd.read_parquet(directory/'predictions.parquet')
    query = pd.read_parquet(BASELINE/'bht_queries.parquet')
    for col in ('lat', 'lon', 'depth', 'observed'):
        np.testing.assert_array_equal(frame[col], query[col])
    scores['multimodal'] = float(np.abs(frame.prediction-frame.observed).mean())
    provenance.append(fingerprint(directory/'predictions.parquet'))
    directory = args.output / 'cache'
    directory.mkdir(parents=True, exist_ok=True)
    data = dict(scores=scores, count=count, predictions=provenance)
    path = directory / 'benchmark.json'
    content = json.dumps(data, indent=2) + '\n'
    if not path.exists() or path.read_text() != content:
        path.write_text(content)
    (directory / 'benchmark_manifest.json').write_text(json.dumps(
        dict(schema_version=SCHEMA, output=fingerprint(path)), indent=2) + '\n')


def read_benchmark_cache(output):
    manifest = json.loads((output / 'cache/benchmark_manifest.json').read_text())
    path = output / 'cache/benchmark.json'
    if manifest['schema_version'] != SCHEMA or not artifact_matches(path, manifest['output']):
        raise ValueError('Benchmark cache invalid; run --stage infer')
    return json.loads(path.read_text())


def ice_asset_valid(csv_path):
    try:
        manifest = json.loads(csv_path.with_suffix('.metadata.json').read_text())
        for name, expected in manifest['artifacts'].items():
            if not artifact_matches(csv_path.parent / name, expected):
                return False
        if csv_path.name not in manifest['artifacts']:
            return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def read_ice(args):
    if not ice_asset_valid(args.ice_csv):
        raise ValueError(f'ICE artifact missing or invalid: {args.ice_csv}; run --stage infer')
    return pd.read_csv(args.ice_csv, float_precision='round_trip')


def prepare_ice(args):
    # This is a pinned result, independent of future changes in ../tlr.
    # Valid artifacts are reused without even accessing the source repository.
    if ice_asset_valid(args.ice_csv) and not args.refresh_ice:
        print(f'ICE: reusing pinned CSV artifact {args.ice_csv}', flush=True)
        return
    from plotting.export_ice_geysers import export
    import shutil
    root = args.ice_root.resolve()
    sources = [root / p for p in (
        'figures/plot_bht_local_map.py', 'model.py', 'utils.py',
        'runs/ablations/step_by_step/step4/config_bht_local_map.yaml',
        'runs/ablations/step_by_step/step4/best_checkpoint_BHT_Test_Multimodal.pt',
        'analysis/user_locs_paper.csv', 'data/bottom_hole_temperature_combined_all.dat')]
    expected = dict(schema_version=SCHEMA, model='In-Context Earth',
        sources=[fingerprint(path) for path in sources],
        elevation=fingerprint(root/'data/ETOPO1_Ice_g_gmt4.grd', hash_content=False),
        paired_queries=fingerprint(args.output/'cache/multimodal/predictions.parquet'),
        implementation=fingerprint(ROOT/'plotting/export_ice_geysers.py'),
        protocol='native Geysers fixed nearest 40-observation context, combined-all normalization; no rotation ensemble')
    directory = args.output / 'cache/ice'
    export(args, directory, expected)
    args.ice_csv.parent.mkdir(parents=True, exist_ok=True)
    destinations = {
        'geysers_predictions.csv': args.ice_csv,
        'geysers_native_radius_predictions.csv': args.ice_csv.with_name('in_context_earth_geysers_native_radius.csv'),
        'geysers_depth_profile.csv': args.ice_csv.with_name('in_context_earth_geysers_depth_profile.csv'),
    }
    artifacts = {}
    for source, destination in destinations.items():
        shutil.copy2(directory/source, destination)
        artifacts[destination.name] = fingerprint(destination)
    metadata = dict(provenance=expected, artifacts=artifacts,
                    statistics=json.loads((directory/'statistics.json').read_text()))
    args.ice_csv.with_suffix('.metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(f'ICE: saved pinned repository artifact {args.ice_csv}', flush=True)


def test_inputs(args):
    expected = inputs_for(args, 'multimodal', args.multi_run)
    expected.pop('bounds')
    expected.update(cohort='US configured block test',
        query_policy='same 30,241 US BHT test queries as the benchmark',
        context_policy='target_holdout: target train+validation; other modalities train+validation+test',
        query_file=fingerprint(BASELINE/'bht_queries.parquet'),
        worker_implementation=fingerprint(ROOT/'plotting/geothermal_test_inference.py'))
    return expected


def prepare_test(args):
    expected = test_inputs(args)
    directory = args.output/'cache/test_multimodal'
    valid, reason = valid_cache(directory, expected)
    print(f'Test calibration: {"cache hit" if valid else "cache miss"} ({reason})', flush=True)
    if not valid:
        from plotting.geothermal_test_inference import dispatch
        dispatch(args, directory, expected)


# Inference and rendering share this grid definition; only inference depends on depth.
MAP_REGIONS = {'us': ('United States of America', (-125., -66., 24., 50.)),
               'australia': ('Australia', (112., 154., -44., -10.))}


def map_geometries():
    from cartopy.io import shapereader
    source = shapereader.natural_earth('50m', 'cultural', 'admin_0_countries')
    records = list(shapereader.Reader(source).records())
    return {key: next(r.geometry for r in records if r.attributes['ADMIN'] == country)
            for key, (country, _) in MAP_REGIONS.items()}


def map_queries(args):
    from shapely import contains_xy
    geometries = map_geometries()
    frames = []
    for key, (_, bounds) in MAP_REGIONS.items():
        west,east,south,north=bounds
        lon=np.arange(west,east+args.map_spacing/2,args.map_spacing)
        lat=np.arange(south,north+args.map_spacing/2,args.map_spacing)
        xx,yy=np.meshgrid(lon,lat)
        mask=contains_xy(geometries[key],xx,yy)
        iy,ix=np.nonzero(mask)
        frames.append(pd.DataFrame(dict(region=key,iy=iy,ix=ix,lat=yy[mask],lon=xx[mask],depth_m=args.map_depth)))
    frame=pd.concat(frames,ignore_index=True)
    frame['query_id']=np.arange(len(frame))
    return frame


def map_inputs(args):
    expected=inputs_for(args,'multimodal',args.multi_run)
    expected.pop('bounds')
    expected.update(query_policy='country-masked regular grid; unspecified query metadata',
        context_policy='target_holdout: BHT train+validation; other modalities train+validation+test',
        map_depth_m=args.map_depth,map_spacing_degrees=args.map_spacing,regions=MAP_REGIONS,
        statistic='predictive mean in Celsius',
        inference_implementation=hashlib.sha256((inspect.getsource(map_worker)+inspect.getsource(map_queries)).encode()).hexdigest())
    # JSON canonical form for manifest equality (tuples become lists).
    return json.loads(json.dumps(expected))


def map_worker(args):
    from plotting.analyze_bigbase5_modality_attention import load_predictor
    directory=args.output/'cache/maps'
    _,predictor=load_predictor(SimpleNamespace(config=directory/'inference_config.yaml',
        run_dir=args.multi_run,device=args.device,context_splits=('train','val')))
    query=pd.read_parquet(directory/'queries.parquet').iloc[args.map_worker::len(args.devices.split(','))].copy()
    means=[];probabilities=[]
    for start in range(0,len(query),256):
        batch=query.iloc[start:start+256]
        result=predictor.predict_points('bht_temperature',batch.lat.to_numpy(),batch.lon.to_numpy(),batch.depth_m.to_numpy(),
            statistic='mean',batch_size=args.test_batch_size,context_build_batch_size=256,
            context_query_workers=1,use_recorded_context_metadata=True)
        means.append(result.values);probabilities.append(result.probabilities)
        print(f'Map shard {args.map_worker}: {min(start+256,len(query))}/{len(query)}',flush=True)
    query['mean_temperature_c']=np.concatenate(means)
    assert np.isfinite(query.mean_temperature_c).all()
    query.to_parquet(directory/f'shard-{args.map_worker}.parquet',index=False)
    table=predictor._table('bht_temperature')
    pmf=np.concatenate(probabilities)
    np.testing.assert_allclose(query.mean_temperature_c,pmf@table.codec.bin_centers,rtol=1e-5,atol=1e-4)
    np.savez_compressed(directory/f'shard-{args.map_worker}.npz',query_id=query.query_id,
        probabilities=pmf,bin_centers_celsius=table.codec.bin_centers)


def prepare_maps(args):
    import subprocess,sys
    directory=args.output/'cache/maps';directory.mkdir(parents=True,exist_ok=True)
    expected=map_inputs(args)
    manifest_path=directory/'manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        if manifest['inputs']==expected and all(artifact_matches(directory/name,fp) for name,fp in manifest['outputs'].items()):
            print('Temperature maps: cache hit',flush=True);return
    queries=map_queries(args);queries.to_parquet(directory/'queries.parquet',index=False)
    print('Temperature-map queries:',queries.region.value_counts().to_dict(),flush=True)
    config=yaml.safe_load((args.multi_run/'config.yaml').read_text())
    config['data']['target_context_points']=32;config['data']['context_points_per_modality']=8
    config.setdefault('inference',{})['context_policy']='target_holdout'
    config['data']['spatial_index']['service_processes']=12
    config['data']['spatial_index']['threads_per_process']=2
    config_path=directory/'inference_config.yaml';config_path.write_text(yaml.safe_dump(config,sort_keys=False))
    from spatial_index_service import launch_configured_node_local_service,SOCKET_ENV,AUTHKEY_ENV,READY_ENV
    previous={key:os.environ.get(key) for key in (SOCKET_ENV,AUTHKEY_ENV,READY_ENV)}
    service=None;processes=[];streams=[]
    try:
        service=launch_configured_node_local_service(config,config_path,local_rank=0,
            context_specs_override=(('block',('train','val')),('block',('train','val','test'))))
        if service:service.wait_ready(1800)
        for i,device in enumerate(args.devices.split(',')):
            stream=(directory/f'gpu-{i}.log').open('w');streams.append(stream)
            processes.append(subprocess.Popen([sys.executable,'-u',str(ROOT/'paper_scripts/geothermal_figure/make_figure.py'),
                '--map-worker',str(i),'--device',f'cuda:{device}','--devices',args.devices,
                '--output',str(args.output),'--multi-run',str(args.multi_run),'--test-batch-size',str(args.test_batch_size)],
                stdout=stream,stderr=subprocess.STDOUT))
        statuses=[p.wait() for p in processes]
        if any(statuses):raise RuntimeError(f'Temperature-map workers failed: {statuses}; see {directory}')
        frame=pd.concat([pd.read_parquet(directory/f'shard-{i}.parquet') for i in range(len(processes))]).sort_values('query_id')
        np.testing.assert_array_equal(frame.query_id,queries.query_id)
        frame.to_parquet(directory/'predictions.parquet',index=False)
        outputs=['queries.parquet','predictions.parquet']+[f'shard-{i}.npz' for i in range(len(processes))]
        manifest_path.write_text(json.dumps(dict(inputs=expected,outputs={name:fingerprint(directory/name) for name in outputs}),indent=2)+'\n')
        print('Temperature maps cached:',len(frame),'mean predictions',flush=True)
    finally:
        for process in processes:
            if process.poll() is None:process.terminate()
        for process in processes:process.wait()
        for stream in streams:stream.close()
        if service:service.close()
        for key,value in previous.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value


def render_maps(fig,args):
    import matplotlib.pyplot as plt
    import matplotlib.colors as colors
    import matplotlib.patheffects as path_effects
    import cartopy.crs as ccrs
    import cartopy.feature as cf
    directory=args.output/'cache/maps'
    manifest=json.loads((directory/'manifest.json').read_text())
    assert manifest['inputs']['map_depth_m']==args.map_depth and manifest['inputs']['map_spacing_degrees']==args.map_spacing
    assert artifact_matches(directory/'predictions.parquet',manifest['outputs']['predictions.parquet'])
    frame=pd.read_parquet(directory/'predictions.parquet')
    norm=colors.Normalize(30,190)
    temperature_cmap=colors.LinearSegmentedColormap.from_list(
        'muted_temperature',
        ['#4c477e', '#477cac', '#61a8b4', '#96bda4',
         '#d8cd89', '#e5ae72', '#ce795c', '#a84848'], N=256)
    geo=ccrs.PlateCarree();geometries=map_geometries()
    for key,position,letter,title,projection in [
        ('us',[.025,.67,.56,.265],'a','United States',ccrs.LambertConformal(central_longitude=-96,central_latitude=38,standard_parallels=(33,45))),
        ('australia',[.605,.67,.38,.265],'b','Australia',ccrs.LambertConformal(central_longitude=134,central_latitude=-27,standard_parallels=(-18,-36),cutoff=30))]:
        ax=fig.add_axes(position,projection=projection)
        ax.set_anchor('N')
        bounds=MAP_REGIONS[key][1];ax.set_extent(bounds,crs=geo)
        ax.set_facecolor('#edf2f5')
        ax.add_feature(cf.LAND.with_scale('50m'),facecolor='#e4e6e5',edgecolor='none',zorder=0)
        subset=frame[frame.region.eq(key)]
        lon=np.arange(bounds[0],bounds[1]+args.map_spacing/2,args.map_spacing)
        lat=np.arange(bounds[2],bounds[3]+args.map_spacing/2,args.map_spacing)
        values=np.full((len(lat),len(lon)),np.nan)
        values[subset.iy.to_numpy(),subset.ix.to_numpy()]=subset.mean_temperature_c
        mesh=ax.pcolormesh(lon,lat,values,cmap=temperature_cmap,norm=norm,transform=geo,shading='nearest',rasterized=True)
        ax.add_geometries([geometries[key]],crs=geo,facecolor='none',edgecolor='#383d46',linewidth=.45,zorder=3)
        ax.add_feature(cf.STATES.with_scale('50m'),edgecolor='#ffffff',linewidth=.25,alpha=.5,zorder=2)
        ax.spines['geo'].set_visible(False)
        ax.set_title(f'({letter})  {title}',loc='left',fontweight='bold',fontsize=9,pad=7)
        if key=='us':
            for color, width, alpha in [('white', 4.4, .5), (GEYSERS_PURPLE, 1.5, 1)]:
                ax.scatter([-122.8], [38.8], transform=geo, s=64, facecolors='none',
                           edgecolors=color, linewidths=width, alpha=alpha, zorder=6)
            ax.annotate('The Geysers', xy=(-122.8, 38.8), xycoords=geo._as_mpl_transform(ax),
                        xytext=(7, 4), textcoords='offset points', color=GEYSERS_PURPLE,
                        fontsize=8.5, fontweight='bold', zorder=6,
                        path_effects=[path_effects.withStroke(linewidth=1.8, foreground='white')])
    cax=fig.add_axes([.26,.632,.48,.014])
    colorbar=fig.colorbar(mesh,cax=cax,orientation='horizontal',extend='neither')
    colorbar.set_ticks([30,70,110,150,190])
    colorbar.set_label(f'Mean predicted temperature at {args.map_depth/1000:g} km depth (°C)',fontsize=8.5)
    colorbar.ax.tick_params(labelsize=8,length=3)
    colorbar.outline.set_linewidth(.5)

def render(args, runs):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib-geothermal-figure')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    frames, stats = {'ice':read_ice(args)}, {}
    stats['ice'] = interval_statistics(frames['ice'])
    for key, run in runs.items():
        directory = args.output / 'cache' / key
        valid, reason = valid_cache(directory)
        if not valid:
            raise RuntimeError(f'{key} cache invalid ({reason}); run --stage infer first')
        frames[key] = pd.read_parquet(directory / 'predictions.parquet')
        stats[key] = interval_statistics(frames[key])
        manifest = json.loads((directory / 'manifest.json').read_text())
        if manifest['inputs']['bounds'] != list(args.bounds):
            raise ValueError('Cached region differs from --bounds; run --stage infer')
    for col in ('row_id', 'lat', 'lon', 'depth_m', 'observed'):
        np.testing.assert_array_equal(frames['ice'][col], frames['multimodal'][col])
    test_directory = args.output/'cache/test_multimodal'
    valid, reason = valid_cache(test_directory)
    if not valid:
        raise RuntimeError(f'Test calibration cache invalid ({reason}); run --stage infer')
    test_frame = pd.read_parquet(test_directory/'predictions.parquet')
    test_stats = interval_statistics(test_frame)
    references = external_scores(args.benchmarks)
    benchmark_cache = read_benchmark_cache(args.output)
    scores, n, provenance = (benchmark_cache[key] for key in ('scores', 'count', 'predictions'))
    # Size in physical paper units: labels remain 8.5 pt at a 7.2-inch text width.
    plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
                         'pdf.fonttype': 42,
                         'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
                         'legend.fontsize': 8.5, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig = plt.figure(figsize=(7.2, 5.1))
    grid = fig.add_gridspec(2, 3, width_ratios=(1.0, 1.28, 1.28), hspace=.68, wspace=.5)
    benchmark = fig.add_subplot(grid[0, 0])
    calibration = fig.add_subplot(grid[1, 0])
    labels = references.method.tolist() + [LABELS['single'], LABELS['multimodal']]
    values = references.mae_celsius.tolist() + [scores['single'], scores['multimodal']]
    colors = [COLORS['ice'] if method == 'In-Context Earth' else '#b8b8b8'
              for method in references.method] + [COLORS['single'], COLORS['multimodal']]
    order = np.argsort(-np.asarray(values),kind='stable')
    labels = [labels[i] for i in order]
    values = [values[i] for i in order]
    colors = [colors[i] for i in order]
    bars = benchmark.barh(labels, values, color=colors, height=.55)
    for label in benchmark.get_yticklabels():
        if label.get_text() == LABELS['multimodal']:
            label.set_fontweight('bold')
    benchmark.invert_yaxis()
    benchmark.bar_label(bars, fmt='%.1f', padding=5)
    benchmark.set(xlabel='MAE (°C)', xlim=(0, max(values) * 1.22))
    # Anchor above the method-label margin as well as the bars.
    benchmark.set_title('(c)  Temperature benchmark', x=-1.3, loc='left',
                        fontweight='bold', pad=10)
    example = frames['ice']
    depth_max = max(1., math.ceil(example.depth_m.max() / 1000))
    temperature_max = max(100., math.ceil(example.observed.max() / 50) * 50)
    geysers_panels = []
    for letter, (key, frame) in zip(('d', 'e'), frames.items(), strict=True):
        axis = fig.add_subplot(grid[:, 1 if key == 'ice' else 2])
        geysers_panels.append(axis)
        axis.set_facecolor('none')
        inside = (frame.observed >= frame.lower95) & (frame.observed <= frame.upper95)
        for mask, marker, color in ((inside, 'o', '#202c35'), (~inside, 'x', '#bd6233')):
            axis.scatter(frame.loc[mask, 'observed'], frame.loc[mask, 'depth_m'] / 1000,
                         s=9, marker=marker, color=color, linewidths=.8)
        axis.set(xlim=(min(0., math.floor(example.observed.min() / 50) * 50), temperature_max),
                 ylim=(depth_max, 0), xlabel='Temperature (°C)')
        if key == 'ice':
            axis.set_ylabel('Depth (km)')
        axis.grid(axis='y', alpha=.2)
        axis.set_axisbelow(True)
        axis.set_title(f'({letter})  The Geysers\n{LABELS[key]}', loc='left', color=COLORS[key],
                       fontweight='bold', pad=10)
        axis.text(.97, .95, f'{stats[key]["coverage95"]:.1%} coverage',
                  transform=axis.transAxes, ha='right', va='top', fontsize=9, color=COLORS[key])
        axis.annotate('95% target', xy=(.97, .95), xycoords='axes fraction',
                      xytext=(0, -12), textcoords='offset points', ha='right', va='top',
                      fontsize=8.5, color='#202c35')
    pits = np.sort(test_frame.pit.to_numpy())
    calibration.step(np.r_[0, pits, 1], np.r_[0, np.arange(1, len(pits) + 1) / len(pits), 1],
                     where='post', color=COLORS['multimodal'], linewidth=2)
    calibration.plot([0, 1], [0, 1], '--', color='#202c35', linewidth=1)
    # The two-sided KS gap can occur before or after an empirical CDF jump.
    before = np.arange(len(pits)) / len(pits)
    after = (np.arange(len(pits)) + 1) / len(pits)
    gaps = np.concatenate((after - pits, pits - before))
    maximum = int(np.argmax(gaps))
    index = maximum % len(pits)
    location = pits[index]
    empirical = after[index] if maximum < len(pits) else before[index]
    calibration.vlines(location, min(location, empirical), max(location, empirical),
                       color='#bd6233', linewidth=2.5, zorder=5)
    calibration.annotate(f'KS = {test_stats["pit_ks"]:.3f}',
                         xy=(location, (location + empirical) / 2),
                         xytext=(.04, .8), textcoords='axes fraction', color='#bd6233',
                         arrowprops=dict(arrowstyle='->', color='#bd6233', linewidth=1))
    calibration.set(xlim=(0, 1), ylim=(0, 1), xlabel='PIT value', ylabel='Empirical cumulative probability')
    calibration.set_title('(f)  Test-set calibration', loc='left', fontweight='bold', pad=10)
    calibration.grid(alpha=.15)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker='o', color='#202c35', linestyle='none',
                               label="Inside model's 95% confidence interval"),
                        Line2D([], [], marker='x', color='#bd6233', linestyle='none',
                               label="Outside model's 95% confidence interval")],
               loc='lower center', bbox_to_anchor=(.65, .005), ncol=1, frameon=False)
    fig.subplots_adjust(left=.245, right=.985, top=.88, bottom=.18)
    # The benchmark needs room for method names; calibration can use that margin.
    position = calibration.get_position()
    calibration.set_position([.105, .07, position.x1 - .105, position.y1 - .07])
    # Preserve the benchmark/profile panels in physical units below the map row.
    old_height=5.1;new_height=8.6;offset=.01
    fig.set_size_inches(7.2,new_height)
    for axis in fig.axes:
        box=axis.get_position()
        axis.set_position([box.x0,offset+box.y0*old_height/new_height,box.width,box.height*old_height/new_height])
    geysers_drop = 0.14 / new_height  # 0.14 inches below the original position
    for panel in geysers_panels:
        panel.set_position(panel.get_position().translated(0, -geysers_drop))
    for legend in fig.legends:
        legend.set_bbox_to_anchor((.65, offset + .005 * old_height / new_height - geysers_drop))
    render_maps(fig,args)
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = Bbox.union([ax.get_tightbbox(renderer) for ax in geysers_panels])
    bounds = bounds.transformed(fig.transFigure.inverted())
    fig.add_artist(FancyBboxPatch(
        (bounds.x0, bounds.y0), bounds.width, bounds.height,
        transform=fig.transFigure, boxstyle='round,pad=0.008,rounding_size=0.006',
        facecolor='#f1ebf6', edgecolor=GEYSERS_PURPLE, linewidth=1.5, zorder=-1))
    path = FIGURE_PATH
    fig.savefig(path, dpi=args.dpi, bbox_inches='tight', facecolor='white')
    fig.savefig(path.with_suffix('.pdf'), dpi=args.dpi, bbox_inches='tight', facecolor='white')
    if args.svg:
        fig.savefig(path.with_suffix('.svg'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    report = dict(region_statistics=stats, test_statistics={'multimodal':test_stats},
                  us_benchmark_mae=scores, benchmark_test_samples=n,
                  external_benchmarks=references.to_dict(orient='records'),
                  benchmark_predictions=provenance, bounds=list(args.bounds),
                  ice_artifact=fingerprint(args.ice_csv),
                  maps=dict(depth_m=args.map_depth,spacing_degrees=args.map_spacing,statistic='predictive mean',
                            predictions=fingerprint(args.output/'cache/maps/predictions.parquet')))
    (args.output / 'figure_data.json').write_text(json.dumps(report, indent=2) + '\n')
    caption = ('In-Context Earth, single-modality TE and full V06 model comparison. Both TE models in panel c use the established US BHT test queries '
               f'(n={n:,}), train+validation context, and 32 BHT observations; full V06 additionally uses '
               'up to 8 observations per other modality from train+validation+test. '
               f'The Geysers panels use all {len(example)} BHT observations within latitude '
               f'[{args.bounds[0]}, {args.bounds[1]}], longitude [{args.bounds[2]}, {args.bounds[3]}]. '
               'For V06, each query and coordinate/depth duplicates are excluded from its BHT inference context. '
               'The ICE results reproduce the native tlr local-profile workflow, including its fixed nearest '
               '40-point context and combined-all normalization. Geysers observations occur in the V06 '
               'training partition; this case study does not measure independent-well generalization. '
               'External benchmark values are the reported source-manuscript values under their original '
               'protocols and splits. Coverage uses central 95% predictive '
               'intervals. PIT is computed by linear interpolation within the fitted temperature bins. '
               f'The calibration panel shows only V06 on {len(test_frame):,} held-out US test queries, '
               'not the Geysers case-study points. The vertical KS marker shows the maximum absolute '
               'gap between the empirical PIT CDF (including its left limits) and the uniform reference.\n')
    caption += (f'Panels a–b show the full V06 predictive mean temperature at {args.map_depth/1000:g} km depth '
                f'on a {args.map_spacing:g}-degree land-masked grid over the contiguous US and Australia, including Tasmania. '
                'Both maps use the same Celsius color scale and the same 32+8 target-holdout context policy. '
                'They are spatial predictions, not held-out evaluation maps. Both maps use a fixed 30–190 °C color scale. Predictions outside this range take the nearest endpoint color.\n')
    (args.output / 'caption.txt').write_text(caption)
    print(f'Wrote {path}', flush=True)
    print(f'Wrote {path.with_suffix(".pdf")}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map-depth',type=float,default=3000.)
    parser.add_argument('--map-spacing',type=float,default=.15)
    parser.add_argument('--map-worker',type=int)
    parser.add_argument('--maps-only',action='store_true')
    parser.add_argument('--stage', choices=('infer', 'plot', 'all'), default='all')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--benchmarks', type=Path, default=ROOT / 'paper_scripts/geothermal_figure/external_benchmarks.csv')
    parser.add_argument('--multi-run', type=Path, default=ROOT / 'runs/bigbase5/v06_4node')
    parser.add_argument('--ice-root', type=Path, default=ROOT.parent/'tlr')
    parser.add_argument('--ice-csv', type=Path, default=ASSETS/'in_context_earth_geysers_predictions.csv')
    parser.add_argument('--refresh-ice', action='store_true', help='Explicitly replace the pinned ICE artifacts')
    parser.add_argument('--devices', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--test-batch-size', type=int, default=8)
    parser.add_argument('--bounds', nargs=4, type=float, default=(38.6, 38.95, -123.05, -122.55),
                        metavar=('LAT_MIN', 'LAT_MAX', 'LON_MIN', 'LON_MAX'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--dpi', type=int, default=400)
    parser.add_argument('--svg', action='store_true')
    args = parser.parse_args()
    if args.bounds[0] >= args.bounds[1] or args.bounds[2] >= args.bounds[3] or args.batch_size <= 0:
        parser.error('Bounds must be increasing and batch size must be positive')
    os.chdir(ROOT)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    args.multi_run = args.multi_run.resolve()
    args.ice_csv = args.ice_csv.resolve()
    if args.map_worker is not None:
        return map_worker(args)
    if args.map_depth<0 or args.map_spacing<=0:
        parser.error('Map depth must be nonnegative and spacing positive')
    runs = {'multimodal': args.multi_run}
    if args.maps_only:
        if args.stage in ('infer','all'):prepare_maps(args)
        if args.stage in ('plot','all'):render(args,runs)
        return
    if args.stage in ('infer', 'all'):
        for key, run in runs.items():
            expected = inputs_for(args, key, run)
            directory = args.output / 'cache' / key
            valid, reason = valid_cache(directory, expected)
            print(f'{key}: {"cache hit" if valid else "cache miss"} ({reason})', flush=True)
            if not valid:
                infer_model(args, key, run, directory, expected)
        prepare_ice(args)
        prepare_test(args)
        cache_benchmark(args, runs)
        prepare_maps(args)
    if args.stage in ('plot', 'all'):
        render(args, runs)


if __name__ == '__main__':
    main()
