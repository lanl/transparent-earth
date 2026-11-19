"""Export native ../tlr Geysers inference without running its map rendering."""
from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml


def source_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def export(args, directory, expected):
    import torch
    import netCDF4
    from scipy.interpolate import RegularGridInterpolator
    from sklearn.neighbors import KDTree
    from plotting.geothermal_figure import fingerprint, interval_statistics

    root = args.ice_root.resolve()
    native = root / 'figures/plot_bht_local_map.py'
    # Import with distinct module names: TEN also has model.py and utils.py.
    model_module = source_module('ice_source_model', root / 'model.py')
    utils = source_module('ice_source_utils', root / 'utils.py')
    selected = {'load_model', 'load_elevation_interpolator', 'get_elevation', 'latlon_depth_to_ecef'}
    tree = ast.parse(native.read_text())
    code = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)
                           and node.name in selected], type_ignores=[])
    namespace = dict(torch=torch, np=np, pd=pd, yaml=yaml, os=os, netCDF4=netCDF4,
                     RegularGridInterpolator=RegularGridInterpolator,
                     TransformerRegressor=model_module.TransformerRegressor)
    exec(compile(code, str(native), 'exec'), namespace)
    config_path = root / 'runs/ablations/step_by_step/step4/config_bht_local_map.yaml'
    checkpoint = config_path.parent / 'best_checkpoint_BHT_Test_Multimodal.pt'
    device = torch.device(args.device)
    from inference_runtime import configure_cuda_memory_from_environment
    configure_cuda_memory_from_environment(device)
    model, config = namespace['load_model'](config_path, checkpoint, device)
    source = pd.read_csv(root / 'data/bottom_hole_temperature_combined_all.dat', sep=r'\s+')
    depths = source.Depth.to_numpy(np.float32)
    latitudes = source.LAT.to_numpy(np.float32)
    longitudes = source.LON.to_numpy(np.float32)
    temperatures = source.bottom_hole_temperature.to_numpy(np.float32)
    elevation = namespace['load_elevation_interpolator'](str(root / 'data'))
    if elevation is None:
        raise RuntimeError('Native ICE elevation grid is required for reproducible inference')
    elevs = elevation(np.column_stack([latitudes, longitudes])).astype(np.float32)
    lat_rad, lon_rad = np.deg2rad(latitudes), np.deg2rad(longitudes)
    raw = np.column_stack([depths, lat_rad, lon_rad, elevs])
    mean, std = raw.mean(axis=0), raw.std(axis=0) + 1e-6
    target_mean, target_std = temperatures.mean(), temperatures.std() + 1e-6
    radius = 6371000.0 - depths
    ecef = np.stack([radius*np.cos(lat_rad)*np.cos(lon_rad),
                     radius*np.cos(lat_rad)*np.sin(lon_rad), radius*np.sin(lat_rad)], axis=1)
    locations = pd.read_csv(root / config['locations_file'])
    site = locations[locations.name.str.lower().str.contains('geysers')].iloc[0]
    center = np.asarray(namespace['latlon_depth_to_ecef'](
        np.deg2rad(float(site.latitude)), np.deg2rad(float(site.longitude)), 0.), dtype=np.float64).reshape(1, 3)
    neighbors = KDTree(ecef)
    context_rows = neighbors.query(center, k=config['m_points'])[1][0]
    native_rows = neighbors.query_radius(center, r=float(site.radius)*1000)[0]
    bin_edges = np.linspace(-8, 8, config['n_quantization'] + 1).astype(np.float32)
    centers = torch.as_tensor((bin_edges[:-1] + bin_edges[1:]) / 2, device=device)
    task = np.array([0., 1.], dtype=np.float32)
    context = np.column_stack([(raw[context_rows] - mean) / std,
                                np.broadcast_to(task, (len(context_rows), 2))])
    x = torch.as_tensor(context, dtype=torch.float32, device=device)[None]
    y = torch.as_tensor(utils.quantize_one_hot((temperatures[context_rows]-target_mean)/target_std,
                                              bin_edges[1:-1]), dtype=torch.float32, device=device)[None]

    def predict(frame):
        query_lat = frame.lat.to_numpy(np.float32)
        query_lon = frame.lon.to_numpy(np.float32)
        query_depth = frame.depth_m.to_numpy(np.float32)
        query_elev = elevation(np.column_stack([query_lat, query_lon])).astype(np.float32)
        query_raw = np.column_stack([query_depth, np.deg2rad(query_lat), np.deg2rad(query_lon), query_elev])
        features = np.column_stack([(query_raw-mean)/std, np.broadcast_to(task, (len(frame), 2))])
        probabilities = []
        lowers, uppers, means = [], [], []
        with torch.inference_mode():
            for start in range(0, len(frame), 100):
                batch = torch.as_tensor(features[start:start+100], dtype=torch.float32, device=device)
                pmf = utils.get_pmf_from_logits(model(x.expand(len(batch), -1, -1),
                                                     y.expand(len(batch), -1, -1), batch))
                low, high = utils.get_confidence_intervals_from_pmf(pmf, bin_edges, confidence_level=.95)
                means.extend(((pmf*centers).sum(1)*target_std+target_mean).cpu().numpy())
                lowers.extend((low*target_std+target_mean).cpu().numpy())
                uppers.extend((high*target_std+target_mean).cpu().numpy())
                probabilities.append(pmf.cpu().numpy())
        result = frame.copy()
        result['prediction'], result['lower95'], result['upper95'] = means, lowers, uppers
        probs = np.concatenate(probabilities).astype(np.float64)
        physical_edges = bin_edges.astype(float)*float(target_std)+float(target_mean)
        if 'observed' in frame:
            ids = np.clip(np.searchsorted(physical_edges, frame.observed.to_numpy(), side='right')-1, 0, probs.shape[1]-1)
            previous = np.column_stack([np.zeros(len(probs)), np.cumsum(probs, axis=1)])
            frac = np.clip((frame.observed.to_numpy()-physical_edges[ids])/
                           (physical_edges[ids+1]-physical_edges[ids]), 0, 1)
            result['pit'] = np.clip(previous[np.arange(len(probs)), ids]+probs[np.arange(len(probs)), ids]*frac, 0, 1)
        return result, probs, physical_edges

    directory.mkdir(parents=True, exist_ok=True)
    queries = pd.read_parquet(args.output / 'cache/multimodal/predictions.parquet')
    queries = queries[['row_id', 'lat', 'lon', 'depth_m', 'observed']].astype(
        {name: 'float64' for name in ('lat', 'lon', 'depth_m', 'observed')})
    paired, probabilities, edges = predict(queries)
    paired.to_csv(directory / 'geysers_predictions.csv', index=False, float_format='%.17g')
    paired.to_parquet(directory / 'predictions.parquet', index=False)
    native_frame = pd.DataFrame(dict(lat=latitudes[native_rows], lon=longitudes[native_rows],
                                     depth_m=depths[native_rows], observed=temperatures[native_rows]))
    native_predictions, _, _ = predict(native_frame)
    native_predictions.to_csv(directory / 'geysers_native_radius_predictions.csv', index=False, float_format='%.17g')
    profile = pd.DataFrame(dict(lat=float(site.latitude), lon=float(site.longitude),
                                depth_m=np.linspace(0, 6000, 100).astype(np.float32)))
    profile, _, _ = predict(profile)
    profile.to_csv(directory / 'geysers_depth_profile.csv', index=False, float_format='%.17g')
    np.savez_compressed(directory / 'distributions.npz', probabilities=probabilities, bin_edges_celsius=edges,
                        row_id=paired.row_id.to_numpy())
    stats = interval_statistics(paired)
    stats.update(native_site=site.to_dict(), native_observation_count=len(native_rows),
                 context_rows=context_rows.tolist(), context_count=int(config['m_points']),
                 normalization_source=str(root/'data/bottom_hole_temperature_combined_all.dat'),
                 native_functions=sorted(selected), checkpoint=str(checkpoint))
    (directory / 'statistics.json').write_text(json.dumps(stats, indent=2)+'\n')
    names = ('predictions.parquet', 'geysers_predictions.csv', 'geysers_native_radius_predictions.csv',
             'geysers_depth_profile.csv', 'distributions.npz', 'statistics.json')
    manifest = dict(inputs=expected, outputs={name:fingerprint(directory/name) for name in names})
    (directory/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(f'ICE: exported {len(paired)} paired observations, {len(native_rows)} native-radius observations and 100 profile depths', flush=True)
