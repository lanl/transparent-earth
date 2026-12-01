"""Reproduce V06 same-well and test-target context-ablation tables.

Run from the repository root with
    uv run python paper_scripts/geothermal_ablations/make_table.py

Valid caches are used without model loading. Otherwise, evaluate the same US
BHT test queries with two binary choices. Same-well observations are included
or excluded, and other test-set temperatures are withheld or available.
Same-well observations comprise temperature, geothermal gradient, heat flow
and thermal conductivity. The implementation uses horizontal proximity within
10 m as a proxy for well identity, regardless of depth. The query record and
exact copies of it are always excluded. Context slots are refilled to retain
32 temperature observations and up to 8 per other modality.

The default run writes one LaTeX file containing the temperature, geothermal-gradient
and heat-flow tables, in that order.
Use --benchmarks temperature, gradient or heat_flow to select tables. Gradient
uses the frozen Colombian 80/20 partition and MAE. Heat flow uses the existing
African benchmark and RMSE. Their available-context cases add other benchmark
test observations, preserving each benchmark's original target-context pool.

Fresh inference requires the checkpoint, its config, prepared modality/table
and embedding caches, and benchmark data used by the existing V06 workflow.
Use --devices and --batch-size to select GPU resources, --force to recompute,
and --cached-only to prohibit inference. The default output is
geothermal_ablations.tex beside this script. Use --output to select a different
destination. Requires LaTeX booktabs.
"""
from pathlib import Path
import argparse
import ast
import csv
import hashlib
import json
import math
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'plots/bigbase5/v06_geothermal_ablations'
RUN = ROOT / 'runs/bigbase5/v06_4node'
REFERENCE = ROOT / 'configs/bigbase5/v06_evaluation.yaml'
BACKEND = ROOT / 'plotting/evaluate_bht_joint_radius.py'
HELPER = ROOT / 'plotting/evaluate_bht_thermal_radius.py'
OUTPUT = Path(__file__).with_name('geothermal_ablations.tex')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def identity(run):
    return dict(schema_version=1, checkpoint=digest(run / 'best.pt'),
                training_config=digest(run / 'config.yaml'),
                backend=digest(BACKEND), helper=digest(HELPER),
                radii_m=[0,10], context=[32,8], query_count=30241,
                distance='horizontal, all depths',
                excluded_modalities=['bht_temperature','geothermal_gradient','heat_flow','thermal_conductivity'])


def validate(rows):
    if len(rows) != 2 or [int(r['exclusion_radius_m']) for r in rows] != [0,10]:
        raise ValueError('Expected exactly the no-exclusion and 10 m rows')
    for row in rows:
        if int(row['count']) != 30241:
            raise ValueError('Unexpected US BHT query count')
        for key in ['heldout_mae_c','available_mae_c']:
            if not math.isfinite(float(row[key])) or float(row[key]) < 0:
                raise ValueError(f'Invalid MAE in {key}')
    return rows


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def legacy_results(checkpoint):
    """Import the existing verified experiments, without redoing GPU inference."""
    import numpy as np
    import pandas as pd
    if not REFERENCE.exists():
        raise FileNotFoundError(REFERENCE)
    config_hash = digest(REFERENCE)
    base = ROOT / 'plots/bigbase5'
    folders = ['v06_bht_thermal_exclusion_10m',
               'v06_bht_test_context_thermal_exclusions',
               'v06_bht_joint_thermal_temperature_exclusions']
    frames = []
    for folder in folders:
        path = base / folder
        protocol = json.loads((path / 'protocol.json').read_text())
        if protocol['checkpoint'] != checkpoint or protocol['config'] != config_hash:
            raise ValueError('Existing experiment checkpoint/config differs')
        if folder == folders[-1]:
            if protocol['excluded_modalities'] != ['bht_temperature','geothermal_gradient','heat_flow','thermal_conductivity']:
                raise ValueError('Existing joint exclusion differs')
            if ['heldout_10m', False, 10.] not in protocol['cases'] or ['available_10m', True, 10.] not in protocol['cases']:
                raise ValueError('Missing joint-exclusion cases')
        elif protocol.get('allow_test_bht', False) != (folder == folders[1]):
            raise ValueError('Existing temperature-context policy differs')
        frames.append(pd.read_csv(path / 'predictions.csv'))
    for frame in frames:
        if len(frame) != 30241:
            raise ValueError('Unexpected legacy query count')
        np.testing.assert_array_equal(frame[['latitude','longitude','depth']].to_numpy(np.float32),
                                      frames[0][['latitude','longitude','depth']].to_numpy(np.float32))
        np.testing.assert_allclose(frame.truth, frames[0].truth, rtol=0, atol=1e-10)
    def mae(frame, column):
        return float(abs(frame[column]-frame.truth).mean())
    rows = [dict(exclusion_radius_m=0, count=30241, heldout_mae_c=mae(frames[0],'baseline'), available_mae_c=mae(frames[1],'baseline')),
            dict(exclusion_radius_m=10, count=30241, heldout_mae_c=mae(frames[2],'heldout_10m'), available_mae_c=mae(frames[2],'available_10m'))]
    return validate(rows)


def infer(args):
    # Keep heavy model imports confined to the cache-miss path.
    sys.path.insert(0, str(ROOT))
    import yaml
    from train import load_config
    config = load_config(args.run_dir / 'config.yaml')
    config['data']['target_context_points'] = 32
    config['data']['context_points_per_modality'] = 8
    config.setdefault('inference', {})['context_policy'] = 'target_holdout'
    config['data']['spatial_index']['service_processes'] = 12
    config['data']['spatial_index']['threads_per_process'] = 2
    path = args.cache_dir / 'inference_config.yaml'
    content = yaml.safe_dump(config, sort_keys=False)
    if not path.exists() or path.read_text() != content:
        path.write_text(content)
    command = [sys.executable, '-u', '-m', 'plotting.evaluate_bht_joint_radius', '--paper-table',
               '--run-dir', str(args.run_dir), '--config', str(path), '--output', str(args.cache_dir),
               '--devices', args.devices, '--batch-size', str(args.batch_size)]
    if args.force:
        command.append('--force')
    subprocess.run(command, cwd=ROOT, check=True)
    return validate(read_csv(args.cache_dir / 'comparison.csv'))


def results(args):
    sig = identity(args.run_dir)
    cache = args.cache_dir / 'table_results.json'
    if not args.force and cache.exists():
        saved = json.loads(cache.read_text())
        if saved.get('identity') == sig:
            print('Using cached table results. No model loading or inference.')
            return validate(saved['rows'])
    rows = None
    if not args.force and not args.no_legacy_cache:
        try:
            rows = legacy_results(sig['checkpoint'])
            print('Reusing completed V06 evaluations. No inference needed.')
        except (OSError, ValueError, KeyError, AssertionError) as error:
            print(f'Existing experiment caches unavailable or incompatible: {error}', flush=True)
    if rows is None:
        if args.cached_only:
            raise RuntimeError('No valid cache and --cached-only was specified')
        rows = infer(args)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(dict(identity=sig, rows=rows), indent=2)+'\n')
    with (args.cache_dir / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['exclusion_radius_m','count','heldout_mae_c','available_mae_c'])
        writer.writeheader();writer.writerows(rows)
    return rows


def render(rows):
    rows = validate(rows)
    lines = [r'\begin{table}[htbp]', r'\centering',
             r'\caption{TE temperature MAE ($^{\circ}$C) under four context settings for 30,241 US test observations (lower is better). Same-well information includes temperature, geothermal gradient, heat flow, and thermal conductivity, with the query observation always withheld.}',
             r'\label{tab:geothermal-ablations}', r'\small', r'\renewcommand{\arraystretch}{1.18}',
             r'\begin{tabular}{lrr}', r'\toprule',
             r'& \multicolumn{2}{c}{Other test-set temperatures} \\', r'\cmidrule(lr){2-3}',
             r'Same-well observations & Withheld & Available \\', r'\midrule']
    for row in rows:
        # Keep the numerical cache schema compatible with completed inference.
        label = 'Included' if int(row['exclusion_radius_m']) == 0 else 'Excluded'
        lines.append(f"{label} & {float(row['heldout_mae_c']):.1f} & {float(row['available_mae_c']):.1f} " + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines)+'\n'


EXTRA_CACHE = ROOT / 'plots/bigbase5/v06_gradient_heat_flow_ablations'
EXTRA_BACKEND = ROOT / 'plotting/evaluate_thermal_benchmark_ablations.py'
sys.path.insert(0, str(ROOT))
from other_models.heat_flow import cohort
EXTRA_KEYS = {'gradient': ('geothermal_gradient_colombia', 863), 'heat_flow': ('vertical_heat_flux', cohort.count())}


def extra_results(args):
    expected_checkpoint = digest(args.run_dir / 'best.pt')
    destination = EXTRA_CACHE if args.cache_dir == CACHE else args.cache_dir / 'gradient_heat_flow'
    config_path = REFERENCE if args.run_dir == RUN.resolve() and REFERENCE.exists() else destination / 'inference_config.yaml'
    def function_source(path, name):
        source = path.read_text()
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
        return ast.get_source_segment(source, node) + '\n'
    expected_code = hashlib.sha256((function_source(EXTRA_BACKEND, 'worker') +
                                   function_source(HELPER, 'select_outside')).encode()).hexdigest()
    def read():
        protocol = json.loads((destination / 'protocol.json').read_text())
        if protocol['checkpoint'] != expected_checkpoint or protocol['config'] != digest(config_path):
            raise ValueError('Gradient/heat-flow cache checkpoint or config differs')
        if protocol.get('heat_flow_cohort') != cohort.fingerprint():
            raise ValueError('Heat-flow scoring cohort differs')
        if protocol['same_well_proxy_m'] != 10:
            raise ValueError('Same-well proxy differs')
        if protocol['code'] != expected_code:
            raise ValueError('Gradient/heat-flow inference implementation changed')
        rows = read_csv(destination / 'metrics.csv')
        for key, count in EXTRA_KEYS.values():
            chosen = [r for r in rows if r['benchmark'] == key]
            if {r['case'] for r in chosen} != {'heldout_included','heldout_excluded','available_included','available_excluded'} or len(chosen) != 4:
                raise ValueError(f'Incomplete results for {key}')
            if any(int(r['count']) != count or not math.isfinite(float(r['table_score'])) for r in chosen):
                raise ValueError(f'Invalid results for {key}')
        return rows
    if not args.force:
        try:
            rows = read()
            print('Using cached gradient and heat-flow evaluations.')
            return rows
        except (OSError, ValueError, KeyError) as error:
            print(f'Gradient/heat-flow cache missing or invalid: {error}', flush=True)
    if args.cached_only:
        raise RuntimeError('No valid gradient/heat-flow cache and --cached-only was specified')
    destination.mkdir(parents=True, exist_ok=True)
    if config_path != REFERENCE:
        sys.path.insert(0, str(ROOT))
        import yaml
        from train import load_config
        config = load_config(args.run_dir / 'config.yaml')
        config['data']['target_context_points'] = 32
        config['data']['context_points_per_modality'] = 8
        config.setdefault('inference', {})['context_policy'] = 'target_holdout'
        config['data']['spatial_index']['service_processes'] = 12
        config['data']['spatial_index']['threads_per_process'] = 2
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    command = [sys.executable, '-u', '-m', 'plotting.evaluate_thermal_benchmark_ablations',
               '--run-dir', str(args.run_dir), '--config', str(config_path),
               '--output', str(destination), '--devices', args.devices]
    if args.force:command.append('--force')
    subprocess.run(command, cwd=ROOT, check=True)
    return read()


def render_extra(rows, name):
    key, count = EXTRA_KEYS[name]
    selected = {r['case']: r for r in rows if r['benchmark'] == key}
    label = 'geothermal gradient' if name == 'gradient' else 'heat flow'
    metric = r'MAE ($^{\circ}$C/km)' if name == 'gradient' else r'RMSE (mW/m$^2$)'
    region = 'Colombian' if name == 'gradient' else 'African'
    header = 'geothermal gradients' if name == 'gradient' else 'heat-flow measurements'
    precision = 2 if name == 'gradient' else 1
    lines = [r'\begin{table}[htbp]', r'\centering',
             r'\caption{TE ' + label + ' ' + metric +
             f' under four context settings for {count:,} {region} test observations (lower is better). '+
             r'Same-well information includes temperature, geothermal gradient, heat flow, and thermal conductivity, with the query observation always withheld.}',
             r'\label{tab:' + name.replace('_','-') + r'-ablations}',
             r'\small', r'\renewcommand{\arraystretch}{1.18}', r'\begin{tabular}{lrr}', r'\toprule',
             r'& \multicolumn{2}{c}{Other test-set ' + header + r'} \\', r'\cmidrule(lr){2-3}',
             r'Same-well observations & Withheld & Available \\', r'\midrule']
    for state in ['included','excluded']:
        a=float(selected['heldout_'+state]['table_score']);b=float(selected['available_'+state]['table_score'])
        lines.append(f'{state.title()} & {a:.{precision}f} & {b:.{precision}f} ' + r'\\')
    lines.extend([r'\bottomrule', r'\end{tabular}', r'\end{table}'])
    return '\n'.join(lines)+'\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmarks', nargs='+', choices=['temperature','gradient','heat_flow'], default=['temperature','gradient','heat_flow'])
    p.add_argument('--run-dir', type=Path, default=RUN)
    p.add_argument('--cache-dir', type=Path, default=CACHE)
    p.add_argument('--output', '--combined-output', type=Path, default=OUTPUT,
                   help='Single LaTeX file containing the selected tables.')
    p.add_argument('--devices', default='0,1,2,3,4,5,6,7')
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--force', action='store_true')
    p.add_argument('--cached-only', action='store_true')
    p.add_argument('--no-legacy-cache', action='store_true', help='Do not import earlier exploratory evaluations')
    args = p.parse_args()
    if args.force and args.cached_only:p.error('--force and --cached-only are mutually exclusive')
    if args.batch_size < 1:p.error('--batch-size must be positive')
    args.run_dir = args.run_dir.resolve();args.cache_dir = args.cache_dir.resolve()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tables = {}
    if 'temperature' in args.benchmarks:
        tables['temperature'] = render(results(args))
    if any(name in args.benchmarks for name in EXTRA_KEYS):
        extra = extra_results(args)
        for name in EXTRA_KEYS:
            if name in args.benchmarks:
                tables[name] = render_extra(extra,name)
    args.output.write_text(r'\renewcommand{\thetable}{S\arabic{table}}'+'\n\n'+
                           '\n'.join(tables.values()))
    print(args.output)


if __name__ == '__main__':main()
