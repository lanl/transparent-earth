"""Evaluate a BigBase5 checkpoint with capped or full test queries and train+val context.

Uses the existing figure protocols for US BHT, Colombia gradient, African heat
flux, filtered GEBCO and FORCE. GeoLink is absent from V06; seamount/deep panels are optional.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

from train import load_config
from plotting.analyze_bigbase5_modality_attention import load_predictor
from evaluations.evaluate_bigbase2_benchmarks import atomic_write_yaml, configured_target_context_exclusions, file_fingerprint
from evaluations.evaluate_bath2_paper import BENCHMARKS, benchmark_frame, predict_residuals_and_pit, summarize
from evaluations.evaluate_bigbase4_eight_benchmark_figure import PANELS, make_plot
from spatial_index_service import launch_configured_node_local_service

RUN = Path('runs/bigbase5/v06_4node')
OUTPUT = Path('plots/bigbase5/v06_evaluation_100k')


def gebco(args):
    args.context_splits = ('train', 'val')
    config, predictor = load_predictor(args)
    exclusions = configured_target_context_exclusions(config).get('swot_workshop_bathymetry', [])
    results, arrays = {}, {}
    for benchmark in args.bathymetry_benchmarks:
        frame = benchmark_frame(benchmark, shard_index=args.shard_index, shard_count=args.shard_count,
                                max_gebco_rows=None if args.full_test else 100_000, sample_seed=42)
        results[benchmark] = {}
        for mode in ('pretrain_no_target', 'pretrain_with_target'):
            residuals, pits = predict_residuals_and_pit(predictor, frame, benchmark=benchmark, mode=mode,
                exclusions=exclusions, batch_size=args.batch_size, context_build_batch_size=256,
                context_query_workers=1, chunk_rows=4096)
            results[benchmark][mode] = summarize(residuals, pits)
            arrays[f'{benchmark}__{mode}__residuals'] = residuals
            arrays[f'{benchmark}__{mode}__pits'] = pits
    destination = args.output / bathymetry_shard_directory(args) / f'shard-{args.shard_index}'
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destination.with_suffix('.npz'), **arrays)
    atomic_write_yaml(destination.with_suffix('.yaml'), {
        'schema_version': 2, 'results': results,
        'evaluation': {'checkpoint': file_fingerprint(args.run_dir / 'best.pt'),
                       'config': file_fingerprint(args.config), 'context_splits': ['train', 'val'],
                       'context_policy': config.get('inference', {}).get('context_policy', 'shared_splits'),
                       'gebco_sampling': {'seed': 42, 'evaluated_rows': BENCHMARKS['gebco'][1] if args.full_test else 100_000},
                       'benchmarks': {name: file_fingerprint(BENCHMARKS[name][0]) for name in args.bathymetry_benchmarks}},
    })


def bathymetry_shard_directory(args):
    return 'gebco_shards' if args.bathymetry_benchmarks == ['gebco'] else 'additional_bathymetry_shards'


def aggregate_gebco(paths, destination, devices):
    documents = [yaml.safe_load(path.with_suffix('.yaml').read_text()) for path in paths]
    assert all(d['evaluation'] == documents[0]['evaluation'] for d in documents)
    arrays = []
    for path in paths:
        with np.load(path.with_suffix('.npz')) as archive:
            arrays.append({k: archive[k].copy() for k in archive.files})
    results = {}
    for benchmark in documents[0]['results']:
        expected = documents[0]['evaluation']['gebco_sampling']['evaluated_rows'] if benchmark == 'gebco' else BENCHMARKS[benchmark][1]
        results[benchmark] = {}
        for mode in ('pretrain_no_target', 'pretrain_with_target'):
            key = f'{benchmark}__{mode}'
            # Existing GEBCO caches predate benchmark-prefixed array names.
            if f'{key}__residuals' not in arrays[0]: key = mode
            residuals = np.concatenate([a[f'{key}__residuals'] for a in arrays])
            pits = np.concatenate([a[f'{key}__pits'] for a in arrays])
            assert len(residuals) == len(pits) == expected
            results[benchmark][mode] = summarize(residuals, pits)
    atomic_write_yaml(destination, {
        'schema_version': 2, 'evaluation': documents[0]['evaluation'], 'results': results,
        'execution': {'devices': devices, 'worker_count': len(devices),
                      'partition': 'deterministic_strided_rows', 'aggregation': 'exact_residual_and_pit_arrays'},
    })


def run_gebco_shards(args):
    devices = [d.strip() for d in args.gpu.split(',') if d.strip()]
    destination = args.output / ('bathymetry_metrics.yaml' if args.bathymetry_benchmarks == ['gebco'] else 'additional_bathymetry_metrics.yaml')
    if args.resume and not getattr(args, 'force', False) and destination.exists():
        cached = yaml.safe_load(destination.read_text())
        evaluation = cached.get('evaluation', {})
        if (evaluation.get('checkpoint') == file_fingerprint(args.run_dir / 'best.pt')
                and evaluation.get('config') == file_fingerprint(args.config)
                and evaluation.get('context_splits') == ['train', 'val']
                and evaluation.get('gebco_sampling') == {'seed': 42, 'evaluated_rows': BENCHMARKS['gebco'][1] if args.full_test else 100_000}
                and evaluation.get('benchmarks') == {name: file_fingerprint(BENCHMARKS[name][0]) for name in args.bathymetry_benchmarks}
                and set(cached.get('results', {})) == set(args.bathymetry_benchmarks)):
            print('Reusing completed bathymetry results with matching checkpoint/config/data.', flush=True)
            return
    directory = args.output / bathymetry_shard_directory(args)
    directory.mkdir(exist_ok=True)
    processes, streams = [], []
    try:
        for index, device in enumerate(devices):
            stream = (directory / f'gpu-{index}.log').open('w')
            streams.append(stream)
            processes.append(subprocess.Popen([
                sys.executable, '-u', '-m', 'plotting.evaluate_bigbase5_v06', '--gebco-worker',
                '--run-dir', str(args.run_dir), '--config', str(args.config), '--device', f'cuda:{device}', '--batch-size', str(args.batch_size),
                *(['--full-test'] if args.full_test else []), '--bathymetry-benchmarks', *args.bathymetry_benchmarks, '--output', str(args.output), '--shard-index', str(index), '--shard-count', str(len(devices)),
            ], stdout=stream, stderr=subprocess.STDOUT))
        print(f'Bathymetry {args.bathymetry_benchmarks}: launched {len(devices)} GPU shards on {devices}', flush=True)
        statuses = [p.wait() for p in processes]
        if any(statuses):
            raise RuntimeError(f'Bathymetry worker failure: {statuses}; see {directory}')
        aggregate_gebco([directory / f'shard-{i}' for i in range(len(devices))],
                        destination, devices)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait()
        for stream in streams:
            stream.close()


def plot(args):
    other = yaml.safe_load((args.output / 'other_metrics.yaml').read_text())
    from other_models.heat_flow import cohort
    heat = cohort.metric_document(other, args.output)
    for group in ('benchmarks', 'details'):
        other[group]['vertical_heat_flux'] = heat[group]['vertical_heat_flux']
    other['heat_flow_evaluation'] = heat['evaluation']
    bht = yaml.safe_load((args.output / 'bht_metrics.yaml').read_text())
    other['benchmarks'].update(bht['benchmarks'])
    other['details'].update(bht['details'])
    other['bht_evaluation'] = {k: v for k, v in bht.items() if k not in ('benchmarks', 'details')}
    other['inference_context_policy'] = {
        'name': args.context_policy,
        'target_splits': ['train','val'],
        'other_modality_splits': ['train','val','test'] if args.context_policy=='target_holdout' else ['train','val'],
        'benchmark_specific_target_overrides': 'preserved; Colombia gradient uses its fixed training subset',
        'configured_modality_exclusions': 'preserved',
    }
    path = args.output / 'metrics.yaml'
    atomic_write_yaml(path, other)
    selected = ('bottom_hole_temperature', 'geothermal_gradient_colombia',
                'vertical_heat_flux', 'gebco', 'force_lithology')
    if args.include_seamounts_deeps: selected += ('seamounts', 'deeps')
    panels = tuple(replace(p, title=('1) Bottom-hole Temperature — US test' if p.key == 'bottom_hole_temperature'
                                  else '5) Lithology — FORCE' if p.key == 'force_lithology' and not args.include_seamounts_deeps
                                  else p.title + ' (validation)' if p.key in ('seamounts', 'deeps') else p.title),
                           citation=p.citation + '; different split' if p.key == 'bottom_hole_temperature' else p.citation)
                   for p in PANELS if p.key in selected)
    assert len(panels) == (7 if args.include_seamounts_deeps else 5)
    output = args.plot_output
    bathymetry_path = args.output / 'bathymetry_metrics.yaml'
    if args.include_seamounts_deeps:
        extra = yaml.safe_load((args.output / 'additional_bathymetry_metrics.yaml').read_text())
        # A fresh seven-benchmark run writes all three into this file. Do not
        # mix it with an older standalone GEBCO evaluation.
        if 'gebco' in extra['results']:
            bathymetry_path = args.output / 'additional_bathymetry_metrics.yaml'
        if not bathymetry_path.exists():
            bathymetry_path = args.output / 'additional_bathymetry_metrics.yaml'
        bathy = yaml.safe_load(bathymetry_path.read_text())
        for key in ('checkpoint', 'config', 'context_splits', 'context_policy'):
            assert bathy['evaluation'][key] == extra['evaluation'][key], f'Bathymetry cache mismatch: {key}'
        bathy['results'].update(extra['results'])
        bathy['evaluation']['benchmarks'].update(extra['evaluation']['benchmarks'])
        bathymetry_path = args.output / 'three_bathymetry_metrics.yaml'
        atomic_write_yaml(bathymetry_path, bathy)
    make_plot(path, bathymetry_path, output,
              with_target_output=output.with_name(output.stem + '_with_target_only.png'),
              dpi=220, model_label=f'BigBase5 {args.run_dir.name} — {args.context_policy} ({args.context[0]}+{args.context[1]})', panels=panels,
              with_target_title=None if args.no_figure_title else 'One Model to Rule Them All')
    if args.context_policy == 'target_holdout':
        suffix = '' if tuple(args.context) == (64,16) else f'_context_{args.context[0]}_{args.context[1]}'
        previous = Path(f'plots/bigbase5/{args.run_dir.name.removesuffix("_4node")}_evaluation_100k{suffix}')
        if (previous/'metrics.yaml').exists() and (previous/'bathymetry_metrics.yaml').exists():
            old=yaml.safe_load((previous/'metrics.yaml').read_text())
            old_bathy=yaml.safe_load((previous/'bathymetry_metrics.yaml').read_text())
            new_bathy=yaml.safe_load(bathymetry_path.read_text())
            rows=[]
            for key,metric in [('bottom_hole_temperature','MAE (C)'),('geothermal_gradient_colombia','MAE (C/km)'),
                               ('vertical_heat_flux','RMSE (mW/m2)'),('gebco','P60 absolute error (m)'),
                               ('force_lithology','Accuracy (%)')]:
                before=(old_bathy['results']['gebco']['pretrain_with_target']['p60_absolute_residual_m']
                        if key=='gebco' else old['benchmarks'][key]['pretrain_with_target'])
                after=(new_bathy['results']['gebco']['pretrain_with_target']['p60_absolute_residual_m']
                       if key=='gebco' else other['benchmarks'][key]['pretrain_with_target'])
                rows.append(dict(benchmark=key,metric=metric,previous=before,target_holdout=after,
                                 difference=after-before))
            with (args.output/'context_policy_comparison.csv').open('w') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def plot_model_comparison(args):
    """Compare cached full-context scores, preserving the seven benchmark metrics."""
    import matplotlib.pyplot as plt
    reference = yaml.safe_load((args.compare_dir / 'metrics.yaml').read_text())
    current = yaml.safe_load((args.output / 'metrics.yaml').read_text())
    reference_bathy = yaml.safe_load((args.compare_dir / 'three_bathymetry_metrics.yaml').read_text())
    current_bathy = yaml.safe_load((args.output / 'three_bathymetry_metrics.yaml').read_text())
    assert reference['inference_context_policy'] == current['inference_context_policy']
    for name in ('gebco', 'seamounts', 'deeps'):
        assert reference_bathy['evaluation']['benchmarks'][name]['sha256'] == current_bathy['evaluation']['benchmarks'][name]['sha256']
    before_key=Path(current['evaluation']['checkpoint']['path']).parent.name.split('_')[0]
    before_label=before_key.upper()
    uniform=before_key=='v09'
    before_description='Uniform sampling' if uniform else 'Adaptive sampling off'
    after_description='Adaptive + size weighting' if uniform else 'Adaptive sampling on'
    comparison_title='Effect of adaptive sampling and dataset-size weighting' if uniform else 'Effect of adaptive query sampling'
    mode = 'pretrain_with_target'
    rows = []
    for panel in PANELS:
        if panel.key == 'geolink_lithology':
            continue
        if panel.key in ('gebco', 'seamounts', 'deeps'):
            a, b = [doc['results'][panel.key][mode] for doc in (reference_bathy, current_bathy)]
            v6, v8 = a['p60_absolute_residual_m'], b['p60_absolute_residual_m']
        else:
            v6, v8 = [doc['benchmarks'][panel.key][mode] for doc in (reference, current)]
            entries = [doc['details'][panel.key] for doc in (reference, current)]
            a, b = [entry.get('modes', entry)[mode] for entry in entries]
        assert a['count'] == b['count'], f'Sample count mismatch: {panel.key}'
        rows.append(dict(benchmark=panel.key,metric=panel.metric_label,count=a['count'],v06=v6,**{before_key:v8,f'difference_{before_key}_minus_v06':v8-v6,f'percent_change_v06_relative_to_{before_key}':100*(v6-v8)/v8}))
    for row in rows:
        row['improvement_percent'] = row[f'percent_change_v06_relative_to_{before_key}'] * (1 if row['benchmark']=='force_lithology' else -1)
    rows.sort(key=lambda row: row['improvement_percent'])
    destination = args.comparison_output or args.plot_output.with_name(f'{before_key}_v06_ablation_seven_benchmark_comparison_32_8.png')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.with_suffix('.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    panel_lookup={p.key:p for p in PANELS}
    panels=[panel_lookup[row['benchmark']] for row in rows]
    fig,axes=plt.subplots(3,3,figsize=(15,11))
    for ax,panel,row in zip(axes.flat,panels,rows):
        bars=ax.bar([0,1],[row[before_key],row['v06']],color=['#aeb3b7','#128a79'],width=.58)
        ax.bar_label(bars,fmt='%.2f',padding=4,fontsize=11)
        ax.set_xticks([0,1],[f'Before · {before_label}\n{before_description}',f'After · V06\n{after_description}'])
        ax.set_title(panel.title.split(') ',1)[-1],fontweight='bold',fontsize=12,pad=12)
        ax.set_ylabel(panel.metric_label.split('  ')[0],fontsize=10)
        ax.set_ylim(0,max(row['v06'],row[before_key])*1.35)
        change=row['improvement_percent']
        improves=change>0
        ax.text(.5,.95,f'{change:+.1f}% improvement',transform=ax.transAxes,
                ha='center',va='top',fontsize=11,fontweight='bold',
                color='#087f68' if improves else '#a35235')
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    grid=axes[0,0].get_gridspec()
    for unused in list(axes.flat)[len(rows):]:unused.remove()
    fig.suptitle(comparison_title+': before → after',fontsize=20,fontweight='bold')
    fig.text(.5,.935,f'{before_label} → V06   |   Positive = better, negative = worse   |   Relative to {before_label}   |   32+8 context',ha='center',fontsize=12)
    fig.text(.5,.025,'Target test labels withheld; other-modality test observations available. Seamount scores include training overlap.',ha='center',fontsize=10)
    # Signed-delta summary spans the two remaining cells of the same figure.
    ax=fig.add_subplot(grid[2,1:])
    values=[row['improvement_percent'] for row in rows]
    labels={'force_lithology':'FORCE\nlithology','gebco':'Filtered GEBCO\nbathymetry',
            'geothermal_gradient_colombia':'Geothermal\ngradient','bottom_hole_temperature':'Bottom-hole\ntemperature',
            'deeps':'Ocean\ndeeps','vertical_heat_flux':'Vertical\nheat flux','seamounts':'Seamount\nsummits*'}
    bars=ax.bar(np.arange(len(rows)),values,width=.65,
                color=['#128a79' if value>=0 else '#a35235' for value in values])
    ax.axhline(0,color='#333333',lw=1)
    ax.bar_label(bars,labels=[f'{value:+.1f}%' for value in values],padding=5,fontsize=11,fontweight='bold')
    ax.set_xticks(np.arange(len(rows)),[labels[row['benchmark']] for row in rows],fontsize=10)
    ax.set_ylabel(f'Improvement relative to {before_label} (%)',fontsize=11)
    ax.set_ylim(min(values)-max(5, .20*(max(values)-min(values))),max(values)+5)
    ax.set_title(f'Relative improvement: {before_label} → V06',fontsize=12,fontweight='bold',pad=12)
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    fig.tight_layout(rect=(0,.055,1,.90),h_pad=3,w_pad=3)
    fig.savefig(destination,dpi=220);plt.close(fig)
    lines=[f'# {comparison_title}: {before_label} (before) → V06 (after)','', f'| Benchmark | Count | Before: {before_label} | After: V06 | Improvement relative to {before_label} |','|---|---:|---:|---:|---:|']
    lines += [f"| {r['benchmark']} | {r['count']:,} | {r[before_key]:.4f} | {r['v06']:.4f} | {r['improvement_percent']:+.2f}% |" for r in rows]
    lines += ['', f'Improvement = 100 × ({before_label} − V06) / {before_label} for errors, and 100 × (V06 − {before_label}) / {before_label} for accuracy. Positive always means better. Accuracy changes here are relative percentages, not percentage points. Before/after denotes separate training runs. Seamount scores include training overlap.']
    destination.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print('Wrote model comparison:',destination,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full-test', action='store_true', help='Use every eligible test query, without a sample cap')
    p.add_argument('--output', type=Path)
    p.add_argument('--config', type=Path)
    p.add_argument('--plot-output', type=Path)
    p.add_argument('--compare-dir', type=Path, help='Completed reference evaluation directory for paired model comparison')
    p.add_argument('--comparison-output', type=Path)
    p.add_argument('--context', type=int, nargs=2, default=(64, 16), metavar=('TARGET', 'OTHER'))
    p.add_argument('--run-dir', type=Path, default=RUN)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--devices', '--gpu', dest='gpu', default='0,1,2,3,4,5,6,7')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--gebco-worker', action='store_true')
    p.add_argument('--gebco-dispatch', action='store_true')
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--shard-count', type=int, default=1)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--force', action='store_true', help='Recompute cached benchmark metrics')
    p.add_argument('--plot-only', action='store_true')
    p.add_argument('--include-seamounts-deeps', action='store_true')
    p.add_argument('--bathymetry-only', action='store_true', help='Reuse geothermal/lithology metrics and evaluate selected bathymetry benchmarks only')
    p.add_argument('--bathymetry-benchmarks', nargs='+', choices=tuple(BENCHMARKS), default=['gebco'])
    p.add_argument('--no-figure-title', action='store_true')
    p.add_argument('--context-policy', choices=['shared_splits','target_holdout'], default='shared_splits',
                   help='target_holdout permits test observations of non-target modalities only')
    args = p.parse_args()
    if args.include_seamounts_deeps and args.bathymetry_benchmarks == ['gebco']:
        args.bathymetry_benchmarks = ['gebco', 'seamounts', 'deeps']
    if min(args.context) < 0:
        p.error('Context counts must be nonnegative')
    suffix = '' if tuple(args.context) == (64, 16) else f'_context_{args.context[0]}_{args.context[1]}'
    if args.context_policy=='target_holdout':suffix += '_target_holdout'
    run_version = args.run_dir.name.removesuffix('_4node')
    cohort_label = 'full_test' if args.full_test else '100k'
    args.output = args.output or Path(f'plots/bigbase5/{run_version}_evaluation_{cohort_label}{suffix}')
    args.config = args.config or args.output / 'inference_config.yaml'
    args.plot_output = args.plot_output or Path(f'plots/bigbase5/{args.run_dir.name}_model_comparison_benchmarks_{cohort_label}{suffix}.png')
    if args.include_seamounts_deeps:
        args.plot_output = args.plot_output.with_name(args.plot_output.stem + '_three_bathymetry.png')
    args.output.mkdir(parents=True, exist_ok=True)
    if args.gebco_worker:
        gebco(args)
        return
    if args.gebco_dispatch:
        run_gebco_shards(args)
        return
    if args.bathymetry_only and not args.plot_only:
        config = load_config(args.config)
        specs = (('block', ('train', 'val')), ('block', ('train', 'val', 'test'))) if args.context_policy == 'target_holdout' else (('block', ('train', 'val')),)
        service = launch_configured_node_local_service(config, args.config, local_rank=0, context_specs_override=specs)
        try:
            if service: service.wait_ready(1800)
            run_gebco_shards(args)
        finally:
            if service: service.close()
    elif not args.plot_only:
        config = load_config(args.run_dir / 'config.yaml')
        config['data']['target_context_points'] = args.context[0]
        config['data']['context_points_per_modality'] = args.context[1]
        config['training']['eval_batch_size'] = args.batch_size
        if args.context_policy=='target_holdout':
            config.setdefault('inference', {})['context_policy']='target_holdout'
            config['data']['spatial_index']['service_processes']=12
            config['data']['spatial_index']['threads_per_process']=2
        content = yaml.safe_dump(config, sort_keys=False)
        if not args.config.exists() or args.config.read_text() != content:
            args.config.write_text(content)
        specs=(('block', ('train', 'val')),)
        if args.context_policy=='target_holdout':specs += (('block', ('train','val','test')),)
        service = launch_configured_node_local_service(config, args.config, local_rank=0,
                             context_specs_override=specs)
        try:
            if service is not None:
                status = service.wait_ready(config['data']['spatial_index']['startup_timeout_seconds'])
                print(f'{args.run_dir.name} evaluation context service ready:', status['indexes'], flush=True)
            common = ['--config', str(args.config), '--batch-size', str(args.batch_size),
                      '--context-build-batch-size', '256']
            commands = [
                [sys.executable, '-u', '-m', 'plotting.evaluate_bigbase5_benchmarks',
                 '--run-dir', str(args.run_dir), '--devices', args.gpu, '--context-splits', 'train', 'val',
                 '--output', str(args.output / 'bht_metrics.yaml'), *common],
                [sys.executable, '-u', '-m', 'evaluations.evaluate_bigbase2_benchmarks',
                 '--checkpoint', str(args.run_dir / 'best.pt'), '--protocol', 'configs/bigbase5/v05_benchmark_protocol.yaml',
                 '--devices', args.gpu, '--profile', 'complete', *(['--all-query-rows'] if args.full_test else ['--max-query-rows', '100000']),
                 '--comparison-plot-only', '--benchmarks', 'geothermal_gradient_colombia',
                 'vertical_heat_flux', 'force_lithology', '--output', str(args.output / 'other_metrics.yaml'), *common],
                [sys.executable, '-u', '-m', 'plotting.evaluate_bigbase5_v06', '--gebco-dispatch',
                 '--run-dir', str(args.run_dir), '--config', str(args.config), '--devices', args.gpu, '--batch-size', str(args.batch_size),
                 '--output', str(args.output), *(['--full-test'] if args.full_test else []), '--bathymetry-benchmarks', *args.bathymetry_benchmarks],
            ]
            for index, command in enumerate(commands):
                if index == 1 and args.force:
                    command.append('--force')
                if index == 2 and args.resume and not args.force:
                    command.append('--resume')
                bht_path = args.output / 'bht_metrics.yaml'
                if index == 0 and args.resume and not args.force and bht_path.exists():
                    cached = yaml.safe_load(bht_path.read_text())
                    if (cached['checkpoint'] == file_fingerprint(args.run_dir / 'best.pt')
                            and cached['config'] == file_fingerprint(args.config)
                            and cached['provenance']['context_splits'] == ['train', 'val']):
                        print('Reusing completed BHT results with matching checkpoint/config/context.', flush=True)
                        continue
                print('RUN:', ' '.join(command), flush=True)
                subprocess.run(command, check=True)
        finally:
            if service is not None:
                service.close()
    plot(args)
    if args.compare_dir:
        plot_model_comparison(args)
    print(f'{args.run_dir.name} {cohort_label} evaluation completed successfully.', flush=True)


if __name__ == '__main__':
    main()
