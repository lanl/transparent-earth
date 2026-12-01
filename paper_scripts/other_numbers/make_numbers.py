"""After stage 4, run: uv run python paper_scripts/other_numbers/make_numbers.py

Uses the completed paper evaluations and the original fixed-weight comparison.
Historical weighting values require the retired v09 checkpoint. When it is
absent those fields are null. All other numbers use the standard training runs.
The additional full GEBCO pass uses other test soundings as context.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from other_models.heat_flow import cohort
from evaluations.evaluate_bath2_paper import PAPER_RESULTS
from paper_scripts.benchmark_comparison.make_table import evaluate_if_needed, read_evaluation
from paper_scripts.checkpoint_comparison.make_table import REFERENCE_SCORES, checkpoint_scores
from paper_scripts.other_numbers.stress_comparison import evaluate as stress_comparison
from plotting.all_modality_calibration import digest
from plotting.calibration_figure import RASTER_MODALITIES, REVIEWED_CONTINUOUS
from plotting.force_cv_results import load_force_cv_result
from plotting.geothermal_figure import DEFAULT_OUTPUT as GEOTHERMAL
from plotting.lithology_figure import OUTPUT as LITHOLOGY

PLOTS = ROOT / 'plots'
BIG = PLOTS / 'bigbase5'
MAIN = ROOT / 'runs/bigbase5/v06_4node'
FULL = BIG / 'v06_evaluation_full_test_context_32_8_target_holdout'
# WELL identifiers from the original FORCE competition hidden_test.csv.
PRIVATE = {'15/9-23','16/2-7','16/7-6','17/4-1','25/10-9','31/2-10','31/2-21 S',
           '34/3-2 S','35/11-5','35/9-7'}


def read(path):
    return json.loads(path.read_text())


def reduction(reference, score):
    return 100 * (reference - score) / reference


def verify_figure_checkpoints():
    """Reject figure results from a previous evaluation of another v06 checkpoint."""
    bath = PLOTS / 'bathymetry_figure/v06_32_8_target_holdout_full_test'
    stress_dir = PLOTS / 'stress_figure/v06_32_8_target_holdout'
    sources = {
        'bathymetry': read(bath / 'protocol.json')['checkpoint'],
        'lithology': read(LITHOLOGY / 'protocol.json')['checkpoint'],
        'stress': read(stress_dir / 'protocol.json')['inputs']['checkpoint'],
        'stress metadata': read(BIG / 'v06_stress_metadata_diverse24/cohort_protocol.json')
                                ['inputs']['checkpoint']['sha256'],
        'modality scores': read(PLOTS / 'modality_scores/v06_32_8_full_test/manifest.json')
                               ['inputs']['checkpoint'],
        'temperature ablations': read(BIG / 'v06_geothermal_ablations/table_results.json')
                                     ['identity']['checkpoint'],
        'gradient and heat flow': read(BIG / 'v06_gradient_heat_flow_ablations/protocol.json')['checkpoint'],
    }
    for case in ('test_multimodal', 'multimodal'):
        resources = read(GEOTHERMAL / 'cache' / case / 'manifest.json')['inputs']['resources']
        checkpoint, = [item for item in resources if Path(item['path']).name == 'best.pt']
        sources[f'geothermal {case}'] = checkpoint['sha256']
    expected = digest(MAIN / 'best.pt')
    mismatched = [case for case, fingerprint in sources.items() if fingerprint != expected]
    if mismatched:
        raise ValueError(f'Rerun stage 4 for the current checkpoint: {mismatched}')
    return expected


def benchmarks(r, devices):
    main = read_evaluation(FULL, MAIN)
    cv = load_force_cv_result(cached_only=True)
    ref = REFERENCE_SCORES
    r.update(bht_mae_c=main['bottom_hole_temperature'],
             gradient_mae_c_per_km=main['geothermal_gradient_colombia'],
             heat_flux_rmse_mw_m2=main['vertical_heat_flux'],
             afq_heat_flux_rmse_mw_m2=ref['vertical_heat_flux'], heat_flux_test_count=cohort.count(),
             heat_flux_excluded_count=pd.read_csv(cohort.HERE/'cohort/excluded_matches.csv').source_row.nunique(),
             force_cv_accuracy_pct=cv['accuracy_percent'], force_cv_samples=cv['samples'],
             force_cv_folds=cv['fold_count'], force_test_wells=cv['folds'][0]['well_count'])
    lith_ref = pd.read_csv(ROOT/'paper_scripts/lithology_figure/external_benchmarks.csv')
    r['benchmark_count'] = len(main) + 1
    r['benchmarks_beating_reference'] = (sum(main[k] < value for k,value in ref.items())
                                         + int(cv['accuracy_percent'] > lith_ref.accuracy_percent.max()))
    folds = [main]
    for fold in range(2, cv['fold_count'] + 1):
        folds.append(checkpoint_scores(fold, devices=devices, cached_only=True))
    r['cv_wins_by_benchmark'] = {k:sum(row[k] < value for row in folds) for k,value in ref.items()}
    for name in ('gebco','seamounts','deeps'):
        r[name+'_p60_m'] = main[name]
    r['workshop_models_beaten_all_three'] = sum(
        all(scores[k][2] is not None and main[k] < scores[k][2] for k in ('gebco','seamounts','deeps'))
        for scores in PAPER_RESULTS.values())
    bath = PLOTS/'bathymetry_figure/v06_32_8_target_holdout_full_test'
    metrics = pd.read_csv(bath/'metrics.csv')
    for row in metrics.itertuples():
        if row.model == 'TE single':
            r[f'{row.benchmark}_single_p60_m'] = row.p60_absolute_error_m
        elif row.removed_modalities == 0:
            r[f'{row.benchmark}_test_count'] = row.count
            np.testing.assert_allclose(main[row.benchmark], row.p60_absolute_error_m, atol=.01)
        elif row.removed_modalities in (2,4,8):
            r[f'gebco_remove_{row.removed_modalities}_p60_m'] = row.p60_absolute_error_m
    ranked = pd.read_csv(bath/'attention_ranking.csv').sort_values('rank').modality.head(8)
    r['bathymetry_attention_top_eight'] = ranked.tolist()
    r['top_eight_workshop_count'] = int(ranked.str.startswith('swot_workshop_').sum())
    r['top_eight_other_count'] = len(ranked) - r['top_eight_workshop_count']

    fold1 = cv['folds'][0]['accuracy_percent']
    r['force_fold1_accuracy_pct'] = fold1
    r['force_single_accuracy_pct'] = read(LITHOLOGY/'single_benchmark.json')['accuracy_percent']
    r['force_accuracy_gain_pp'] = fold1 - r['force_single_accuracy_pct']
    rest = [f['accuracy_percent'] for f in cv['folds'][1:]]
    r.update(force_other_fold_min_pct=min(rest), force_other_fold_max_pct=max(rest))
    wells = pd.read_parquet(LITHOLOGY/'predictions.parquet', columns=['well_id','correct'])
    private = wells[wells.well_id.isin(PRIVATE)]
    assert set(private.well_id) == PRIVATE and wells.well_id.notna().all()
    r.update(force_private_accuracy_pct=100*private.correct.mean(),
             force_private_wells=private.well_id.nunique(), force_private_rows=len(private))
    ranks = pd.read_csv(LITHOLOGY/'per_well_metrics.csv').set_index('well_id')['rank']
    r['force_15_9_14_rank'] = int(ranks['15/9-14'])

    interval = pd.read_csv(LITHOLOGY/'15_9_14_top3_1311_2048m.csv')
    r['force_15_9_14_interval_shale_top1_pct'] = 100*interval.top1_label.eq('Shale').mean()
    r['force_15_9_14_interval_mixed_rank2_or_3_pct'] = 100*(
        interval.top2_label.eq('Sandstone/Shale') | interval.top3_label.eq('Sandstone/Shale')).mean()
    logs = pd.read_parquet(LITHOLOGY/'predictions.parquet', columns=['well_id','depth','prediction'])
    section = logs[logs.well_id.eq('16/2-7') & logs.depth.between(2285,2310)]
    r['force_16_2_7_interval_prediction_counts'] = section.prediction.value_counts().to_dict()

    weighting(r, devices)


def weighting(r, devices):
    fixed_run = MAIN.parent/'v09_4node_v06_ablation_uniform_query_sampling'
    if not (fixed_run/'best.pt').is_file():
        for key in ('adaptive_minus_fixed_by_benchmark', 'adaptive_metrics_improved',
                    'adaptive_bht_mae_change_c', 'adaptive_gradient_mae_change_c_per_km',
                    'adaptive_vertical_heat_flux_error_reduction_pct', 'adaptive_gebco_error_reduction_pct'):
            r[key] = None
        return
    policies = []
    for run in (MAIN, fixed_run):
        directory = PLOTS/'weighting_comparison'/run.name
        options = SimpleNamespace(evaluation_dir=directory, run_dir=run, devices=devices,
                                  cached_only=False, force=False, batch_size=16)
        scores = evaluate_if_needed(options, full_test=False)
        other = yaml.safe_load((directory/'other_metrics.yaml').read_text())
        scores['force_lithology'] = other['benchmarks']['force_lithology']['pretrain_with_target']
        policies.append(scores)
    adaptive, fixed = policies
    r['adaptive_minus_fixed_by_benchmark'] = {k:adaptive[k]-v for k,v in fixed.items()}
    r['adaptive_metrics_improved'] = sum(adaptive[k] > v if k == 'force_lithology'
                                         else adaptive[k] < v for k,v in fixed.items())
    r['adaptive_bht_mae_change_c'] = adaptive['bottom_hole_temperature']-fixed['bottom_hole_temperature']
    r['adaptive_gradient_mae_change_c_per_km'] = adaptive['geothermal_gradient_colombia']-fixed['geothermal_gradient_colombia']
    for k in ('vertical_heat_flux','gebco'):
        r[f'adaptive_{k}_error_reduction_pct'] = reduction(fixed[k], adaptive[k])


def geothermal(r):
    g = read(GEOTHERMAL/'figure_data.json')
    ref = {v['method']:v['mae_celsius'] for v in g['external_benchmarks']}
    single = g['us_benchmark_mae']['single']
    r.update(bht_single_mae_c=single, bht_gain_vs_single_pct=reduction(single,r['bht_mae_c']),
             bht_gain_vs_stanford_pct=reduction(ref['Stanford thermal model'],r['bht_mae_c']),
             bht_gain_vs_ice_pct=reduction(ref['In-Context Earth'],r['bht_mae_c']))
    test = g['test_statistics']['multimodal']
    r.update(bht_us_test_count=test['count'], bht_us_pit_ks=test['pit_ks'], bht_us_pit_ks_pct=100*test['pit_ks'])
    for k in ('ice','multimodal'):
        r[f'geysers_{k}_coverage_pct'] = 100*g['region_statistics'][k]['coverage95']
    # "Near 2 km" has no specified bandwidth. Report actual depths for review.
    te = pd.read_parquet(GEOTHERMAL/'cache/multimodal/predictions.parquet').set_index('row_id')
    ice = pd.read_csv(ROOT/'paper_scripts/geothermal_figure/data/in_context_earth_geysers_predictions.csv',
                      float_precision='round_trip').set_index('row_id').loc[te.index]
    np.testing.assert_array_equal(te[['lat','lon','depth_m','observed']], ice[['lat','lon','depth_m','observed']])
    for label, low, high in [('cool',50,100), ('hot',200,250)]:
        band = te[te.observed.between(low,high)]
        closest = band.loc[(band.depth_m-2000).abs().idxmin()]
        r[f'geysers_{label}_observation_nearest_2km'] = {
            'depth_m': float(closest.depth_m), 'temperature_c': float(closest.observed)}
    gained = te.observed.ge(200) & te.observed.between(te.lower95,te.upper95) & ~te.observed.between(ice.lower95,ice.upper95)
    hot = te.loc[gained,['depth_m','observed']].sort_values('depth_m')
    r['geysers_hot_te_covered_ice_missed'] = hot.rename(columns={'observed':'temperature_c'}).to_dict('records')
    bht = pd.read_csv(BIG/'v06_geothermal_ablations/metrics.csv').set_index('case')
    other = pd.read_csv(BIG/'v06_gradient_heat_flow_ablations/metrics.csv')
    wins = bht.mae_c <= REFERENCE_SCORES['bottom_hole_temperature']
    if not other.loc[other.benchmark.eq('vertical_heat_flux'), 'count'].eq(cohort.count()).all():
        raise ValueError('Rerun the heat-flow context ablations on the paper cohort')
    wins_other = other.table_score <= other.benchmark.map(REFERENCE_SCORES)
    r.update(geothermal_settings_per_benchmark=len(bht), geothermal_context_comparisons=len(wins)+len(wins_other),
             geothermal_context_at_or_better=int(wins.sum()+wins_other.sum()),
             bht_exclude_same_well_and_test_mae_c=bht.loc['heldout_10m','mae_c'],
             bht_include_same_well_and_test_mae_c=bht.loc['available_none','mae_c'])
    ks = pd.read_csv(PLOTS/'calibration/v06_32_8_full_test/ks_statistics.csv')
    continuous = ks[ks.pit_method.eq('continuous_nonrandomized')]
    assert set(continuous.modality) <= REVIEWED_CONTINUOUS
    eligible = continuous[~continuous.modality.isin(RASTER_MODALITIES)]
    r['calibration_figure_median_ks'] = eligible.ks_statistic.median()
    r['calibration_all_nonperiodic_except_temperature_median_ks'] = continuous.loc[
        continuous.modality.ne('bht_temperature'),'ks_statistic'].median()
    r['calibration_other_modalities_median_ks'] = eligible.loc[eligible.modality.ne('bht_temperature'),'ks_statistic'].median()


def stress(r):
    data = pd.read_csv(PLOTS/'stress_figure/v06_32_8_target_holdout/predictions.csv')
    fm = data.loc[data.group.eq('Focal mechanism'),'absolute_error_degrees']
    pairs = pd.read_csv(BIG/'v06_stress_metadata_diverse24/paired_results.csv')
    change = pairs.BO_fm_share_percent - pairs.FMS_fm_share_percent
    width = pairs.BO_95_arc_degrees - pairs.FMS_95_arc_degrees
    r.update(stress_fm_count=len(fm), stress_fm_mae_deg=fm.mean(), stress_fm_median_error_deg=fm.median(),
             stress_paired_sites=len(pairs), stress_attention_decreased_count=int((change<0).sum()),
             stress_attention_median_decrease_pp=-change.median(), stress_wider_95_arc_count=int((width>0).sum()),
             stress_median_95_arc_increase_deg=width.median())


def run_cost(folder):
    """GPU-hours over logged wall time per active submission, excluding time in the queue."""
    from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
    ckpt = torch.load(folder/'last.pt', map_location='cpu', mmap=True, weights_only=False)
    elapsed = []
    for f in sorted(folder.glob('events.out.tfevents.*')):
        first = last = None
        for event in LegacyEventFileLoader(str(f)).Load():
            if first is None:
                first = event.wall_time
            if any(v.tag == 'train/objective_loss' or v.tag == 'blocked_full_context/objective_loss'
                   for v in event.summary.value):
                last = event.wall_time
        if last is not None:
            elapsed.append(last-first)
    if not elapsed:
        raise ValueError(f'No training event times in {folder}')
    return sum(elapsed) * ckpt['world_size'] / 3600


def training(r):
    from modality_catalog import load_configured_row_metadata
    from table_cache import configured_table_cache_path, load_table_cache
    from plotting.inference import TENPredictor
    from train import load_config
    from training_parameter_selection import select_trainable_parameters
    path = FULL/'inference_config.yaml'
    cfg = load_config(path)
    meta = load_configured_row_metadata(cfg['model'],cfg['data']['modalities'],config_path=path)
    tables = load_table_cache(configured_table_cache_path(cfg,config_path=path),cfg,meta)
    predictor = TENPredictor(MAIN/'best.pt', config=path, device='cpu', preloaded_tables=tables,
                             row_metadata_resources=meta, spatial_index_backend='in_process_kdtree',
                             diagnostics=False, prebuild_context_trees=False)
    select_trainable_parameters(predictor.model,cfg['training'].get('trainable_parameter_prefixes'))
    r['trainable_parameters'] = sum(p.numel() for p in predictor.model.parameters() if p.requires_grad)
    r['modality_count'] = len(tables)
    r['eval_target_context_points'] = cfg['data']['target_context_points']
    r['eval_other_context_points'] = cfg['data']['context_points_per_modality']
    r['global_batch_size'] = cfg['training']['global_batch_size']
    launch = (ROOT/'configs/bigbase5/v06_2node.slurm').read_text()
    r['gpus_per_node'] = int(re.search(r'^#SBATCH --gres=gpu:.*:(\d+)$',launch,re.M)[1])
    ckpt = torch.load(MAIN/'last.pt', map_location='cpu', mmap=True, weights_only=False)
    r['training_gpu_count'] = ckpt['world_size']
    assert ckpt['world_size'] % r['gpus_per_node'] == 0
    r['training_node_count'] = ckpt['world_size'] // r['gpus_per_node']
    r['main_gpu_hours'] = run_cost(MAIN)
    targets = ROOT/'runs/multimodal_single_target/bigbase5_v06'
    costs = {k:run_cost(targets/f'{k}_bigbase5_v06') for k in ('bathymetry','bht','force_lithology','stress_azi')}
    r['single_target_gpu_hours'] = costs
    r['single_target_models'] = len(costs)
    r['single_target_min_gpu_hours'] = min(costs.values())
    r['single_target_max_gpu_hours'] = max(costs.values())
    r['single_target_median_gpu_hours'] = float(np.median(list(costs.values())))
    r['projected_training_cost_ratio'] = r['modality_count']*r['single_target_median_gpu_hours']/r['main_gpu_hours']
    scores = pd.read_csv(PLOTS/'modality_scores/v06_32_8_full_test/scores.csv', usecols=['status','samples','test_pool'])
    used = scores[scores.status.eq('ok')]
    np.testing.assert_array_equal(used.samples,used.test_pool)
    r['modality_table_full_test'] = True
    r['max_test_rows_per_modality'] = int(used.samples.max())


def collect_numbers(devices):
    os.chdir(ROOT)
    r = {"main_checkpoint_sha256": verify_figure_checkpoints()}
    benchmarks(r, devices)
    geothermal(r)
    stress(r)
    training(r)
    r.update(stress_comparison('cuda:' + devices.split(',')[0]))
    r['single_modality_comparisons_won'] = sum((
        r['gebco_p60_m'] < r['gebco_single_p60_m'], r['bht_mae_c'] < r['bht_single_mae_c'],
        r['force_fold1_accuracy_pct'] > r['force_single_accuracy_pct'], r['stress_main_mae_deg'] < r['stress_single_mae_deg']))
    r['_notes'] = {
        'geysers_hot_te_covered_ice_missed': 'All observations at or above 200 °C inside the TE central 95% interval and outside the ICE interval, with actual depths; the manuscript does not define a near-2-km bandwidth.',
        'bht_gain_vs_single_pct': 'Main v06 versus a separately trained temperature-only model on identical US queries.',
        'geothermal_context_at_or_better': 'Uses unrounded scores against the two published references and the refitted AFQ heat-flow model.',
        'adaptive_minus_fixed_by_benchmark': 'Signed adaptive minus fixed differences on matched capped cohorts; only FORCE is higher-is-better. Negative error reduction means the error increased.',
        'calibration_other_modalities_median_ks': 'Calibration figure selection (continuous, non-raster), excluding temperature. Also report the figure median including temperature and the nonperiodic median including rasters.',
        'main_gpu_hours': 'Estimated active training cost through stopping: checkpoint world size times the sum of logged wall-time intervals across submissions. Excludes queue time and unlogged startup/teardown. Single-target costs use the same convention.',
        'projected_training_cost_ratio': 'Number of modalities times median multi-input single-target GPU-hours, divided by main GPU-hours.',
        'max_test_rows_per_modality': 'Largest evaluated cohort in the full-test modality table. The release applies no 10,000-row cap.',
        'stress_wider_95_arc_count': 'Paired 95% arcs across sites; the single-location inset separately shows a 50% arc.',
    }
    if r['adaptive_metrics_improved'] is None:
        r['_notes']['adaptive_minus_fixed_by_benchmark'] = (
            'Historical weighting results are null because the retired v09 checkpoint is absent.')
    return r


def write_report(path, r):
    manuscript = ROOT/'paper/paper.tex'
    if manuscript.is_file():
        groups = re.findall(r'% numbers: ([\w ,]+)(?:; TODO: update discusssion)?$', manuscript.read_text(), re.M)
        missing = {key for group in groups for key in group.split(', ')} - r.keys()
        if missing:
            raise ValueError(f'Unresolved paper keys: {sorted(missing)}')
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+'\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--devices', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--output', type=Path, default=HERE/'numbers.json')
    args = parser.parse_args()
    os.chdir(ROOT)
    r = collect_numbers(args.devices)
    from paper_scripts.other_numbers.gebco_leave_one_out import OUT, BENCHMARKS
    subprocess.run([sys.executable,'-u','-m','paper_scripts.other_numbers.gebco_leave_one_out',
                        '--devices',args.devices], check=True)
    loo = read(OUT/'metrics.json')
    assert loo['count'] == BENCHMARKS['gebco'][1]
    r['gebco_other_test_soundings_p60_m'] = loo['p60_absolute_residual_m']
    write_report(args.output, r)


if __name__ == '__main__':
    main()
