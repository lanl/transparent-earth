"""Render the paper benchmark table from saved evaluation scores.

Run with uv run python paper_scripts/benchmark_comparison/make_table.py.
Reuse verified evaluation caches, or evaluate the checkpoint when needed.
FORCE uses pooled five-fold held-out predictions. Other scores retain V06.
"""
from pathlib import Path
import argparse
import csv
import math
import hashlib
import json
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from other_models.heat_flow import cohort
from plotting.force_cv_results import DEFAULT_CACHE as FORCE_CV_CACHE, load_force_cv_result
DEFAULT_RUN = ROOT / 'runs/bigbase5/v06_4node'
DEFAULT_EVALUATION = ROOT / 'plots/bigbase5/v06_evaluation_full_test_context_32_8_target_holdout'
OUTPUT = Path(__file__).with_name('benchmark_table.tex')
PRECISION = {
    'bottom_hole_temperature': 1,
    'geothermal_gradient_colombia': 2,
    'vertical_heat_flux': 1,
    'gebco': 0,
    'seamounts': 0,
    'deeps': 0,
    'force_lithology': 0,
}
TEMPLATE = r'''\begin{table*}[t]
\centering
\caption{Transparent Earth benchmark results compared with reference models. The FORCE lithology score pools held-out predictions across five well-based cross-validation folds. The other six Transparent Earth scores use the main checkpoint. Evaluation uses 32 target-modality context observations and up to eight observations from each other modality, with target values at test locations withheld from context. For vertical heat flux, we retrained the reference model using our data split and evaluated both models on the same held-out measurements.}
\label{tab:benchmarks}
\begingroup
\small
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.18}
\begin{tabularx}{\textwidth}{@{}X l r r@{}}
\toprule
Benchmark & Metric & Reference & \shortstack{Transparent\\Earth} \\
\midrule
Bottom-hole temperature & MAE (${}^\circ$C) & 6.4$^{a}$ & \textbf{@@bottom_hole_temperature@@} \\
Geothermal gradient & MAE (${}^\circ$C/km) & 2.68$^{b}$ & \textbf{@@geothermal_gradient_colombia@@} \\
Vertical heat flux & RMSE (mW/m$^2$) & @@afq@@$^{c}$ & \textbf{@@vertical_heat_flux@@} \\
\addlinespace[3pt]
GEBCO bathymetry & P60 error (m) & 79$^{d}$ & \textbf{@@gebco@@} \\
Seamount summits & P60 error (m) & 90$^{d}$ & \textbf{@@seamounts@@} \\
Ocean deeps & P60 error (m) & 208$^{d}$ & \textbf{@@deeps@@} \\
\addlinespace[3pt]
FORCE lithology & Accuracy (\%)  & 72$^{e}$ & \textbf{@@force_lithology@@} \\
\bottomrule
\end{tabularx}
\par\vspace{4pt}
\begin{minipage}{\textwidth}
\footnotesize
\textit{References.} $^{a}$\citet{Aljubran_GE_2024}, $^{b}$\citet{mejia2024predicting}, $^{c}$\citet{al2022geothermal}, $^{d}$\citet{Sandwell_JGRSE_2026}, $^{e}$\citet{Carvalho_MG_2026}.
\end{minipage}
\endgroup
\end{table*}
'''


def render_csv(scores_path: Path, score_column: str = 'v06', force_score=None) -> str:
    with scores_path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    scores = {}
    for row in rows:
        key = row['benchmark']
        if key == 'force_lithology' and force_score is not None:
            continue
        if key not in PRECISION:
            continue
        if key in scores:
            raise ValueError(f'Duplicate benchmark {key}')
        if key == 'vertical_heat_flux' and row.get('heat_flow_cohort') != cohort.fingerprint():
            raise ValueError('Heat-flow CSV score must identify the retained cohort by SHA-256')
        score = float(row[score_column])
        if not math.isfinite(score):
            raise ValueError(f'Nonfinite score for {key}')
        scores[key] = score
    if force_score is not None:
        scores['force_lithology'] = force_score
    return render(scores)


def render(scores: dict[str, float]) -> str:
    missing = PRECISION.keys() - scores.keys()
    if missing:
        raise ValueError(f'Missing benchmarks: {sorted(missing)}')
    result = TEMPLATE.replace('@@afq@@', f'{cohort.reference_rmse():.1f}')
    for key, precision in PRECISION.items():
        if not math.isfinite(scores[key]):
            raise ValueError(f'Nonfinite score for {key}')
        result = result.replace(f'@@{key}@@', f'{scores[key]:.{precision}f}')
    return result


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_yaml(path):
    with path.open() as stream:
        return yaml.safe_load(stream)


def local_path(value):
    path = Path(value)
    if path.is_file():
        return path
    # Evaluation records may have been copied from another checkout.
    for marker in ('/data/', '/modality_catalog/', '/configs/', '/sandro/'):
        if marker in str(path):
            return ROOT / (marker.strip('/') + '/' + str(path).split(marker, 1)[1])
    return ROOT / path


def check_fingerprints(node):
    if isinstance(node, dict):
        if {'path', 'sha256', 'size', 'mtime_ns'} <= node.keys():
            path = local_path(node['path'])
            stat = path.stat()
            if stat.st_size != node['size']:
                raise ValueError(f'Changed input {path}')
            if stat.st_mtime_ns != node['mtime_ns'] and digest(path) != node['sha256']:
                raise ValueError(f'Changed input {path}')
        else:
            for value in node.values():
                check_fingerprints(value)
    elif isinstance(node, list):
        for value in node:
            check_fingerprints(value)


def read_evaluation(evaluation, run_dir, *, full_test=True, refresh_heat=None):
    config_path = evaluation / 'inference_config.yaml'
    config = load_yaml(config_path)
    if (config['data']['target_context_points'] != 32
            or config['data']['context_points_per_modality'] != 8
            or config.get('inference', {}).get('context_policy') != 'target_holdout'):
        raise ValueError('Cache does not use 32+8 target-holdout evaluation')
    checkpoint_hash = digest(run_dir / 'best.pt')
    config_hash = digest(config_path)

    def verify(document, bht=False):
        identity = document if bht else document['evaluation']
        if identity['checkpoint']['sha256'] != checkpoint_hash:
            raise ValueError('Checkpoint differs from cached evaluation')
        if identity['config']['sha256'] != config_hash:
            raise ValueError('Inference config differs from cached evaluation')
        splits = document['provenance']['context_splits'] if bht else identity['context_splits']
        if splits != ['train', 'val']:
            raise ValueError('Target context splits differ from paper protocol')
        # The current checkpoint/config were checked by content above. Validate
        # other recorded input fingerprints without depending on old root paths.
        check_fingerprints({k: v for k, v in identity.items() if k not in ('checkpoint', 'config')})
        return identity

    bht = load_yaml(evaluation / 'bht_metrics.yaml')
    other = load_yaml(evaluation / 'other_metrics.yaml')
    verify(bht, bht=True)
    identity = verify(other)
    expected_limit = None if full_test else 100_000
    if identity['max_query_rows'] != expected_limit:
        raise ValueError('Benchmark cache is sampled rather than full test' if full_test
                         else 'Benchmark cache does not use the 100,000-row cap')
    try:
        heat = cohort.metric_document(other, evaluation)
    except (OSError, KeyError, ValueError):
        if refresh_heat is None:
            raise
        refresh_heat()
        heat = cohort.metric_document(other, evaluation)
    verify(heat)
    scores = {
        'bottom_hole_temperature': float(bht['benchmarks']['bottom_hole_temperature']['pretrain_with_target']),
        'geothermal_gradient_colombia': float(other['benchmarks']['geothermal_gradient_colombia']['pretrain_with_target']),
        'vertical_heat_flux': float(heat['benchmarks']['vertical_heat_flux']['pretrain_with_target']),
    }
    # Prefer original evaluation files over the derived merged bathymetry file.
    filenames = ['bathymetry_metrics.yaml', 'additional_bathymetry_metrics.yaml']
    extra_path = evaluation / filenames[1]
    if extra_path.exists() and 'gebco' in load_yaml(extra_path).get('results', {}):
        filenames = ['additional_bathymetry_metrics.yaml']
    for filename in filenames:
        path = evaluation / filename
        if not path.exists():
            continue
        doc = load_yaml(path)
        verify(doc)
        if doc['evaluation'].get('context_policy') != 'target_holdout':
            raise ValueError('Bathymetry context policy differs')
        if doc['evaluation'].get('gebco_sampling') != {'seed': 42, 'evaluated_rows': 5466518 if full_test else 100_000}:
            raise ValueError('Bathymetry sampling differs')
        for key in ('gebco', 'seamounts', 'deeps'):
            if key in doc['results']:
                scores[key] = float(doc['results'][key]['pretrain_with_target']['p60_absolute_residual_m'])
    # FORCE comes exclusively from the shared cross-validation loader.
    render(dict(scores, force_lithology=0.0))  # Validate the six original-checkpoint scores.
    return scores


def refresh_heat_flow(args, full_test):
    from spatial_index_service import launch_configured_node_local_service
    from train import load_config

    path = args.evaluation_dir / 'inference_config.yaml'
    service = launch_configured_node_local_service(load_config(path), path, local_rank=0,
        context_specs_override=(('block', ('train', 'val')), ('block', ('train', 'val', 'test'))))
    try:
        if service:
            service.wait_ready(1800)
        subprocess.run([sys.executable, '-m', 'evaluations.evaluate_bigbase2_benchmarks',
            '--checkpoint', str(args.run_dir / 'best.pt'), '--config', str(path),
            '--protocol', 'configs/bigbase5/v05_benchmark_protocol.yaml', '--benchmarks', 'vertical_heat_flux',
            '--comparison-plot-only', '--profile', 'complete', '--devices', args.devices,
            '--batch-size', str(args.batch_size), '--output', str(args.evaluation_dir / 'heat_flow_metrics.yaml'),
            *(['--all-query-rows'] if full_test else ['--max-query-rows', '100000'])], cwd=ROOT, check=True)
    finally:
        if service:
            service.close()


def evaluate_if_needed(args, *, full_test=True):
    if not args.force:
        try:
            scores = read_evaluation(args.evaluation_dir, args.run_dir, full_test=full_test,
                                     refresh_heat=None if args.cached_only else lambda: refresh_heat_flow(args, full_test))
            print(f'Using cached benchmarks for {args.run_dir.name}.')
            return scores
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f'Evaluation cache missing or invalid: {error}', flush=True)
    if args.cached_only:
        raise RuntimeError('Valid evaluation cache required by --cached-only')
    command = [sys.executable, '-u', '-m', 'plotting.evaluate_bigbase5_v06',
               '--run-dir', str(args.run_dir), '--output', str(args.evaluation_dir),
               '--context', '32', '8', '--context-policy', 'target_holdout',
               '--include-seamounts-deeps', *(['--full-test'] if full_test else []), '--devices', args.devices,
               '--batch-size', str(args.batch_size), '--no-figure-title', '--resume']
    if args.force:
        command.append('--force')
    print('Running seven-benchmark evaluation from the checkpoint.', flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    return read_evaluation(args.evaluation_dir, args.run_dir, full_test=full_test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--evaluation-dir', type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument('--devices', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--force', action='store_true', help='Recompute original-checkpoint benchmarks; FORCE CV caches are validated separately.')
    parser.add_argument('--cached-only', action='store_true', help='Fail rather than run inference on a cache miss.')
    parser.add_argument('--scores', type=Path, help='Read non-FORCE scores from CSV. The heat-flow row must include the SHA-256 of retained.csv in heat_flow_cohort.')
    parser.add_argument('--score-column', default='v06')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--force-cv-dir', type=Path, default=FORCE_CV_CACHE)
    args = parser.parse_args()
    if args.force and args.cached_only:
        parser.error('--force and --cached-only are mutually exclusive')
    cv = load_force_cv_result(args.force_cv_dir, devices=args.devices,
                              batch_size=args.batch_size, cached_only=args.cached_only)
    if args.scores:
        content = render_csv(args.scores, args.score_column, force_score=cv['accuracy_percent'])
    else:
        args.run_dir = args.run_dir.resolve()
        args.evaluation_dir = args.evaluation_dir.resolve()
        scores = evaluate_if_needed(args)
        scores['force_lithology'] = cv['accuracy_percent']
        content = render(scores)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content)
    args.output.with_suffix('.force_cv.json').write_text(json.dumps(cv, indent=2) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()
