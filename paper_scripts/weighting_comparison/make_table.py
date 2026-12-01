"""Compare the two weighting policies on matching capped benchmark cohorts."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from other_models.heat_flow import cohort
from paper_scripts.benchmark_comparison.make_table import PRECISION, evaluate_if_needed, load_yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--devices', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--cached-only', action='store_true')
    args = parser.parse_args()
    template = Path(__file__).with_name('table.tex.in').read_text()
    template = template.replace('@@afq@@', f'{cohort.reference_rmse():.2f}')
    for label, name in [('fixed', 'v09_4node_v06_ablation_uniform_query_sampling'),
                        ('adaptive', 'v06_4node')]:
        evaluation = ROOT / 'plots/weighting_comparison' / name
        options = SimpleNamespace(run_dir=ROOT / 'runs/bigbase5' / name,
                                  evaluation_dir=evaluation, force=False, **vars(args))
        scores = evaluate_if_needed(options, full_test=False)
        # This panel uses each model's own predictions on the original competition split.
        metrics = load_yaml(evaluation / 'other_metrics.yaml')
        scores['force_lithology'] = metrics['benchmarks']['force_lithology']['pretrain_with_target']
        for key, precision in PRECISION.items():
            template = template.replace(f'@@{label}_{key}@@', f'{scores[key]:.{precision}f}')
    Path(__file__).with_name('weighting_benchmark_table.tex').write_text(template)


if __name__ == '__main__':
    main()
