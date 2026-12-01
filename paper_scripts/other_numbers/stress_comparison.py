"""Compare axial MAE on identical full-test rows using recorded query metadata."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import yaml

from inference_runtime import decode_values
from modality_catalog import load_configured_row_metadata
from plotting.all_modality_calibration import digest
from plotting.analyze_bigbase5_modality_attention import build_regular_context
from plotting.inference import TENPredictor
from table_cache import configured_table_cache_path, load_table_cache
from train import load_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'plots/other_numbers'


def evaluate(device):
    cache = ROOT / 'plots/modality_scores/v06_32_8_full_test/cache'
    run = ROOT / 'runs/single_modality/v01/stress_azi'
    result = json.loads((cache / 'stress_azi.json').read_text())
    manifest = json.loads((cache.parent / 'manifest.json').read_text())
    assert result['signature'] == manifest['signature']
    cfg = load_config(run / 'config.yaml')
    cfg['data'].update(target_context_points=32, context_points_per_modality=0)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'stress_single_config.yaml'
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    meta = load_configured_row_metadata(cfg['model'], cfg['data']['modalities'], config_path=path)
    tables = load_table_cache(configured_table_cache_path(cfg, config_path=path), cfg, meta)
    predictor = TENPredictor(run / 'best.pt', config=path, device=device, context_splits=('train','val'),
                             preloaded_tables=tables, row_metadata_resources=meta,
                             prebuild_context_trees=False, spatial_index_backend='in_process_kdtree', diagnostics=False)
    table = predictor._table('stress_azi')
    parts = []
    for chunk in result['chunks']:
        base = cache / 'stress_azi_chunks' / Path(chunk['path']).name
        for ext in ('.npz', '.parquet'):
            assert digest(base.with_suffix(ext)) == chunk['hashes'][ext]
        frame = pd.read_parquet(base.with_suffix('.parquet'))
        ids = frame.row_id.to_numpy()
        for name, array in [('lat', table.lat), ('lon', table.lon), ('depth', table.depth),
                            ('observed_model_units', table.values)]:
            np.testing.assert_array_equal(frame[name], array[ids])
        with np.load(base.with_suffix('.npz')) as archive:
            np.testing.assert_allclose(archive['bin_edges'], np.arange(181))
            frame['main_prediction'] = decode_values(table, archive['probabilities'])
        output = []
        with torch.inference_mode():
            for start in range(0, len(frame), 64):
                context = build_regular_context(predictor, table, frame.iloc[start:start+64], [])
                pmf = predictor._predict_pmf_built_batch(table.name, table, context, True)
                output.extend(decode_values(table, pmf))
        frame['single_prediction'] = output
        parts.append(frame[['row_id','observed_model_units','main_prediction','single_prediction']])
    predictions = pd.concat(parts)
    np.testing.assert_array_equal(np.sort(predictions.row_id), np.sort(table.rows_for_split('test','block')))
    predictions.to_parquet(OUT / 'stress_comparison.parquet', index=False)
    return {f'stress_{model}_mae_deg': float(abs((predictions[f'{model}_prediction']
            - predictions.observed_model_units + 90) % 180 - 90).mean()) for model in ('main','single')}


if __name__ == '__main__':
    import os
    os.chdir(ROOT)
    print(evaluate('cuda:0'))
