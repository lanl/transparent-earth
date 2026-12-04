"""Fixed paper scoring cohort. Source row IDs are zero-based in the 182-row holdout."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RETAINED = HERE / 'cohort/retained.csv'
SOURCE = ROOT / 'sandro/data/processed/vertical_heat_flux_NGHF_africa_AB_paper_test.dat'
COLS = ['lat', 'lon', 'depth', 'vertical_heat_flux']


def select(frame):
    """Align predictions from either the complete holdout or the official scoring cohort."""
    expected = pd.read_csv(RETAINED)
    if len(frame) != len(expected):
        if len(frame) != 182:
            raise ValueError(f'Unexpected heat-flow cohort size {len(frame)}')
        frame = frame.iloc[expected.source_row.to_numpy()]
    columns = COLS if 'lat' in frame else ['latitude', 'longitude', 'depth', 'truth']
    np.testing.assert_allclose(frame[columns], expected[COLS], atol=1e-5, rtol=0)
    return frame.reset_index(drop=True)


def count():
    return len(pd.read_csv(RETAINED))


def fingerprint():
    return hashlib.sha256(RETAINED.read_bytes()).hexdigest()


def reference_rmse():
    # Small reproducible AFQ prediction product shipped for offline paper generation.
    frame = select(pd.read_csv(HERE / 'cohort/afq_predictions.csv'))
    residuals = (frame.afq - frame.vertical_heat_flux).to_numpy()
    if not np.isfinite(residuals).all():
        raise ValueError('Expected one finite AFQ prediction for every retained row')
    return float(np.sqrt(np.mean(residuals**2)))


def metric_document(document, directory):
    """Resolve an updated heat-only evaluation alongside a legacy multi-benchmark cache."""
    import yaml
    identity = document['evaluation']
    heat = document
    if identity.get('heat_flow_cohort') != fingerprint():
        path = directory / 'heat_flow_metrics.yaml'
        heat = yaml.safe_load(path.read_text())
        other = heat['evaluation']
        for key in ('checkpoint', 'config', 'protocol'):
            if identity[key]['sha256'] != other[key]['sha256']:
                raise ValueError(f'Heat-flow evaluation {key} differs')
        for key in ('max_query_rows', 'context_splits', 'context_modes'):
            if other[key] != identity[key]:
                raise ValueError(f'Heat-flow evaluation {key} differs')
    if (heat['evaluation'].get('heat_flow_cohort') != fingerprint()
            or heat['details']['vertical_heat_flux']['query_count'] != count()):
        raise ValueError('Incorrect African heat-flow scoring cohort')
    return heat


def build():
    from scipy.spatial import cKDTree
    test = pd.read_csv(SOURCE)
    pool = pd.read_parquet(ROOT / 'data/benchmarks/bigbase2/heat_flow_trainval.parquet')
    def xyz(df):
        a, b = np.deg2rad(df.lat), np.deg2rad(df.lon)
        return 6371000 * np.column_stack([np.cos(a)*np.cos(b), np.cos(a)*np.sin(b), np.sin(a)])
    q, t = xyz(test), xyz(pool)
    candidates = cKDTree(t).query_ball_point(q, 2*6371000*np.sin(10/(2*6371000)))
    matches = []
    for i, indices in enumerate(candidates):
        for j in sorted(indices):
            row = pool.iloc[j]
            value = 10.0**row.log10_heat_flow_mW_m2
            if abs(test.iloc[i].vertical_heat_flux-value) <= .005:
                distance = 2*6371000*np.arcsin(np.linalg.norm(q[i]-t[j])/(2*6371000))
                matches.append(dict(source_row=i, **test.iloc[i].to_dict(), pool_row=j,
                                    pool_lat=row.lat, pool_lon=row.lon, pool_depth=row.depth_m,
                                    pool_heat_flow=value, pool_source=row.source_dataset,
                                    horizontal_distance_m=distance))
    audit = pd.DataFrame(matches)
    retained = test.loc[~test.index.isin(audit.source_row)]
    if (len(test), len(retained), audit.source_row.nunique()) != (182, 122, 60):
        raise ValueError('Heat-flow release inputs differ from the paper cohort')
    retained.to_csv(RETAINED, index_label='source_row')
    audit.to_csv(HERE/'cohort/excluded_matches.csv', index=False)


if __name__ == '__main__':
    build()
