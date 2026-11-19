"""Assemble verified measured-log-context predictions for the 20 displayed wells."""
import json
import numpy as np
import pandas as pd

from plotting.plot_force_lithology_test import ROOT, fingerprint


def corrected_frame(output):
    study = ROOT/'plots/force_lithology/v06_well_investigation'
    restored = study/'restored_all_queries'
    original = output/'class_probabilities'
    manifest = json.loads((restored/'summary_manifest.json').read_text())
    assert fingerprint(restored/'paired_predictions.parquet') == manifest['paired_predictions']
    assert fingerprint(original/'probabilities.npz') == manifest['original_cache']
    original_manifest = json.loads((original/'manifest.json').read_text())
    assert fingerprint(original/'predictions_with_probabilities.parquet') == original_manifest['enriched_sha256']
    frame = pd.read_parquet(original/'predictions_with_probabilities.parquet')
    frame = frame.dropna(subset=['well_id']).sort_values('query_id').copy()
    assert len(frame)==97262 and frame.well_id.nunique()==20
    splits = pd.read_csv(study/'local_context_split_audit.csv')
    logs = splits[~splits.modality.eq('force_lithology')]
    focus = ['15/9-14', '15/9-23']
    others = logs[~logs.well_id.isin(focus)]
    assert len(others)==18*4 and others.train.eq(others.nearby_rows).all()
    assert set(logs[logs.test.gt(0)].well_id)==set(focus)
    with np.load(original/'probabilities.npz') as z:
        labels=z['labels']; loc=pd.Index(z['query_id']).get_indexer(frame.query_id)
        assert (loc>=0).all()
        probability=z['probabilities'][loc].copy()
    with np.load(restored/'probabilities.npz') as z:
        np.testing.assert_array_equal(labels,z['labels'])
        loc=pd.Index(frame.query_id).get_indexer(z['query_id']); assert (loc>=0).all()
        assert len(loc)==12167
        assert set(frame.iloc[loc].well_id)==set(focus)
        probability[loc]=z['probabilities']
    paired = pd.read_parquet(restored/'paired_predictions.parquet')
    loc=pd.Index(frame.query_id).get_indexer(paired.index)
    np.testing.assert_array_equal(frame.iloc[loc].observed,paired.observed)
    np.testing.assert_array_equal(labels[probability[loc].argmax(1)],paired.restored_prediction)
    rank=np.argsort(-probability,axis=1,kind='stable'); observed=frame.observed.to_numpy()
    frame['prediction']=labels[rank[:,0]]
    frame['correct']=frame.prediction.eq(frame.observed)
    frame['top3_correct']=(labels[rank[:,:3]]==observed[:,None]).any(1)
    frame['true_probability']=probability[np.arange(len(frame)),pd.Index(labels).get_indexer(observed)]
    for i in range(3):frame[f'top{i+1}_label']=labels[rank[:,i]]
    p=probability.astype(np.float64)
    frame['entropy_normalized']=-np.sum(p*np.log(np.maximum(p,1e-30)),axis=1)/np.log(len(labels))
    cache=output/'measured_log_context';cache.mkdir(exist_ok=True)
    frame.to_parquet(cache/'predictions_with_probabilities.parquet',index=False)
    np.savez_compressed(cache/'probabilities.npz',query_id=frame.query_id.to_numpy(),labels=labels,probabilities=probability)
    protocol=dict(checkpoint=manifest['inputs']['checkpoint'],
        context='32 lithology / 8 per other modality; train+validation context plus local measured logs for each displayed test well; test lithology labels withheld',
        measured_logs=['benchmark_gamma_ray','benchmark_neutron_porosity','benchmark_bulk_density','benchmark_compressional_slowness'],
        samples=len(frame),wells=20,recomputed_queries=12167,reused_queries=len(frame)-12167,
        excluded_unmapped_queries=2738,
        accuracy=float(frame.correct.mean()),top3_accuracy=float(frame.top3_correct.mean()),
        inputs={str(path):fingerprint(path) for path in [original/'manifest.json',original/'probabilities.npz',restored/'summary_manifest.json',restored/'probabilities.npz',study/'local_context_split_audit.csv']},
        predictions_sha256=fingerprint(cache/'predictions_with_probabilities.parquet'),
        probabilities_sha256=fingerprint(cache/'probabilities.npz'))
    (cache/'manifest.json').write_text(json.dumps(protocol,indent=2))
    return frame
