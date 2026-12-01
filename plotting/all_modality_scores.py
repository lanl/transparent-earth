"""Cached V06 accuracy, CRPS, and circular CRPS with a supplementary longtable."""
from pathlib import Path
import argparse
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import yaml

from plotting.all_modality_calibration import digest, seed_for, atomic_json

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper_scripts/modality_scores'
DEFAULT_OUTPUT = ROOT / 'plots/modality_scores/v06_32_8_full_test'


def normalized_pmf(p):
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2 or not np.isfinite(p).all() or (p < 0).any() or (p.sum(1) <= 0).any():
        raise ValueError('Invalid predictive probabilities')
    return p / p.sum(1, keepdims=True)


def crps(p, edges, y):
    """Exact CDF integral for uniform bins, including zero-width probability atoms."""
    p = normalized_pmf(p)
    edges = np.asarray(edges, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.diff(edges)
    if len(edges) != p.shape[1] + 1 or not np.isfinite(edges).all() or (w < 0).any() or not np.isfinite(y).all():
        raise ValueError('Invalid edges or observations')
    before = np.cumsum(p, axis=1) - p
    t = np.clip(np.divide(y[:, None] - edges[:-1], w, out=np.zeros_like(p), where=w > 0), 0, 1)
    below = before**2*t + before*p*t**2 + p**2*t**3/3
    survival = 1 - before
    above = survival**2*(1-t) - survival*p*(1-t**2) + p**2*(1-t**3)/3
    score = ((below + above)*w).sum(1)
    score += np.maximum(edges[0]-y, 0) + np.maximum(y-edges[-1], 0)
    return np.maximum(score, 0)


def circular_crps(p, edges, y, period):
    """Exact E d(X,y) - E d(X,X')/2 for uniform circular bins.

    Integrate the triangular shortest-distance function using its first and
    second antiderivatives. Work on a unit-period circle for numerical stability.
    Repeated edges are handled as point masses, as for linear CRPS.
    """
    p = normalized_pmf(p)
    e = np.asarray(edges, dtype=np.float64) / period
    y = np.remainder(np.asarray(y, dtype=np.float64), period) / period
    if period <= 0 or len(e) != p.shape[1]+1 or not np.isfinite(e).all() or not np.isfinite(y).all() or (np.diff(e)<0).any() or not np.isclose(e[0],0) or not np.isclose(e[-1],1):
        raise ValueError('Circular bins must span one full period starting at zero')
    a, b, w = e[:-1], e[1:], np.diff(e)
    def distance(t):
        t = np.abs(t)
        return t - 2*np.maximum(t-.5, 0)
    def first(t):
        return t*np.abs(t)/2 - np.maximum(t-.5,0)**2 + np.maximum(-t-.5,0)**2
    def second(t):
        return np.abs(t)**3/6 - (np.maximum(t-.5,0)**3 + np.maximum(-t-.5,0)**3)/3
    to_y = np.divide(first(b-y[:,None])-first(a-y[:,None]), w,
                     out=distance(a-y[:,None]), where=w>0)
    denominator = w[:,None]*w[None,:]
    integral = second(b[:,None]-a)-second(a[:,None]-a)-second(b[:,None]-b)+second(a[:,None]-b)
    kernel = np.divide(integral, denominator, out=np.zeros_like(integral), where=denominator>0)
    atoms = np.flatnonzero(w==0)
    for i in atoms:
        row = np.divide(first(b-a[i])-first(a-a[i]),w,out=distance(a-a[i]),where=w>0)
        kernel[i,:] = row
        kernel[:,i] = row
    kernel = (kernel+kernel.T)/2
    result = period*((p*to_y).sum(1) - .5*((p@kernel)*p).sum(1))
    if (result < -1e-7*period).any():
        raise ValueError('Negative circular CRPS beyond numerical tolerance')
    return np.maximum(result,0)


def valid_file(path, checksum, stamp=None):
    stat=Path(path).stat()
    return ([stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns]==stamp
            or digest(path)==checksum)


def cached_result(folder, name, signature):
    try:
        result = json.loads((folder/f'{name}.json').read_text())
        if result['signature'] != signature or result['status'] == 'error':
            return None
        if result['status'] == 'ok':
            for chunk in result.get('chunks',[]):
                if chunk['inputs']['signature'] != signature:
                    return None
                for ext,checksum in chunk['hashes'].items():
                    if not valid_file(Path(chunk['path']).with_suffix(ext),checksum,chunk.get('stats',{}).get(ext)):
                        return None
            for suffix in result['hashes']:
                path = folder/f'{name}{suffix}'
                if not path.exists() or not valid_file(path,result['hashes'][suffix],result.get('stats',{}).get(suffix)):
                    return None
        return result
    except (OSError, ValueError, KeyError):
        return None


def full_test_scores(args, predictor, table, frame, observed, case, exclusions, path, signature):
    """Bounded-memory, resumable probability chunks shared by scores and PIT/KS."""
    import torch
    from plotting.analyze_bigbase5_modality_attention import build_regular_context
    from evaluations.evaluate_bigbase4_benchmark_attention import build_context
    from evaluations.continuous_pit import cdf_limits, nonrandomized_ks
    from value_codecs import CategoricalCodec
    categorical=isinstance(table.codec,CategoricalCodec)
    period=getattr(table.spec,'periodic_period',None)
    directory=path.parent/(path.name+'_chunks');directory.mkdir(exist_ok=True)
    chunks=[];scored=[]
    for start in range(0,len(frame),4096):
        stop=min(start+4096,len(frame));dest=directory/f'{start:09d}'
        expected=dict(signature=signature,start=start,stop=stop)
        reuse=False
        try:
            meta=json.loads(dest.with_suffix('.json').read_text())
            reuse=(meta['inputs']==expected and all(valid_file(dest.with_suffix(ext),h,meta.get('stats',{}).get(ext)) for ext,h in meta['hashes'].items()))
        except (OSError,KeyError,ValueError):pass
        if not reuse:
            probabilities=[]
            for bstart in range(start,stop,args.batch_size):
                batch=frame.iloc[bstart:min(bstart+args.batch_size,stop)]
                if case is None:
                    built=build_regular_context(predictor,table,batch,exclusions.get(table.name,[]));metadata=True
                else:
                    built=build_context(predictor,case,batch,context_query_workers=1);metadata=case.use_recorded_context_metadata
                with torch.inference_mode():
                    probabilities.append(predictor._predict_pmf_built_batch(table.name,table,built,metadata))
            pmf=normalized_pmf(np.concatenate(probabilities));truth=np.asarray(observed[start:stop])
            part=frame.iloc[start:stop].copy();part['observed_model_units']=truth
            arrays=dict(probabilities=pmf.astype(np.float32))
            if categorical:
                ids=table.codec.encode(truth)
                part['score']=(pmf.argmax(1)==ids).astype(float)*100
                arrays.update(categories=np.asarray(table.codec.categories,dtype=str),truth_class_ids=ids)
            else:
                edges=np.asarray(table.codec.bin_edges,dtype=float)*table.codec.value_std+table.codec.value_mean
                arrays['bin_edges']=edges
                part['score']=circular_crps(pmf,edges,truth,period) if period else crps(pmf,edges,truth)
                left,right=cdf_limits(pmf,np.remainder(truth,period) if period else truth,table.codec)
                part['cdf_left']=left;part['cdf_right']=right
            np.savez_compressed(dest.with_suffix('.npz'),**arrays)
            part.to_parquet(dest.with_suffix('.parquet'),index=False)
            atomic_json(dest.with_suffix('.json'),dict(inputs=expected,hashes={e:digest(dest.with_suffix(e)) for e in ('.npz','.parquet')},
                stats={e:[dest.with_suffix(e).stat().st_size,dest.with_suffix(e).stat().st_mtime_ns,dest.with_suffix(e).stat().st_ctime_ns] for e in ('.npz','.parquet')}))
        meta=json.loads(dest.with_suffix('.json').read_text())
        chunks.append(dict(path=str(dest),**meta))
        scored.append(pd.read_parquet(dest.with_suffix('.parquet')))
        print(f'{table.name}: {stop}/{len(frame)} (chunk cached)',flush=True)
    complete=pd.concat(scored,ignore_index=True)
    complete.to_parquet(path.with_suffix('.parquet'),index=False)
    result=dict(samples=len(complete),score=float(complete.score.mean()),chunks=chunks,
        hashes={'.parquet':digest(path.with_suffix('.parquet'))},
        stats={'.parquet':[path.with_suffix('.parquet').stat().st_size,path.with_suffix('.parquet').stat().st_mtime_ns,path.with_suffix('.parquet').stat().st_ctime_ns]},full_test=True)
    if not categorical:
        result['ks_statistic']=nonrandomized_ks(complete.cdf_left.to_numpy(),complete.cdf_right.to_numpy())
        result['pit_method']='continuous_nonrandomized' if period is None else 'periodic_fixed_origin'
    return result


def worker(args):
    import torch
    from types import SimpleNamespace
    from plotting.analyze_bigbase5_modality_attention import load_predictor, build_regular_context
    from evaluations.evaluate_bigbase2_benchmarks import configured_target_context_exclusions, BENCHMARK_SPECS
    from evaluations.evaluate_bigbase4_benchmark_attention import build_cases, build_context
    from train import load_config
    from value_codecs import CategoricalCodec
    torch.set_num_threads(2)
    manifest = json.loads((args.output/'manifest.json').read_text())
    signature = manifest['signature']
    names = manifest['modalities'][args.worker::len(args.devices.split(','))]
    pending = [n for n in names if cached_result(args.output/'cache',n,signature) is None]
    if not pending:
        return
    cfg, predictor = load_predictor(SimpleNamespace(config=args.output/'inference_config.yaml',
        run_dir=args.run,device=f'cuda:{args.devices.split(",")[args.worker]}',context_splits=('train','val')))
    assert cfg['inference']['context_policy'] == 'target_holdout'
    exclusions = configured_target_context_exclusions(cfg)
    specs = {s.modality:s for s in BENCHMARK_SPECS}
    for name in pending:
        started = time.monotonic()
        result = dict(modality=name,status='ok',signature=signature,samples=0,test_pool=0)
        path = args.output/'cache'/name
        try:
            table = predictor._table(name)
            categorical = isinstance(table.codec,CategoricalCodec)
            period = getattr(table.spec,'periodic_period',None)
            result.update(kind='categorical' if categorical else 'periodic' if period else 'continuous',
                          metric='Accuracy' if categorical else 'Circular CRPS' if period else 'CRPS',period=period)
            rows = table.rows_for_split('test','block')
            rng = np.random.default_rng(seed_for(name,args.seed))
            case = None
            if name == 'force_lithology' or (not len(rows) and name in specs):
                protocol_path = ROOT/'configs/bigbase5/v05_benchmark_protocol.yaml'
                case = build_cases(predictor,cfg,load_config(protocol_path),protocol_path,
                    maximum_query_rows=sys.maxsize,selected_keys=[specs[name].key])[0]
                result['test_pool'] = len(case.frame)
                frame = case.frame.iloc[rng.choice(len(case.frame),len(case.frame) if args.samples == 0 else min(args.samples,len(case.frame)),replace=False)].copy()
                observed = frame[specs[name].target].to_numpy()
                if name in ('geothermal_gradient','heat_flow'):
                    observed = np.log10(observed.astype(float))
                result['cohort'] = case.protocol_variant
            elif len(rows):
                result['test_pool'] = len(rows)
                chosen = rows[rng.choice(len(rows),len(rows) if args.samples == 0 else min(args.samples,len(rows)),replace=False)]
                assert not np.isin(chosen,table.train_indices).any()
                assert not np.isin(chosen,table.val_indices).any()
                frame = pd.DataFrame(dict(row_id=chosen,lat=table.lat[chosen],lon=table.lon[chosen],depth=table.depth[chosen]))
                observed = table.values[chosen]
                result['cohort'] = 'configured_block_test'
            else:
                result.update(status='no_test_rows',note='No configured test rows or supported external cohort')
                atomic_json(path.with_suffix('.json'),result)
                continue
            if args.samples == 0:
                result.update(full_test_scores(args,predictor,table,frame,observed,case,exclusions,path,signature))
                assert result['samples']==result['test_pool']
                result['elapsed_seconds']=time.monotonic()-started
                atomic_json(path.with_suffix('.json'),result)
                continue
            probabilities = []
            for start in range(0,len(frame),args.batch_size):
                batch = frame.iloc[start:start+args.batch_size]
                if case is None:
                    built = build_regular_context(predictor,table,batch,exclusions.get(name,[]))
                    metadata = True
                else:
                    built = build_context(predictor,case,batch,context_query_workers=1)
                    metadata = case.use_recorded_context_metadata
                with torch.inference_mode():
                    probabilities.append(predictor._predict_pmf_built_batch(name,table,built,metadata))
                if start % (args.batch_size*64) == 0:
                    print(f'{name}: {min(start+args.batch_size,len(frame))}/{len(frame)}',flush=True)
            pmf = normalized_pmf(np.concatenate(probabilities))
            frame['observed_model_units'] = observed
            arrays = dict(probabilities=pmf.astype(np.float32))
            if categorical:
                truth = table.codec.encode(observed)
                scores = (pmf.argmax(1)==truth).astype(float)*100
                arrays.update(categories=np.array(table.codec.categories,dtype=str),truth_class_ids=truth)
            else:
                edges = np.asarray(table.codec.bin_edges,dtype=float)*table.codec.value_std+table.codec.value_mean
                arrays['bin_edges'] = edges
                scores = circular_crps(pmf,edges,observed,period) if period else crps(pmf,edges,observed)
            frame['score'] = scores
            np.savez_compressed(path.with_suffix('.npz'),**arrays)
            frame.to_parquet(path.with_suffix('.parquet'),index=False)
            result.update(samples=len(frame),score=float(scores.mean()),
                elapsed_seconds=time.monotonic()-started,
                hashes={suffix:digest(path.with_suffix(suffix)) for suffix in ('.npz','.parquet')})
        except Exception as exc:
            import traceback
            traceback.print_exc()
            result.update(status='error',note=f'{type(exc).__name__}: {exc}')
        atomic_json(path.with_suffix('.json'),result)
        print(f'[done] {name}: {result.get("score",result.get("note"))}',flush=True)


def tex(text):
    mapping = {'&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_\allowbreak ',
               '{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}',
               '\\':r'\textbackslash{}','°':r'$^\circ$','μ':r'$\mu$','²':r'$^2$','³':r'$^3$'}
    return ''.join(mapping.get(c,c) for c in str(text))


def rescore(args, manifest):
    """Recompute metrics from intact PMF caches, without model inference."""
    for name in manifest['modalities']:
        result=cached_result(args.output/'cache',name,manifest['signature'])
        if result is None or result['status']!='ok':
            raise ValueError(f'Missing or invalid probability cache for {name}; run --stage all first')
        if result.get('full_test'):
            continue  # Chunk scores and CDFs are part of the validated signature.
        path=args.output/'cache'/name
        frame=pd.read_parquet(path.with_suffix('.parquet'))
        with np.load(path.with_suffix('.npz'),allow_pickle=False) as data:
            p=normalized_pmf(data['probabilities'])
            if result['kind']=='categorical':
                scores=(p.argmax(1)==data['truth_class_ids']).astype(float)*100
            else:
                y=frame.observed_model_units.to_numpy(dtype=float)
                scores=(circular_crps(p,data['bin_edges'],y,result['period']) if result['kind']=='periodic'
                        else crps(p,data['bin_edges'],y))
        frame['score']=scores
        frame.to_parquet(path.with_suffix('.parquet'),index=False)
        result['score']=float(scores.mean())
        result['hashes']['.parquet']=digest(path.with_suffix('.parquet'))
        result['scoring_version']=hashlib.sha256((inspect.getsource(crps)+inspect.getsource(circular_crps)).encode()).hexdigest()
        atomic_json(path.with_suffix('.json'),result)


# Reporting corrections only. Keep the training-time modality text/embeddings
# frozen for evaluation of the released checkpoint. The workshop file mapping
# and filtering are documented in Sandwell et al. (2026), Table 2:
# https://doi.org/10.1029/2025JB032798
# Original SWOT_01 NetCDF units (not the x10-packed .img values):
# https://topex.ucsd.edu/pub/archive/grav_SWOT/README_SWOT_01.txt
# Band-pass filtering and downward continuation preserve the input units.
# Sandro low-pass gravity uses mGal, confirmed by the data provider.
REPORTING_UNITS = {
    'titanium_trace_geochemistry': 'ppm (EarthChem label)',
    'sandro_low_pass_gravity_anomaly': 'milligal',
    'swot_workshop_vertical_gravity_gradient': 'eotvos',
    'swot_workshop_band_pass_vertical_gravity_gradient': 'eotvos',
    'swot_workshop_east_vertical_deflection': 'microradian',
    'swot_workshop_north_vertical_deflection': 'microradian',
}


UNITS = {'log10(Q)': r'$\log_{10}(Q)$', 'eotvos':'E', 'microradian':r'$\mu$rad', 'degree Celsius':r'$^\circ$C','degrees clockwise from north':'degrees',
    'base-10 logarithm of degrees Celsius per kilometer':r'$\log_{10}(^\circ\mathrm{C}/\mathrm{km})$',
    'base-10 logarithm of milliwatts per square meter':r'$\log_{10}(\mathrm{mW}/\mathrm{m}^2)$',
    'base-10 logarithm of square meters':r'$\log_{10}(\mathrm{m}^2)$',
    'log10 square meter':r'$\log_{10}(\mathrm{m}^2)$',
    'meter':'m','kilometer':'km','kilometer per second':'km/s','meter per year':'m/yr',
    'gram per cubic centimeter':r'g/cm$^3$','kilograms per cubic decimeter':r'kg/dm$^3$',
    'microsecond per foot':r'$\mu$s/ft','watt per meter-kelvin':'W/(m K)',
    'parts per million by mass':'ppm','weight percent':r'wt.\%','percent by weight':r'wt.\%',
    'grams per 100 grams':'g/100 g','grams per kilogram':'g/kg','mole percent':r'mol\%',
    'million years':'Myr','megapascal':'MPa','kilopascal':'kPa','milligal':'mGal',
    'dimensionless fraction':'fraction','dimensionless quality factor':'dimensionless',
    'API gamma-ray unit':'API','decisiemens per meter':'dS/m',
    'centimoles of charge per kilogram':r'cmol$_c$/kg',
    'cubic centimeters per 100 cubic centimeters':r'cm$^3$/100 cm$^3$'}


def summarize(args, manifest):
    rows=[]
    for name in manifest['modalities']:
        source=ROOT/'modality_catalog/manifests'/f'{name}.yaml'
        catalog=yaml.safe_load(source.read_text())
        path=args.output/'cache'/f'{name}.json'
        result=json.loads(path.read_text()) if path.exists() else {}
        if result.get('signature')!=manifest['signature']:
            result=dict(modality=name,status='pending',samples=0)
        result={k:v for k,v in result.items() if k not in ('signature','hashes')}
        prop=catalog['property']
        result.update(display_name=catalog['display_name'],unit='%' if result.get('kind')=='categorical' else REPORTING_UNITS.get(name,prop['unit']),
                      value_transform=prop.get('value_transform','none'))
        rows.append(result)
    frame=pd.DataFrame(rows)
    tmp=args.output/'scores.csv.tmp';frame.to_csv(tmp,index=False);tmp.replace(args.output/'scores.csv')
    return frame


def render_table(args,manifest,frame):
    from plotting.force_cv_results import DEFAULT_CACHE, load_force_cv_result
    PAPER.mkdir(parents=True,exist_ok=True)
    frame=frame.copy()
    for name,unit in REPORTING_UNITS.items():
        frame.loc[frame.modality.eq(name),'unit']=unit
    if frame.modality.eq('force_lithology').any():
        cv=load_force_cv_result(getattr(args,'force_cv_dir',DEFAULT_CACHE), devices=args.devices,
            batch_size=args.batch_size, cached_only=args.stage=='table')
        row=frame.modality.eq('force_lithology')
        frame.loc[row,['score','samples','status','metric','unit']]=[cv['accuracy_percent'],cv['samples'],'ok','Accuracy','%']
        frame.loc[row,'test_pool']=cv['samples']
        frame.loc[row,'cohort']='five_fold_well_held_out_pooled'
        frame.loc[row,'scoring_version']='force_cv_pooled_accuracy_v1'
        frame.loc[row,'elapsed_seconds']=np.nan
        atomic_json(PAPER/'force_cv_result.json',cv)
    complete=frame.status.eq('ok').all()
    sample_note = (f'Up to {args.samples:,} observations per modality are sampled without replacement with seed {args.seed}.'
                   if args.samples else 'We score the full eligible test cohort for each modality.')
    title='Transparent Earth test performance across all modalities.' if complete else 'Transparent Earth test performance across all modalities (evaluation incomplete).'
    lines=[r'% Requires \usepackage{longtable,booktabs,array}. Input outside a table float.',
        r'\begingroup',r'\small',r'\setlength{\tabcolsep}{4pt}',r'\renewcommand{\arraystretch}{1.15}',
        r'\begin{longtable}{@{}>{\raggedright\arraybackslash}p{0.36\linewidth}>{\raggedright\arraybackslash}p{0.16\linewidth}>{\raggedright\arraybackslash}p{0.19\linewidth}rr@{}}',
        r'\caption{'+title+' '+sample_note+' '+
        'Accuracy is reported in percent with higher values indicating better performance. CRPS and circular CRPS have the indicated target units, with lower values indicating better performance. '+
        'The context contains 32 target-modality observations from training and validation and eight observations per other eligible modality, including observations from its test partition. '+
        'Target test values are withheld. CRPS uses uniform density within each bin and point masses for zero-width bins. Log-transformed targets are scored on their logarithmic scale. '+
        'Circular CRPS uses the configured angular period. FORCE accuracy pools five-fold out-of-fold predictions across 113 wells, with each well excluded from its predicting model\'s training and validation data. For geothermal gradient, we evaluate on the Colombian observations held out for testing. Other rows use configured test partitions, so these samples differ from the application-specific benchmarks. '+
        r'Raw scores are not comparable across different units.}\label{tab:all-modality-scores}\\',
        r'\toprule',r'Modality & Metric & Units & $N$ & Score \\',r'\midrule',r'\endfirsthead',
        r'\multicolumn{5}{l}{\tablename\ \thetable\ (continued)}\\',r'\toprule',
        r'Modality & Metric & Units & $N$ & Score \\',r'\midrule',r'\endhead',
        r'\midrule',r'\multicolumn{5}{r}{Continued on next page}\\',r'\endfoot',r'\bottomrule',r'\endlastfoot']
    for _,row in frame.sort_values('modality').iterrows():
        unit=r'\%' if row.unit=='%' else UNITS.get(row.unit,tex(row.unit))
        score=f'{row.score:.2f}' if row.get('metric')=='Accuracy' and row.status=='ok' else f'{row.score:.4g}' if row.status=='ok' else tex(row.status.replace('_',' '))
        if row.modality=='force_lithology' and row.status=='ok':
            score=f'{row.score:.0f}'  # Match the published FORCE reference precision.
        metric=tex(row.get('metric','')) if pd.notna(row.get('metric')) else ''
        lines.append(r'\texttt{'+tex(row.modality)+'} & '+metric+' & '+unit+f' & {int(row.samples):,} & '+score+r' \\')
    lines += [r'\end{longtable}',r'\endgroup','']
    path=PAPER/'modality_scores.tex';tmp=path.with_suffix('.tex.tmp');tmp.write_text('\n'.join(lines));tmp.replace(path)
    frame.to_csv(PAPER/'modality_scores.csv',index=False)
    print(f'{frame.status.eq("ok").sum()}/{len(frame)} modalities complete; {path}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['all','infer','table'],default='all')
    parser.add_argument('--run',type=Path,default=ROOT/'runs/bigbase5/v06_4node')
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--samples',type=int,default=0,help='0 evaluates the complete test set; positive values are exploratory caps')
    parser.add_argument('--cached-only',action='store_true')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--devices',default='0,1,2,3,4,5,6,7')
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--worker',type=int)
    from plotting.force_cv_results import DEFAULT_CACHE
    parser.add_argument('--force-cv-dir',type=Path,default=DEFAULT_CACHE)
    args=parser.parse_args()
    args.run=args.run.resolve();args.output=args.output.resolve();os.chdir(ROOT)
    if args.samples<0 or args.batch_size<1:parser.error('Samples must be nonnegative and batch size positive')
    if args.worker is not None:return worker(args)
    if args.stage=='table':
        manifest=json.loads((args.output/'manifest.json').read_text())
        args.samples=manifest['inputs']['samples'];args.seed=manifest['inputs']['seed']
        rescore(args,manifest)
        return render_table(args,manifest,summarize(args,manifest))
    from train import load_config
    from spatial_index_service import launch_configured_node_local_service
    cfg=load_config(args.run/'config.yaml')
    cfg['data']['target_context_points']=32;cfg['data']['context_points_per_modality']=8
    cfg.setdefault('inference',{})['context_policy']='target_holdout'
    config_text=yaml.safe_dump(cfg,sort_keys=False)
    resources={}
    def scan(value):
        if isinstance(value,dict):
            for v in value.values():scan(v)
        elif isinstance(value,list):
            for v in value:scan(v)
        elif isinstance(value,str):
            try:
                p=Path(value)
                if p.is_file():
                    st=p.stat();resources[str(p.resolve())]=[st.st_size,st.st_mtime_ns]
            except OSError:pass
    scan(cfg);scan(load_config(ROOT/'configs/bigbase5/v05_benchmark_protocol.yaml'))
    code_files=['model.py','data.py','value_codecs.py','modality_catalog.py','inference_runtime.py',
        'plotting/inference.py','plotting/analyze_bigbase5_modality_attention.py',
        'evaluations/evaluate_bigbase4_benchmark_attention.py','evaluations/evaluate_bigbase2_benchmarks.py',
        'evaluations/continuous_pit.py']
    if cfg["data"].get("always_global_context", False):
        code_files.append("global_context.py")
    inputs=dict(config=config_text,checkpoint=digest(args.run/'best.pt'),resources=resources,
        samples=args.samples,seed=args.seed,batch_size=args.batch_size,
        implementation='\n'.join(inspect.getsource(f) for f in (worker,full_test_scores,normalized_pmf,seed_for,crps,circular_crps)),
        code={f:digest(ROOT/f) for f in code_files})
    signature=hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
    manifest=dict(signature=signature,inputs=inputs,modalities=[m['name'] for m in cfg['data']['modalities']])
    args.output.mkdir(parents=True,exist_ok=True);(args.output/'cache').mkdir(exist_ok=True)
    config_path=args.output/'inference_config.yaml';config_path.write_text(config_text)
    atomic_json(args.output/'manifest.json',manifest)
    pending=[n for n in manifest['modalities'] if cached_result(args.output/'cache',n,signature) is None]
    if pending and args.cached_only:
        raise RuntimeError(f'{len(pending)} modalities have missing or invalid caches')
    processes=[];streams=[];service=None
    try:
        if pending:
            print(f'{len(pending)} modalities require inference',flush=True)
            service=launch_configured_node_local_service(cfg,config_path,local_rank=0,
                context_specs_override=(('block',('train','val')),))
            if service:service.wait_ready(cfg['data']['spatial_index']['startup_timeout_seconds'])
            for i in range(len(args.devices.split(','))):
                stream=(args.output/f'gpu-{i}.log').open('w');streams.append(stream)
                command=[sys.executable,'-u','-m','plotting.all_modality_scores','--worker',str(i),
                    '--run',str(args.run),'--output',str(args.output),'--samples',str(args.samples),
                    '--seed',str(args.seed),'--devices',args.devices,'--batch-size',str(args.batch_size)]
                processes.append(subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT))
            while any(p.poll() is None for p in processes):
                summarize(args,manifest);time.sleep(10)
        frame=summarize(args,manifest)
        if any(p.returncode for p in processes) or not frame.status.eq('ok').all():
            if args.stage=='all':render_table(args,manifest,frame)
            raise RuntimeError('Incomplete evaluation; inspect scores.csv and gpu logs. Rerun to retry failed modalities.')
        if args.stage=='all':
            rescore(args,manifest)
            render_table(args,manifest,summarize(args,manifest))
        print('Evaluation complete',flush=True)
    finally:
        for p in processes:
            if p.poll() is None:p.terminate()
        for p in processes:p.wait()
        for stream in streams:stream.close()
        if service:service.close()


if __name__=='__main__':main()
