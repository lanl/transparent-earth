"""One cached inference-and-render workflow for the calibration paper figure."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from plotting.all_modality_calibration import DEFAULT_OUTPUT, PIT_VERSION, digest

ROOT = Path(__file__).resolve().parents[1]
FIGURE = ROOT/'paper_scripts/calibration/calibration_figure.png'
# Reviewed against modality_catalog/manifests: source-based, independent of KS.
# WoSIS horizons and workshop ship soundings are non-raster and remain included.
RASTER_MODALITIES = {
    'ecm1_depth_to_moho',
    'ecm1_dly1',
    'ecm1_dly2',
    'ecm1_dly3',
    'ecm1_hc',
    'ecm1_hcc',
    'ecm1_ice_thickness',
    'ecm1_rho1',
    'ecm1_rho2',
    'ecm1_rho3',
    'ecm1_rhon',
    'ecm1_sediment_rho1',
    'ecm1_sediment_rho2',
    'ecm1_sediment_rho3',
    'ecm1_sediment_t1',
    'ecm1_sediment_t2',
    'ecm1_sediment_t3',
    'ecm1_sediment_thickness',
    'ecm1_sediment_vp1',
    'ecm1_sediment_vp2',
    'ecm1_sediment_vp3',
    'ecm1_sediment_vs1',
    'ecm1_sediment_vs2',
    'ecm1_sediment_vs3',
    'ecm1_tly1',
    'ecm1_tly2',
    'ecm1_tly3',
    'ecm1_total_thickness',
    'ecm1_vp1',
    'ecm1_vp2',
    'ecm1_vp3',
    'ecm1_vpn',
    'ecm1_vs1',
    'ecm1_vs2',
    'ecm1_vs3',
    'ecm1_vsn',
    'ecm1_water_thickness',
    'elevation',
    'gravity_anomaly',
    'sandro_low_pass_gravity_anomaly',
    'sediment_thickness',
    'soil_temperature',
    'swot_workshop_band_pass_gravity',
    'swot_workshop_band_pass_vertical_gravity_gradient',
    'swot_workshop_east_vertical_deflection',
    'swot_workshop_gravity_anomaly',
    'swot_workshop_low_pass_topography',
    'swot_workshop_north_vertical_deflection',
    'swot_workshop_vertical_gravity_gradient',
}
REVIEWED_CONTINUOUS = {
    'ai_agent_permeability',
    'ai_agent_porosity',
    'alumina_geochemistry',
    'amphibole_alumina',
    'amphibole_calcium_oxide',
    'amphibole_magnesium_oxide',
    'amphibole_manganese_oxide',
    'amphibole_potassium_oxide',
    'amphibole_silica',
    'amphibole_sodium_oxide',
    'amphibole_titanium_dioxide',
    'amphibole_total_iron',
    'antimony_geochemistry',
    'arsenic_geochemistry',
    'barium_geochemistry',
    'benchmark_bulk_density',
    'benchmark_compressional_slowness',
    'benchmark_gamma_ray',
    'benchmark_neutron_porosity',
    'beryllium_geochemistry',
    'bht_temperature',
    'bismuth_geochemistry',
    'boron_geochemistry',
    'bro_cpt_pore_pressure_u2',
    'cadmium_geochemistry',
    'calcium_oxide_geochemistry',
    'cerium',
    'cesium_geochemistry',
    'chlorine_geochemistry',
    'chromium',
    'clinopyroxene_alumina',
    'clinopyroxene_calcium_oxide',
    'clinopyroxene_chromium_oxide',
    'clinopyroxene_enstatite',
    'clinopyroxene_ferrosilite',
    'clinopyroxene_magnesium_oxide',
    'clinopyroxene_manganese_oxide',
    'clinopyroxene_nickel_oxide',
    'clinopyroxene_potassium_oxide',
    'clinopyroxene_silica',
    'clinopyroxene_sodium_oxide',
    'clinopyroxene_titanium_dioxide',
    'clinopyroxene_total_iron',
    'clinopyroxene_wollastonite',
    'cobalt',
    'copper',
    'density',
    'dysprosium',
    'ecm1_depth_to_moho',
    'ecm1_dly1',
    'ecm1_dly2',
    'ecm1_dly3',
    'ecm1_hc',
    'ecm1_hcc',
    'ecm1_ice_thickness',
    'ecm1_rho1',
    'ecm1_rho2',
    'ecm1_rho3',
    'ecm1_rhon',
    'ecm1_sediment_rho1',
    'ecm1_sediment_rho2',
    'ecm1_sediment_rho3',
    'ecm1_sediment_t1',
    'ecm1_sediment_t2',
    'ecm1_sediment_t3',
    'ecm1_sediment_thickness',
    'ecm1_sediment_vp1',
    'ecm1_sediment_vp2',
    'ecm1_sediment_vp3',
    'ecm1_sediment_vs1',
    'ecm1_sediment_vs2',
    'ecm1_sediment_vs3',
    'ecm1_tly1',
    'ecm1_tly2',
    'ecm1_tly3',
    'ecm1_total_thickness',
    'ecm1_vp1',
    'ecm1_vp2',
    'ecm1_vp3',
    'ecm1_vpn',
    'ecm1_vs1',
    'ecm1_vs2',
    'ecm1_vs3',
    'ecm1_vsn',
    'ecm1_water_thickness',
    'elevation',
    'erbium_geochemistry',
    'europium',
    'ferric_oxide_geochemistry',
    'ferrous_oxide_geochemistry',
    'fluorine_geochemistry',
    'gadolinium',
    'gallium',
    'geothermal_gradient',
    'germanium_geochemistry',
    'gold_geochemistry',
    'gravity_anomaly',
    'hafnium',
    'heat_flow',
    'holmium_geochemistry',
    'iridium_geochemistry',
    'lanthanum',
    'lead',
    'lithium_geochemistry',
    'lutetium',
    'macrostrat_unit_age',
    'macrostrat_unit_thickness',
    'magnesium_oxide_geochemistry',
    'manganese_oxide_geochemistry',
    'mercury_geochemistry',
    'midas_velocity_east',
    'midas_velocity_north',
    'midas_velocity_up',
    'molybdenum_geochemistry',
    'neodymium',
    'nickel',
    'niobium',
    'osmium_geochemistry',
    'palladium_geochemistry',
    'permeability_h',
    'phosphorus_pentoxide_geochemistry',
    'platinum_geochemistry',
    'porosity',
    'potassium_oxide',
    'praseodymium_geochemistry',
    'rhenium_geochemistry',
    'rubidium_geochemistry',
    'samarium',
    'sandro_low_pass_gravity_anomaly',
    'scandium_geochemistry',
    'sediment_thickness',
    'selenium_geochemistry',
    'silica_geochemistry',
    'silver_geochemistry',
    'sodium_oxide_geochemistry',
    'soil_bulk_density',
    'soil_bulk_density_33kpa',
    'soil_calcium_carbonate',
    'soil_cation_exchange_capacity',
    'soil_clay_fraction',
    'soil_coarse_fragments',
    'soil_coarse_fragments_gravimetric',
    'soil_effective_cation_exchange_capacity',
    'soil_electrical_conductivity',
    'soil_organic_carbon',
    'soil_ph',
    'soil_ph_cacl2',
    'soil_ph_kcl',
    'soil_sand_fraction',
    'soil_silt_fraction',
    'soil_temperature',
    'soil_total_carbon',
    'soil_total_nitrogen',
    'soil_water_retention_1500kpa',
    'soil_water_retention_33kpa',
    'soil_whole_bulk_density',
    'strontium_geochemistry',
    'sulfur_geochemistry',
    'swot_workshop_band_pass_gravity',
    'swot_workshop_band_pass_vertical_gravity_gradient',
    'swot_workshop_bathymetry',
    'swot_workshop_east_vertical_deflection',
    'swot_workshop_gravity_anomaly',
    'swot_workshop_low_pass_topography',
    'swot_workshop_north_vertical_deflection',
    'swot_workshop_vertical_gravity_gradient',
    'tantalum',
    'tellurium_geochemistry',
    'terbium_geochemistry',
    'thallium_geochemistry',
    'thermal_conductivity',
    'thorium_geochemistry',
    'thulium_geochemistry',
    'tin_geochemistry',
    'titanium_dioxide_geochemistry',
    'titanium_trace_geochemistry',
    'total_iron_as_feo_geochemistry',
    'tungsten_geochemistry',
    'uranium',
    'usgs_cpt_sleeve_friction',
    'usgs_cpt_tip_resistance',
    'usseabed_gravel_fraction',
    'usseabed_mud_fraction',
    'usseabed_sand_fraction',
    'vanadium_geochemistry',
    'ytterbium',
    'yttrium',
    'zinc',
    'zirconium',
}

def render_non_raster(frame, output):
    continuous = frame[frame.pit_method.eq('continuous_nonrandomized')].copy()
    sources = pd.DataFrame({'modality': sorted(REVIEWED_CONTINUOUS)})
    sources['source_type'] = sources.modality.map(lambda n: 'raster_or_gridded_product' if n in RASTER_MODALITIES else 'non_raster')
    audit = continuous.merge(sources, on='modality', how='left', validate='1:1')
    if audit.source_type.isna().any():
        raise ValueError('Unclassified continuous modalities; review source classification in calibration_figure.py')
    kept = audit[audit.source_type.eq('non_raster')].copy()
    values = kept.ks_statistic.to_numpy()
    if not len(values):
        raise ValueError('No eligible KS results')
    median = float(np.median(values))
    plt.rcParams.update({'font.size':12, 'axes.spines.top':False, 'axes.spines.right':False})
    fig, ax = plt.subplots(figsize=(8,4.8), layout='constrained')
    upper = max(.5, np.ceil(values.max()/.1)*.1)
    counts, _, _ = ax.hist(values, bins=np.arange(0,upper+.01001,.02), color='#148574',
                          edgecolor='white', linewidth=.7)
    assert int(counts.sum()) == len(values)
    ax.axvline(median, color='#263238', linestyle='--', linewidth=1.7,
               label=f'Median KS = {median:.3f}')
    ax.legend(frameon=False)
    ax.set(title=f'Test-set calibration · {len(values)} continuous modalities\nRaster and gridded products excluded',
           xlabel='KS statistic (lower is better)', ylabel='Number of modalities', xlim=(0,upper))
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_axisbelow(True); ax.grid(axis='y', alpha=.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, facecolor='white')
    fig.savefig(output.with_suffix('.pdf'), facecolor='white')
    plt.close(fig)
    print(f'Wrote {output}; {len(values)} included, {len(audit)-len(values)} raster/gridded excluded; median={median:.6f}')


def cache_valid(args):
    """Check the original inference manifest without loading tables or GPUs."""
    import yaml
    from train import load_config
    manifest_path=args.output/'manifest.json'
    if not manifest_path.exists(): return False
    try:
        manifest=json.loads(manifest_path.read_text()); inputs=manifest['inputs']
        signature=hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
        if signature != manifest['signature']: return False
        if inputs['samples'] != args.samples or inputs['seed'] != args.seed: return False
        if inputs.get('pit_version') != PIT_VERSION: return False
        cfg=load_config(args.run/'config.yaml')
        cfg['data']['target_context_points']=32
        cfg['data']['context_points_per_modality']=8
        cfg.setdefault('inference',{})['context_policy']='target_holdout'
        if yaml.safe_dump(cfg,sort_keys=False) != inputs['config']: return False
        if digest(args.run/'best.pt') != inputs['checkpoint']: return False
        for name, expected in inputs['code'].items():
            if digest(ROOT/name) != expected: return False
        for name, expected in inputs['resources'].items():
            st=Path(name).stat()
            if [st.st_size,st.st_mtime_ns] != expected: return False
        rows=[]
        for modality in cfg['data']['modalities']:
            path=args.output/'cache'/f"{modality['name']}.json"
            row=json.loads(path.read_text())
            if row['signature'] != signature or row['status'] not in ('ok','no_test_rows'): return False
            if row['status']=='ok':
                if digest(path.with_suffix('.parquet')) != row['cache_sha256']: return False
                if not np.isfinite(row['ks_statistic']): return False
            rows.append({k:v for k,v in row.items() if k not in ('signature','category_order','cache_sha256')})
        # Reconstruct the one summary CSV from verified modality caches.
        tmp=args.output/'ks_statistics.csv.tmp'
        pd.DataFrame(rows).sort_values('modality').to_csv(tmp,index=False)
        tmp.replace(args.output/'ks_statistics.csv')
        return True
    except (OSError,ValueError,KeyError,TypeError):
        return False


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['all','infer','plot'],default='all')
    p.add_argument('--run',type=Path,default=ROOT/'runs/bigbase5/v06_4node')
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT,help='Inference cache directory')
    p.add_argument('--samples',type=int,default=0,help='0 uses complete test sets shared with modality_scores')
    p.add_argument('--score-cache',type=Path,default=ROOT/'plots/modality_scores/v06_32_8_full_test')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--devices',default='0,1,2,3,4,5,6,7')
    p.add_argument('--batch-size',type=int,default=16)
    args=p.parse_args()
    if args.samples<0 or args.batch_size<1: p.error('Samples and batch size must be positive')
    args.run=args.run.resolve();args.output=args.output.resolve();os.chdir(ROOT)
    if args.samples == 0:
        # One inference pass supplies both CRPS and nonrandomized PIT/KS.
        command=[sys.executable,'-u',str(ROOT/'paper_scripts/modality_scores/make_table.py'),
            '--stage','infer','--run',str(args.run),'--output',str(args.score_cache),'--samples','0',
            '--seed',str(args.seed),'--devices',args.devices,'--batch-size',str(args.batch_size)]
        if args.stage=='plot':command.append('--cached-only')
        subprocess.run(command,check=True)
        from plotting.all_modality_scores import cached_result
        manifest=json.loads((args.score_cache/'manifest.json').read_text())
        rows=[]
        for name in manifest['modalities']:
            result=cached_result(args.score_cache/'cache',name,manifest['signature'])
            if result is None:raise ValueError(f'Invalid score cache for {name}')
            if result['status']=='ok' and result.get('kind')!='categorical':
                assert result['samples']==result['test_pool']
                rows.append({k:v for k,v in result.items() if k not in ('chunks','hashes','signature')})
        frame=pd.DataFrame(rows)
        destination=ROOT/'plots/calibration/v06_32_8_full_test'
        destination.mkdir(parents=True,exist_ok=True)
        frame.to_csv(destination/'ks_statistics.csv',index=False)
        if args.stage in ('all','plot'):render_non_raster(frame,FIGURE)
        return
    valid=cache_valid(args)
    if valid:
        print('[cache] Verified existing results; skipping inference.',flush=True)
    elif args.stage=='plot':
        raise RuntimeError('Cache is missing or stale; run without --stage plot to compute it.')
    else:
        subprocess.run([sys.executable,'-u','-m','plotting.all_modality_calibration',
            '--run',str(args.run),'--output',str(args.output),'--samples',str(args.samples),
            '--seed',str(args.seed),'--devices',args.devices,'--batch-size',str(args.batch_size)],check=True)
        if not cache_valid(args): raise RuntimeError('Inference cache failed verification')
    if args.stage in ('all','plot'):
        frame=pd.read_csv(args.output/'ks_statistics.csv')
        frame=frame.loc[frame.status.eq('ok') & np.isfinite(frame.ks_statistic)]
        render_non_raster(frame,FIGURE)


if __name__=='__main__': main()
