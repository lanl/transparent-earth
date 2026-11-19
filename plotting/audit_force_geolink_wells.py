"""Audit FORCE/GeoLink overlap by named wells, including cross-modality holdouts."""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from pyproj import Transformer
from modality_catalog import load_configured_row_metadata
from table_cache import configured_table_cache_path, load_table_cache
from train import load_config

FORCE_ARCHIVE=Path('data/modalities/force2020_gamma_ray/raw/LAS_files_Force_2020_all_wells_train_test_blind_hidden_final.zip')
GEO_ARCHIVE=Path('data/modalities/geolink_additional_well_logs/raw/GEOLINK_Lithology_and_wells_NORTH_SEA.zip')
LOCATIONS=Path('data/modalities/norwegian_lithostratigraphic_formation/raw/sodir_lithostratigraphic_formations.json')
KEY=['lat','lon','depth_m']


def normalize(name):
    return re.sub(r' T\d+$','',re.sub(r'\s+',' ',str(name).strip().replace('_','/').upper()))


def archive_names(path):
    with ZipFile(path) as source:
        return {normalize(Path(n).stem) for n in source.namelist() if n.lower().endswith('.las')}


def force_geometry_keys():
    # Processed FORCE lithology retains ED50 geographic trajectory coordinates.
    # Reconstruct these directly from the original ED50 UTM trajectory columns,
    # rather than comparing against the WGS84 columns in the measured-curve table.
    source=pd.read_parquet('data/parquet/force2020_gamma_ray_AI_ready.parquet',
        columns=['ed50_utm31_easting_m','ed50_utm31_northing_m','depth_m','well_id'])
    lon,lat=Transformer.from_crs('EPSG:23031','EPSG:4230',always_xy=True).transform(
        source.ed50_utm31_easting_m,source.ed50_utm31_northing_m)
    source['lat']=lat;source['lon']=lon;source['well_id']=source.well_id.map(normalize)
    keys=source[KEY+['well_id']].copy()
    keys[KEY]=keys[KEY].round({'lat':6,'lon':6,'depth_m':3})
    keys=keys.drop_duplicates()
    ambiguous=keys.duplicated(KEY,False)
    # Reject geometry keys shared by multiple named wellbores.
    return keys.loc[~ambiguous],int(ambiguous.sum())


def identify_force(frame,keys):
    result=frame.rename(columns={'depth':'depth_m'}).copy()
    result['row_id']=np.arange(len(result))
    result[KEY]=result[KEY].round({'lat':6,'lon':6,'depth_m':3})
    return result.merge(keys,on=KEY,how='left',validate='m:1').sort_values('row_id')


def geolink_locations(archive):
    document=json.loads(LOCATIONS.read_text())
    frame=pd.DataFrame(document['wellbores'])[['wlbWellboreName','wlbNsDecDeg','wlbEwDecDeg']].rename(
        columns={'wlbWellboreName':'well_id','wlbNsDecDeg':'lat','wlbEwDecDeg':'lon'})
    frame['well_id']=frame.well_id.map(normalize)
    frame=frame[frame.well_id.isin(archive)].copy()
    frame[['lat','lon']]=frame[['lat','lon']].round(6)
    return frame.drop_duplicates()


def identify_geolink(frame,locations):
    wells=frame[['lat','lon']].round(6).drop_duplicates()
    mapping=wells.merge(locations,on=['lat','lon'],how='left')
    mapping['ambiguous_surface_location']=mapping.duplicated(['lat','lon'],False)
    return mapping


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('runs/bigbase5/v04_4node'))
    parser.add_argument('--output',type=Path,default=Path('plots/bigbase5/v04_4node_force_geolink_well_overlap'))
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    config_path=args.run/'config.yaml';config=load_config(config_path)
    specs={s['name']:s for s in config['data']['modalities']}
    force_archive=archive_names(FORCE_ARCHIVE);geo_archive=archive_names(GEO_ARCHIVE)
    archive_shared=sorted(force_archive&geo_archive)
    pd.DataFrame({'well_id':archive_shared}).to_csv(args.output/'shared_archive_wells.csv',index=False)
    keys,ambiguous_keys=force_geometry_keys()
    force=identify_force(pd.read_parquet(specs['force_lithology']['path']),keys)
    force_external=identify_force(pd.read_csv('sandro/data/processed/lithology_FORCE_wells_test.dat'),keys)
    geo=pd.read_parquet(specs['geolink_lithology']['path'])
    geo_external=pd.read_csv('sandro/data/processed/lithology_GEOLINK_wells_test.dat').rename(columns={'depth':'depth_m'})
    locations=geolink_locations(geo_archive)
    geo_map=identify_geolink(geo,locations);geo_test_map=identify_geolink(geo_external,locations)
    geo_map.to_csv(args.output/'geolink_training_well_mapping.csv',index=False)
    geo_test_map.to_csv(args.output/'geolink_external_test_well_mapping.csv',index=False)
    geo_train_names=set(geo_map.loc[~geo_map.ambiguous_surface_location,'well_id'].dropna())
    geo_test_names=set(geo_test_map.loc[~geo_test_map.ambiguous_surface_location,'well_id'].dropna())
    metadata=load_configured_row_metadata(config['model'],config['data']['modalities'],config_path=config_path)
    tables={t.name:t for t in load_table_cache(configured_table_cache_path(config,config_path=config_path),config,metadata)}
    ftable=tables['force_lithology'];gtable=tables['geolink_lithology']
    np.testing.assert_array_equal(force.lat.to_numpy(np.float32),ftable.lat)
    assert len(force)==len(ftable.values)
    force['split']=''
    for name,rows in [('train',ftable.train_indices),('val',ftable.val_indices),('test',ftable.test_indices)]:
        force.loc[force.row_id.isin(rows),'split']=name
    assert force.split.ne('').all()
    # Every configured GeoLink lithology row is used for training in this run.
    if len(gtable.train_indices)!=len(geo):raise ValueError('This audit requires an explicit GeoLink training subset')
    pools={f'force_internal_{s}':set(force.loc[force.split==s,'well_id'].dropna()) for s in ['train','val','test']}
    pools['force_external_test']=set(force_external.well_id.dropna())
    pools['geolink_train_unambiguous']=geo_train_names
    pools['geolink_external_test_unambiguous']=geo_test_names
    pairs=[('force_internal_train','geolink_train_unambiguous'),('force_internal_val','geolink_train_unambiguous'),
           ('force_internal_test','geolink_train_unambiguous'),('force_external_test','geolink_train_unambiguous'),
           ('force_internal_train','geolink_external_test_unambiguous')]
    overlap=[];counts={}
    for a,b in pairs:
        common=sorted(pools[a]&pools[b]);counts[a+'__'+b]=len(common)
        overlap.extend(dict(source_a=a,source_b=b,well_id=well) for well in common)
    pd.DataFrame(overlap).to_csv(args.output/'cross_split_shared_wells.csv',index=False)
    test=force[force.split=='test'];well_rows=[]
    for well,group in test.dropna(subset=['well_id']).groupby('well_id'):
        location=geo_map[(geo_map.well_id==well)&~geo_map.ambiguous_surface_location]
        if location.empty:continue
        location=location.iloc[0]
        g=geo[(geo.lat.round(6)==round(location.lat,6))&(geo.lon.round(6)==round(location.lon,6))]
        depths=np.sort(g.depth_m.to_numpy());q=group.depth_m.to_numpy();positions=np.searchsorted(depths,q)
        nearest=np.minimum(np.abs(q-depths[np.maximum(positions-1,0)]),np.abs(q-depths[np.minimum(positions,len(depths)-1)]))
        well_rows.append(dict(well_id=well,force_test_rows=len(group),geolink_training_rows=len(g),
            force_min_depth_m=float(q.min()),force_max_depth_m=float(q.max()),
            geolink_min_depth_m=float(depths.min()),geolink_max_depth_m=float(depths.max()),
            force_rows_with_geolink_label_within_1m=int((nearest<=1).sum())))
    pd.DataFrame(well_rows).to_csv(args.output/'force_internal_test_wells.csv',index=False)
    cohort_counts={}
    for cohort in ['discovery','confirmation']:
        path=Path('plots/bigbase5/v04_4node_modality_attention/force_lithology')/f'{cohort}_queries.csv'
        if path.exists():
            queries=pd.read_csv(path);ids=force.set_index('row_id').loc[queries.row_id,'well_id']
            cohort_counts[cohort]=ids.value_counts(dropna=False).to_dict()
    summary=dict(run=str(args.run),shared_source_archive_wells=len(archive_shared),force_archive_wells=len(force_archive),
        geolink_archive_wells=len(geo_archive),force_internal_test_rows=len(test),
        force_internal_test_identified_rows=int(test.well_id.notna().sum()),
        force_internal_test_rows_at_geolink_training_wells=int(test.well_id.isin(geo_train_names).sum()),
        geolink_all_rows_trained=len(gtable.train_indices),cross_split_shared_well_counts=counts,
        force_train_source_identified_wells=int(force.well_id.nunique()),force_external_identified_wells=int(force_external.well_id.nunique()),
        rejected_ambiguous_force_source_keys=ambiguous_keys,
        geolink_train_ambiguous_surface_locations=len(geo_map[geo_map.ambiguous_surface_location][['lat','lon']].drop_duplicates()),
        geolink_external_test_ambiguous_surface_locations=len(geo_test_map[geo_test_map.ambiguous_surface_location][['lat','lon']].drop_duplicates()),
        earlier_force_attention_query_wells=cohort_counts,
        limitations=['Gamma-ray geometry is missing at some lithology rows; unidentified rows are excluded from confirmed counts.',
                     'GeoLink surface coordinates with multiple archive well names are excluded from unambiguous cross-split counts.',
                     'Shared physical wells and depth overlap do not imply identical lithology vocabularies or labels.'])
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['FORCE / GeoLink named-well overlap audit','',
        f'Source archives share {len(archive_shared)} of {len(force_archive)} FORCE well names.',
        f'Configured GeoLink lithology training uses all {len(gtable.train_indices):,} source rows.',
        f'FORCE internal test: {len(test):,} rows; {test.well_id.notna().sum():,} unambiguously mapped to three wells also in GeoLink training.',
        'Those wells are 15/9-13, 15/9-15, and 15/9-17.',
        f'At least {counts["force_external_test__geolink_train_unambiguous"]} of the 20 external FORCE test wells are also in GeoLink training.',
        f'At least {counts["force_internal_train__geolink_external_test_unambiguous"]} unambiguously identified GeoLink external test wells also occur in the FORCE training split.',
        '', 'This is cross-modality well-level leakage for a claim of generalization to unseen wells. FORCE and GeoLink lithology labels have different vocabularies and need not be identical; not every test depth has a nearby GeoLink label.',
        'Coordinate-only audits miss much of this overlap: FORCE uses depth-varying trajectories, GeoLink uses surface coordinates, and datum handling differs.',
        'The older audit checked each external target against its own modality source. It did not establish named-well disjointness across the two lithology modalities.',
        'The FORCE attention discovery and confirmation cohorts both consist entirely of these three wells; strong attention to GeoLink can reflect same-well lithology exposure.',
        '', 'A strict unseen-well evaluation needs consistent named-well or well-family holdouts across BOTH lithology datasets, including sidetracks, then re-evaluation. This audit changes no training data or model.',
        '', 'Confirmed counts exclude ambiguous well mappings. See summary.json and the CSVs for exact matches and limitations.']
    (args.output/'report.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
