"""Build the supplementary V06 data inventory from prepared Parquets (CPU only)."""
from pathlib import Path
import csv
import hashlib
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from plotting.all_modality_scores import REPORTING_UNITS, UNITS, tex

CONFIG = ROOT/'configs/bigbase5/v06_4node_materialized.yaml'
CACHE = ROOT/'plots/data_inventory/v06'
IDS = {'profile_id':'profiles', 'sounding_id':'soundings', 'bro_id':'soundings',
       'station_id':'stations', 'well_id':'well IDs'}

def coverage(spec):
    path = ROOT/spec['path']
    stamp = [path.stat().st_size, path.stat().st_mtime_ns, spec,
             hashlib.sha256(Path(__file__).read_bytes()).hexdigest()]
    cache = CACHE/(spec['name']+'.json')
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved['input'] == stamp:
            return saved['result']
    file = pq.ParquetFile(path)
    lat, lon, depth, target = [spec[k] for k in ('lat_col','lon_col','depth_col','target_col')]
    groups = (spec.get('group_split') or {}).get('columns', [])
    id_col = next((k for k in IDS if k in file.schema.names), None)
    columns = list(dict.fromkeys([lat,lon,depth,target,*groups]+([id_col] if id_col else [])))
    n = 0
    lo, hi = 90., -90.
    west, east = 360., -360.
    ids = set()
    for batch in file.iter_batches(batch_size=262144, columns=columns):
        f = batch.to_pandas()
        z = f[depth].fillna(spec['depth_fill']) if 'depth_fill' in spec else f[depth]
        valid = f[lat].between(-90,90) & f[lon].between(-180,180) & np.isfinite(z) & f[target].notna()
        if spec['target_kind']=='continuous':
            valid &= np.isfinite(f[target])
        for k in groups:
            valid &= f[k].notna()
        if valid.any():
            x, y = f.loc[valid,lon], f.loc[valid,lat]
            n += int(valid.sum())
            lo,hi = min(lo,float(y.min())),max(hi,float(y.max()))
            west,east = min(west,float(x.min())),max(east,float(x.max()))
            if id_col:
                ids.update(f.loc[valid,id_col].dropna().unique())
    result = dict(n=n, south=lo,north=hi,west=west,east=east,
                  identifiers=f'{len(ids):,} {IDS[id_col]}' if ids else '')
    cache.write_text(json.dumps(dict(input=stamp,result=result)))
    return result

def coordinate_range(low, high, negative, positive):
    def endpoint(value):
        degrees = round(value)
        hemisphere = negative if degrees < 0 else positive if degrees > 0 else ''
        return rf'{abs(degrees)}$^\circ${hemisphere}'

    return endpoint(low) + '--' + endpoint(high)


def main():
    os.chdir(ROOT)
    CACHE.mkdir(parents=True,exist_ok=True)
    specs = yaml.safe_load(CONFIG.read_text())['data']['modalities']
    groups = yaml.safe_load((HERE/'sources.yaml').read_text())
    rows = []
    for m in specs:
        name = m['name']
        d = yaml.safe_load((ROOT/'modality_catalog/manifests'/f'{name}.yaml').read_text())
        matches = [g for g in groups if name in g['names']]
        if len(matches)!=1:
            raise ValueError(f'{name} needs exactly one source group')
        g = matches[0]
        info = coverage(m)
        caption = g.get('labels',{}).get(name,d['display_name'])
        unit = REPORTING_UNITS.get(name,d['property']['unit'])
        categorical = m['target_kind']=='categorical'
        rows.append(dict(modality=name, label=caption, source=g['title'], **info,
                         unit='class' if categorical else unit,
                         kind=g.get('types',{}).get(name,g['kind']),
                         support=d['measurement']['spatial_support'],
                         preparation=g.get('prep',{}).get(name,g['preparation']),
                         modality_processing=' '.join(d['dataset']['preprocessing']),
                         references=' | '.join(g.get('links',{}).values()),
                         parquet=m['path'],
                         documentation=' | '.join(d['dataset']['documentation'])))
    with (HERE/'data_inventory.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    lines=[r'% Requires longtable, booktabs, array, hyperref',
           r'\begingroup\footnotesize\setlength{\tabcolsep}{3pt}',
           r'\begin{longtable}{@{}>{\raggedright\arraybackslash}p{.24\linewidth}r>{\raggedright\arraybackslash}p{.20\linewidth}>{\raggedright\arraybackslash}p{.18\linewidth}>{\raggedright\arraybackslash}p{.17\linewidth}@{}}',
           r'\caption{Data used by TE. Counts give usable records in the configured source tables across splits. Counts exclude target records held in separate benchmark test files. Counts are per modality. For example, one earthquake can supply both a P-axis azimuth and a T-axis azimuth. Coverage gives latitude and longitude bounds rounded to the nearest degree, followed by sampling-unit counts where available.}\label{tab:data-inventory}\\',
           r'\toprule Modality & Records & Coverage & Units & Data type \\ \midrule\endfirsthead',
           r'\toprule Modality & Records & Coverage & Units & Data type \\ \midrule\endhead',
           r'\bottomrule\endfoot']
    def spanning(content):
        return r'\multicolumn{5}{@{}p{.97\linewidth}@{}}{'+content+r'}\\*'
    for g in groups:
        lines.append(r'\addlinespace'+spanning(r'\textbf{'+tex(g['title'])+'}'))
        note=tex(g['preparation']+' '+g.get('note','')).strip()
        for label,url in g.get('links',{}).items():
            # A multicolumn cell reads the URL before hyperref can set catcodes.
            href_url = ''.join('\\' + c if c in '&%#_~' else c for c in url)
            note+=r' \href{'+href_url+'}{'+tex(label)+'}.'
        lines.append(spanning(note))
        for r in rows:
            if r['source']!=g['title']:continue
            latitude = coordinate_range(r['south'], r['north'], 'S', 'N')
            longitude = coordinate_range(r['west'], r['east'], 'W', 'E')
            bounds = latitude + r'\newline ' + longitude
            counts=r['identifiers']
            if counts:bounds+=r'\newline '+tex(counts)
            label=tex(r['label'])
            if r['modality'] in g.get('prep',{}):label+=r'\newline '+tex(r['preparation'])
            lines.append(' & '.join([label,format(r['n'],','),bounds,UNITS.get(r['unit'],tex(r['unit'])),tex(r['kind'])])+r' \\')
    (HERE/'data_inventory.tex').write_text('\n'.join(lines+[r'\end{longtable}\endgroup','']))
    print(f'Wrote {len(rows)} modalities in {len(groups)} source groups')
if __name__=='__main__':main()
