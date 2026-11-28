#!/usr/bin/env python3
"""Bathymetry megafigure with Transparent Earth data hooks; Python 3.9+, standard library only.

Run: python3 make_bathymetry_figure.py --output bathymetry.svg
Real inputs: python3 make_bathymetry_figure.py --data te2_data.json --output bathymetry.svg
Optional PNG: add --png (requires cairosvg).

The default loader reads the real V06 payload prepared by make_figure.py.
layout_demo_data() retains the original schematic values only as a design reference.
"""
import argparse
import base64
import html
import json
import math
from pathlib import Path
import struct
import zlib

s=[]


def p60_absolute_error(predicted, observed):
    """60th percentile of absolute error, with linear quantile interpolation.

    Use the same evaluation mask, units, and quantile definition for all models.
    Missing/non-finite pairs are omitted. Length mismatches raise an error.
    """
    if len(predicted) != len(observed):
        raise ValueError('Predictions and observations must have equal lengths')
    errors = sorted(abs(float(p)-float(o)) for p,o in zip(predicted,observed)
                    if p is not None and o is not None
                    and math.isfinite(float(p)) and math.isfinite(float(o)))
    if not errors:
        raise ValueError('No finite evaluation pairs')
    position = .60*(len(errors)-1)
    lo, hi = math.floor(position), math.ceil(position)
    return errors[lo]+(errors[hi]-errors[lo])*(position-lo)


def layout_demo_data():
    """AGENT EDIT POINT: replace this demo payload with real Transparent Earth results.

    attention values must use the same units (mean context share per token).
    ablation_p60 contains absolute P60, not changes from the baseline.
    Cumulative ablations remove the first k modalities in ONE fixed ranking.
    maps=None leaves five blank frames. See README for the raster grid schema.
    """
    full_p60 = 79*.85
    return {
        'provenance': 'Layout demo: Transparent Earth scores are illustrative; attention values approximate; maps not supplied.',
        'benchmark_p60': {'gebco': 67.15, 'seamounts': 76.5, 'deeps': 176.8},
        'attention': [
            {'label':'Low-pass topography','value':1.27},
            {'label':'Bathymetry context','value':1.12},
            {'label':'Band-pass gravity','value':.71},
            {'label':'BP gravity gradient','value':.65},
            {'label':'Gravity anomaly','value':.52},
            {'label':'Vertical gravity gradient','value':.45},
            {'label':'SWOT gravity anomaly','value':.41},
            {'label':'Low-pass gravity','value':.34},
            {'label':'Other','value':.04},
        ],
        'ablation_p60': {str(k):full_p60+delta for k,delta in
                          [(1,1.5),(2,28.5),(3,29),(4,45),(5,75)]},
        'map_label':'Bathymetry (m)',
        'maps':None,
    }


def load_te2_data():
    """Load real cached V06 results; never silently substitute illustrative scores."""
    path = Path(__file__).resolve().parents[2]/'plots/bathymetry_figure/v06_32_8/te2_data.json'
    if not path.exists():
        raise FileNotFoundError('Run paper_scripts/bathymetry_figure/make_figure.py first to prepare real predictions')
    return json.loads(path.read_text())


def validate_data(data):
    for key in ['gebco','seamounts','deeps']:
        value=float(data['benchmark_p60'][key])
        if not math.isfinite(value) or value < 0:
            raise ValueError('Benchmark P60 must be finite and nonnegative')
    if not 1 <= len(data['attention']) <= 9:
        raise ValueError('Attention panel supports 1–9 entries; aggregate others if needed')
    values=[float(a['value']) for a in data['attention']]
    if any(not math.isfinite(v) or v < 0 for v in values) or max(values) <= 0:
        raise ValueError('Attention values must be nonnegative, finite, and not all zero')
    for k in range(1,6):
        value=float(data['ablation_p60'][str(k)])
        if not math.isfinite(value) or value < 0:
            raise ValueError('Absolute ablation P60 must be finite and nonnegative')


# Dependency-free raster embedding. Grids use z[row][column], lon[column], lat[row].
# Null/NaN cells are shown in neutral gray; all maps share valid coordinate geometry.
PALETTE=['#183858','#367ba7','#67bec0','#b9dfa1','#f2d88a']
DIFF_PALETTE=['#3567a5','#f7f7f7','#b94a40']


def rgb(color):
    return tuple(int(color[i:i+2],16) for i in (1,3,5))


def color_at(value, limits, diverging=False):
    palette=DIFF_PALETTE if diverging else PALETTE
    if value is None or not math.isfinite(float(value)):
        return (235,239,241)
    lo,hi=limits
    q=max(0,min(1,(float(value)-lo)/(hi-lo)))*(len(palette)-1)
    i=min(int(q),len(palette)-2);f=q-i
    a,b=rgb(palette[i]),rgb(palette[i+1])
    return tuple(round(u+(v-u)*f) for u,v in zip(a,b))


def png_uri(z, limits, diverging=False):
    # Limit raster resolution for portable SVGs; final grids may be much larger.
    height,width=len(z),len(z[0])
    stride=max(1,math.ceil(max(width,height)/1200))
    rows=z[::stride]
    sample=[row[::stride] for row in rows]
    h,w=len(sample),len(sample[0])
    raw=b''.join(b'\x00'+bytes(c for v in row for c in color_at(v,limits,diverging)) for row in sample)
    def chunk(name,content):
        return struct.pack('!I',len(content))+name+content+struct.pack('!I',zlib.crc32(name+content)&0xffffffff)
    payload=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b'')
    return 'data:image/png;base64,'+base64.b64encode(payload).decode('ascii')


def finite_values(z):
    return [float(v) for row in z for v in row if v is not None and math.isfinite(float(v))]


def normalize_grid(grid):
    lon=[float(v) for v in grid['lon']];lat=[float(v) for v in grid['lat']]
    z=[list(row) for row in grid['z']]
    if len(lon)<2 or len(lat)<2 or len(z)!=len(lat) or any(len(r)!=len(lon) for r in z):
        raise ValueError('Map grid must be rectangular with at least 2x2 cells')
    for axis in [lon,lat]:
        if not all(math.isfinite(v) for v in axis):
            raise ValueError('Map coordinates must be finite')
        steps=[b-a for a,b in zip(axis,axis[1:])]
        if not (all(v>0 for v in steps) or all(v<0 for v in steps)):
            raise ValueError('Map coordinates must be monotonic')
        if max(abs(v) for v in steps)-min(abs(v) for v in steps)>max(abs(steps[0])*1e-4,1e-8):
            raise ValueError('Regrid irregular coordinates to a regular grid before plotting')
    if lon[0]>lon[-1]:
        lon.reverse();z=[list(reversed(row)) for row in z]
    # PNG rows run from north to south.
    if lat[0]<lat[-1]:
        lat.reverse();z.reverse()
    return {'lon':lon,'lat':lat,'z':z}


def prepare_maps(maps,removals=(3,5)):
    grids=[normalize_grid(maps[key]) for key in ['full',f'top{removals[0]}',f'top{removals[1]}']]
    full,g3,g5=grids
    for grid in grids[1:]:
        if grid['lon']!=full['lon'] or grid['lat']!=full['lat']:
            raise ValueError('All maps must use exactly the same coordinates; align them before plotting')
    def difference(grid):
        return [[float(a)-float(b) if a is not None and b is not None
                 and math.isfinite(float(a)) and math.isfinite(float(b)) else None
                 for a,b in zip(row,base)] for row,base in zip(grid['z'],full['z'])]
    d3,d5=difference(g3),difference(g5)
    vals=[v for g in grids for v in finite_values(g['z'])]
    if not vals:raise ValueError('Prediction grids have no finite values')
    limits=tuple(maps.get('bathymetry_limits',[min(vals),max(vals)]))
    if limits[0]>=limits[1]:raise ValueError('Bathymetry color limits must be increasing')
    differences=finite_values(d3)+finite_values(d5)
    if not differences:raise ValueError('Difference grids have no finite paired values')
    amplitude=float(maps.get('difference_limit',max(abs(v) for v in differences) or 1))
    if amplitude<=0 or not math.isfinite(amplitude):raise ValueError('Difference limit must be finite and positive')
    dx=abs(full['lon'][-1]-full['lon'][0])+abs(full['lon'][1]-full['lon'][0])
    dy=abs(full['lat'][0]-full['lat'][-1])+abs(full['lat'][1]-full['lat'][0])
    # Equirectangular projection at the region's central latitude.
    # Unwrap longitude first if the region crosses the antimeridian.
    aspect=dx*math.cos(math.radians(sum(full['lat'])/len(full['lat'])))/dy
    if aspect<=0:raise ValueError('Invalid geographic map aspect')
    output=[]
    for z,is_diff in [(full['z'],False),(g3['z'],False),(d3,True),(g5['z'],False),(d5,True)]:
        lim=(-amplitude,amplitude) if is_diff else limits
        output.append({'uri':png_uri(z,lim,is_diff),'limits':lim,'aspect':aspect})
    return output


def draw_map(image,x,y,w,h):
    # Fit without stretching geographic geometry. All five maps are identical size.
    plot_w=min(w,h*image['aspect']);plot_h=plot_w/image['aspect']
    left=x+(w-plot_w)/2;top=y+(h-plot_h)/2
    s.append(f'<image x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" href="{image["uri"]}" preserveAspectRatio="none"/>')
    rect(left,top,plot_w,plot_h,'none','#cad3d8')


def draw_colorbar(x,y,w,h,limits,diverging,label):
    steps=120
    for i in range(steps):
        value=limits[0]+i/(steps-1)*(limits[1]-limits[0])
        c='#'+''.join(f'{v:02x}' for v in color_at(value,limits,diverging))
        rect(x+i*w/steps,y,w/steps+.2,h,c)
    ticks=[limits[0],0,limits[1]] if diverging else [limits[0],sum(limits)/2,limits[1]]
    for value in ticks:
        px=x+(value-limits[0])/(limits[1]-limits[0])*w
        text(px,y+h+21,f'{value:.0f}',15,anchor='middle')
    text(x+w/2,y+h+47,label,18,anchor='middle')


ink='#22313a';green='#087f6c';gray='#b9c3c8';orange='#bc6637';blue='#4679a5';muted='#6c7980'
def text(x,y,t,size=18,c=ink,bold=False,anchor='start'):
 s.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{600 if bold else 400}" text-anchor="{anchor}">{html.escape(t)}</text>')
def line(x,y,X,Y,c='#e1e6e9',w=1,dash=''):
 s.append(f'<line x1="{x}" y1="{y}" x2="{X}" y2="{Y}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"/>')
def rect(x,y,w,h,c,stroke='none',dash=''):
 s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" stroke="{stroke}" stroke-width="1.5" stroke-dasharray="{dash}"/>')
def circle(x,y,r,c,fill):s.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{c}" stroke-width="2"/>')
def path(pts,c=green,w=2,dash=''):
 s.append('<path d="M '+' L '.join(f'{x:.2f},{y:.2f}' for x,y in pts)+f'" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}" fill="none"/>')


def build_figure(data):
    global s
    s=[]
    validate_data(data)
    metric_keys={'a':'gebco','b':'seamounts','c':'deeps'}
    s.append('<svg xmlns="http://www.w3.org/2000/svg" width="1800" height="1190" viewBox="0 0 1800 1190"><rect width="1800" height="1190" fill="white"/><g font-family="Arial,Helvetica,sans-serif">')
    s.append('<desc>'+html.escape(data.get('provenance','Transparent Earth bathymetry figure'))+'</desc><g transform="translate(0,-30)">')
    # Actual baselines from Table 4: no +GEBCO training rows.
    models=['UON_DNN','NRL_CNN','DTU_DKL','DTU_DNN','SIO_DNN']
    sets=[('a','GEBCO test set',[84,79,84,84,83],100),('b','Seamount summits',[90,92,118,120,114],140),('c','Deeps',[210,219,208,238,271],300)]
    for x,(letter,title,vals,mx) in zip([35,365,695],sets):
     text(x,81,letter,26,bold=True);text(x+31,81,title,22,bold=True)
     bx=x+113;bw=168
     # Sort independently from largest error to smallest; Transparent Earth is illustrative.
     entries=list(zip(models,vals))+[('Transparent Earth',float(data['benchmark_p60'][metric_keys[letter]]))]
     mx=max(mx,math.ceil(max(v for _,v in entries)/10)*10)
     entries.sort(key=lambda item:item[1],reverse=True)
     for i,(model,val) in enumerate(entries):
      yy=126+i*34;te2=model=='Transparent Earth';c=green if te2 else gray
      text(x,yy+6,model,18 if te2 else 16,green if te2 else ink,te2)
      line(bx,yy,bx+val/mx*bw,yy,c,14)
      text(bx+val/mx*bw+8,yy+6,str(math.floor(val+0.5)),16,green if te2 else ink,te2)
     line(bx,321,bx+bw,321,ink)
     for v in [0,mx/2,mx]:
      xx=bx+v/mx*bw;line(xx,321,xx,327,ink);text(xx,348,f'{v:g}',15,anchor='middle')
     text(bx+bw/2,375,'P60 absolute error (m) ↓',16,anchor='middle')
    # Modality rank: approximate visual transcription, flagged explicitly.
    x=1055
    text(x,81,'d',26,bold=True);text(x+31,81,'Attention allocation',22,bold=True)
    ranking=sorted(data['attention'], key=lambda item:item['value'], reverse=True)
    names=[f"{i+1}  {item['label']}" for i,item in enumerate(ranking)]
    att=[float(item['value']) for item in ranking]
    attention_max=max(att)*1.025
    for i,(name,v) in enumerate(zip(names,att)):
     yy=119+i*25;c=orange if i in [3,4] else green
     text(x,yy+5,name,14,c if i in [3,4] else ink)
     line(x+196,yy,x+196+v/attention_max*117,yy,c,12)
    line(x+196,345,x+313,345,ink)
    for v in [0,attention_max/2,attention_max]:text(x+196+v/attention_max*117,365,f'{v:.2g}',14,anchor='middle')
    text(x+254,388,data.get('attention_units','Context share / token'),15,anchor='middle')
    # Absolute P60 under cumulative removal. Illustrative values pending experiment.
    ablation=sorted((int(k),float(value)) for k,value in data['ablation_p60'].items())
    removals=data.get('map_removals',[3,5])
    ablation_max=max(160,math.ceil(max(v for _,v in ablation)/50)*50)
    x=1435;y=122;w=310;h=220
    text(x,81,'e',26,bold=True);text(x+31,81,'Cumulative ablation',22,bold=True)
    xx=lambda k:x+(k-ablation[0][0])/(ablation[-1][0]-ablation[0][0])*w
    yy=lambda v:y+h-v/ablation_max*h
    for v in range(0,ablation_max+1,50):
     line(x,yy(v),x+w,yy(v));text(x-10,yy(v)+5,str(v),14,anchor='end')
    for k in removals:line(xx(k),y,xx(k),y+h,orange,1,'4 4')
    path([(xx(k),yy(v)) for k,v in ablation],green,3)
    for k,v in ablation:circle(xx(k),yy(v),4,green,green)
    line(x,y+h,x+w,y+h,ink)
    for k,_ in ablation:text(xx(k),365,str(k),14,orange if k in removals else ink,anchor='middle')
    text(x+w/2,388,'Top-ranked modalities removed',15,anchor='middle')
    s.append('</g>')
    s.append(f'<text x="1396" y="202" transform="rotate(-90 1396 202)" font-size="16" fill="{ink}" text-anchor="middle">P60 (m)</text>')
    # Five matching portrait map slots, following the user's supplied region shape.

    # One baseline map, then two paired prediction / difference groups.
    text(217.5,430,'All modalities',24,green,True,anchor='middle')
    text(720,430,f'Remove top {removals[0]}',24,ink,True,anchor='middle')
    text(1380,430,f'Remove top {removals[1]}',24,ink,True,anchor='middle')
    line(420,445,1020,445,'#cbd4d9',1)
    line(1080,445,1680,445,'#cbd4d9',1)
    slots=[(75,'f','Prediction',False),(420,'g','Prediction',False),(735,'h','Difference',True),(1080,'i','Prediction',False),(1395,'j','Difference',True)]
    maps=data.get('maps')
    map_images=prepare_maps(maps,removals) if maps else None
    for index,(x,l,title,is_diff) in enumerate(slots):
     text(x,478,l,25,bold=True);text(x+32,478,title,21,bold=True)
     if map_images:
      draw_map(map_images[index],x,500,285,570)
     else:
      rect(x,500,285,570,'#f8fafb','#cad3d8')
    if map_images:
     draw_colorbar(90,1120,460,18,map_images[0]['limits'],False,data.get('map_label','Bathymetry (m)'))
     draw_colorbar(1090,1120,460,18,map_images[2]['limits'],True,'Ablated − full (m)')
    s.append('</g></svg>')
    return '\n'.join(s)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,help='JSON payload; otherwise load_te2_data() is called')
    parser.add_argument('--output',type=Path,default=Path('bathymetry_figure.svg'))
    parser.add_argument('--png',action='store_true',help='Also render a PNG using optional cairosvg')
    args=parser.parse_args()
    data=json.loads(args.data.read_text()) if args.data else load_te2_data()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(build_figure(data),encoding='utf-8')
    print(args.output)
    if args.png:
        try:
            import cairosvg
        except ImportError:
            parser.error('SVG saved. PNG export needs: pip install cairosvg')
        target=args.output.with_suffix('.png')
        cairosvg.svg2png(url=str(args.output),write_to=str(target),output_width=3600)
        print(target)


if __name__=='__main__':
    main()
