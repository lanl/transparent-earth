"""Reproduce the schematic geothermal figure as an editable SVG.

Usage: python3 make_geothermal_figure.py [--output-dir figures]
Python 3 standard library only. See README for optional PNG conversion.
"""
from pathlib import Path
import argparse
import math, random, html

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir', type=Path, default=Path('figures'))
args = parser.parse_args()
out = args.output_dir
out.mkdir(parents=True, exist_ok=True)
s=[]
green='#188574'; blue='#5477a4'; ink='#202c35'; gray='#bfc7cc'; orange='#bd6233'
def text(x,y,t,size=18,color=ink,weight=400,anchor='start'):
    s.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{html.escape(t)}</text>')
def line(x,y,X,Y,c='#dce1e4',w=1,dash=''):
    s.append(f'<line x1="{x}" y1="{y}" x2="{X}" y2="{Y}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"/>')
def path(pts,c,w=2,fill='none',opacity=1):
    d='M '+' L '.join(f'{x:.2f},{y:.2f}' for x,y in pts)
    s.append(f'<path d="{d}" stroke="{c}" stroke-width="{w}" fill="{fill}" opacity="{opacity}"/>')
def circle(x,y,r,c,fill):
    s.append(f'<circle cx="{x}" cy="{y}" r="{r}" stroke="{c}" stroke-width="1.5" fill="{fill}"/>')

s.append('<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="960" viewBox="0 0 1600 960"><title>Geothermal benchmark, Geysers comparison and predictive calibration</title><desc>Benchmark values transcribed from supplied figure. All Geysers observations, predictive distributions and calibration curves are schematic.</desc><rect width="1600" height="960" fill="white"/><g font-family="Arial, Helvetica, sans-serif">')
# Compact supporting panels occupy the left column.
text(35,49,'a',27,ink,600);text(70,49,'Temperature benchmark',23,ink,600)
labels=['Stanford thermal model','NAK26','Transparent Earth 1','Universal kriging','In-Context Earth','Transparent Earth · temperature only','Transparent Earth · multimodal']
vals=[6.40,6.00,5.80,5.10,4.70,5.813,4.44]
for i,(lab,val) in enumerate(zip(labels,vals)):
    y=103+i*44;c=green if i==6 else blue if i==5 else gray
    text(35,y+6,lab,17,c if i>=5 else ink,600 if i>=5 else 400)
    line(232,y,232+val/7*150,y,c,17)
    text(241+val/7*150,y+6,f'{val:.2f}',17,ink,600 if i==6 else 400)
line(232,407,382,407,ink,1.3)
for v in [0,2,4,6]:
    xx=232+v/7*150;line(xx,407,xx,413,ink);text(xx,436,str(v),17,ink,anchor='middle')
text(307,464,'MAE (°C)',20,ink,anchor='middle')
# SYNTHETIC DEMONSTRATION DATA, not observations from The Geysers.
# Replace obs with paired (depth_km, temperature_C) measurements for real data.
# Keep their ordering identical across the two panels.
random.seed(26)
obs=[]
for i in range(66):
    d=random.uniform(0,4);m=25+43*d
    t=max(5,min(345,m+random.gauss(0,12+17*d)))
    obs.append((d,t))
def profile(x,label,col,panel,wide):
    y=130;w=450;h=650
    text(x-2,49,panel,27,ink,600);text(x+33,49,'The Geysers',24,ink,600)
    text(x+33,84,label,22,col,600)
    def sx(t):return x+t/350*w
    def sy(d):return y+d/4*h
    for d in [0,1,2,3,4]:
        line(x,sy(d),x+w,sy(d),'#e6eaec',1)
        if not wide:text(x-15,sy(d)+6,str(d),18,anchor='end')
    # These analytic functions only assign schematic interval membership.
    # For real data, use each observation's location-specific lower/upper
    # 95% predictive limits; do not infer these from a pooled depth curve.
    def mean(d):return 25+43*d if wide else 25+18*d+150/(1+math.exp(-4*(d-2.9)))
    def width(d):return (23+34*d) if wide else 14+4*d
    for d,t in obs:
        xx,yy=sx(t),sy(d)
        if abs(t-mean(d))<=width(d):circle(xx,yy,4.2,ink,ink)
        else:
            line(xx-4.5,yy-4.5,xx+4.5,yy+4.5,orange,2.2);line(xx-4.5,yy+4.5,xx+4.5,yy-4.5,orange,2.2)
    line(x,y,x,y+h,ink,1.3);line(x,y+h,x+w,y+h,ink,1.3)
    for t in [0,100,200,300]:
        line(sx(t),y+h,sx(t),y+h+7,ink,1.3);text(sx(t),813,str(t),18,anchor='middle')
    text(x+w/2,848,'Temperature (°C)',21,anchor='middle')
    covered=sum(abs(t-mean(d))<=width(d) for d,t in obs)
    pct=100*covered/len(obs)
    text(x+w-15,y+48,f'{pct:.1f}% coverage',32,col,600,anchor='end')
    text(x+w-15,y+78,'SCHEMATIC · nominal 95%',17,'#68747a',anchor='end')
profile(550,'Transparent Earth · temperature only',blue,'b',False)
profile(1095,'Transparent Earth · multimodal',green,'c',True)
s.append(f'<text x="497" y="455" transform="rotate(-90 497 455)" font-size="21" fill="{ink}" text-anchor="middle">Depth (km)</text>')
# Schematic calibration curves, independent of the synthetic scatter data.
# For real data, compute PIT values from held-out predictive CDFs and plot
# their empirical CDF. The smooth curves below are illustrative only.
text(35,520,'d',27,ink,600);text(70,520,'Predictive calibration',23,ink,600)
x=115;y=557;w=270;h=270
for v in [0,.5,1]:
    line(x,y+(1-v)*h,x+w,y+(1-v)*h,'#e6eaec')
    text(x-14,y+(1-v)*h+6,f'{v:g}',17,anchor='end')
    text(x+v*w,y+h+29,f'{v:g}',17,anchor='middle')
line(x,y,x,y+h,ink,1.3);line(x,y+h,x+w,y+h,ink,1.3)
line(x,y+h,x+w,y,ink,1.5,'6 5')
p=[i/100 for i in range(101)]
path([(x+q*w,y+h*(1-(.5+math.asin(2*q-1)/math.pi))) for q in p],blue,3)
path([(x+q*w,y+h*(1-(q+.012*math.sin(q*4*math.pi)))) for q in p],green,3)
text(x+14,y+27,'SCHEMATIC',16,'#68747a')
text(x+w/2,886,'PIT value',20,anchor='middle')
s.append(f'<text x="57" y="692" transform="rotate(-90 57 692)" font-size="20" fill="{ink}" text-anchor="middle">Empirical cumulative probability</text>')
# One compact shared key. The model colors are named directly above b and c.
circle(554,885,4.2,ink,ink);text(570,891,'Inside 95% predictive interval',18)
line(982,880.5,991,889.5,orange,2.2);line(982,889.5,991,880.5,orange,2.2);text(1004,891,'Outside 95% predictive interval',18)
text(35,940,'Geysers observations, coverage percentages and calibration curves are schematic; benchmark values are transcribed.',18,'#68747a')
s.append('</g></svg>')
(out/'geothermal-megafigure-coverage.svg').write_text('\n'.join(s))

print(out / 'geothermal-megafigure-coverage.svg')
