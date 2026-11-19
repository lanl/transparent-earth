"""Render cached class labels with illustrative AI-generated rock texture tiles."""
from pathlib import Path
import numpy as np
from PIL import Image

ASSETS = Path(__file__).resolve().parent/'assets/lithology_textures'
FILES = dict(zip(['Sandstone','Sandstone/Shale','Shale','Marl','Limestone','Chalk','Dolomite','Coal','Tuff','Anhydrite','Halite'], ['sandstone','sandstone_shale','shale','marl','limestone','chalk','dolomite','coal','tuff','anhydrite','halite']))

def tile(label, size=160):
    return np.asarray(Image.open(ASSETS/f'{FILES[label]}.png').convert('RGB').resize((size,size),Image.Resampling.LANCZOS))

def draw_track(axis, labels, lower, upper, left, right):
    height,width = 2400,160
    depth = lower.min()+(np.arange(height)+.5)*(upper.max()-lower.min())/height
    index = np.searchsorted(lower,depth,side='right')-1
    valid = (index>=0)&(depth<=upper[np.clip(index,0,len(upper)-1)])
    classes = np.asarray(labels)[np.clip(index,0,len(labels)-1)]
    pixels = np.full((height,width,3),255,dtype=np.uint8)
    for label in np.unique(labels):
        rows = np.flatnonzero(valid & (classes==label))
        pixels[rows] = tile(label,width)[rows%width]
    axis.imshow(pixels,extent=(left,right,upper.max(),lower.min()),origin='upper',aspect='auto',interpolation='nearest',rasterized=True)

def legend_handles():
    from matplotlib.legend_handler import HandlerBase
    from matplotlib.image import BboxImage
    from matplotlib.transforms import Bbox,TransformedBbox
    class TextureHandler(HandlerBase):
        def create_artists(self,legend,handle,xd,yd,w,h,fontsize,trans):
            box=TransformedBbox(Bbox.from_bounds(-xd,-yd,w,h),trans)
            artist=BboxImage(box,interpolation='antialiased')
            artist.set_data(tile(handle,80))
            return [artist]
    return list(FILES),{str:TextureHandler()}
