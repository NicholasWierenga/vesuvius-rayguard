"""Plot quantitative CT cross-sections only. No surface-face views or ink processing."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from .benchmark import DEPTHS, prepare
from .data import mesh
from rayguard.grid import Grid
from rayguard.guard import check

INK = '#192f40'
GRAY = '#4b6375'
TEAL = '#007970'
RED = '#cc4829'
PALE = '#edf3f5'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK, 'font.size': 10})


def example(cache, dest, key, j):
    grid = Grid.read(mesh(cache,key))
    patch = json.loads((Path(__file__).parent/'patches.json').read_text())[key]['patches'][j]
    ct, ref, _, samples, rec = prepare(cache,key,patch,grid)
    obs = rec['geometry']
    valid = np.ones(ref.shape[:2],bool)
    def crossings(a):
        bits, limits = check(a[0], a[1], valid, 13.5, intervals=True)
        return bits, (np.abs(DEPTHS[:,None,None]) >= np.moveaxis(limits[..., (DEPTHS>=0).astype(int)],-1,0))
    base, alert = crossings(samples['bicubic'])
    row = int(alert.sum((0,2)).argmax())
    z = int(np.round(ref[row,40,2]))
    cx, cy = ref[row,40,:2]
    cx = np.clip(cx, 36, ct.shape[2]-37)
    cy = np.clip(cy, 30, ct.shape[1]-31)
    low, high = np.percentile(ct,[1,99.6])
    fig = plt.figure(figsize=(12,7.7),facecolor='white')
    def label(x,y,s,**kwargs):
        fig.text(x,y,s,**kwargs)
    x0,y0,*_=patch['box']
    label(.036,.945, f'PHerc. {key.lstrip("0")}    /    sampling across a bend',size=19,weight='bold')
    label(.036,.902, f'80 × 80 pixels at ({x0}, {y0})    •    28 layers, 1 voxel step    •    row {row} in crop    •    CT window {low:.0f}–{high:.0f}',size=11,color=GRAY)
    for col, (name,title) in enumerate([('bicubic','Bicubic'),('linear','Linear'),('guard','RayGuard')]):
        x = .037 + col*.317
        color = TEAL if col==2 else INK
        p,d,s = samples[name]
        _, risk = crossings(samples[name])
        label(x,.842,title,size=15,weight='bold',color=color)
        label(x,.806, f"{obs[name]['cells']:,} affected cells   /   {obs[name]['center_max']:.2f} vox center shift",color=GRAY,size=10)
        ax = fig.add_axes([x,.623,.293,.16])
        ax.imshow(s[:,row], interpolation='nearest', cmap='gray', vmin=low, vmax=high, aspect='auto')
        ax.set_axis_off()
        ax = fig.add_axes([x,.548,.293,.062])
        ax.imshow(risk[:,row], interpolation='nearest', cmap=ListedColormap([PALE,RED]),vmin=0,vmax=1,aspect='auto')
        ax.set_axis_off()
        ax = fig.add_axes([x,.136,.293,.383])
        ax.imshow(ct[z], cmap='gray', interpolation='nearest', vmin=low,vmax=high)
        # Native XY slice, overlay only sample sites within the displayed voxel slab.
        for t,c in [(-13.5,'#ffc862'),(13.5,'#fb8dd4'),(0,'#42ffee')]:
            a = p+d*t
            keep = np.abs(a[...,2]-z) < .5
            ax.scatter(a[...,0][keep],a[...,1][keep],s=4,edgecolors='none',c=c)
        ax.set_facecolor('#233344')
        ax.set_xlim(cx-36,cx+36)
        ax.set_ylim(cy+30,cy-30)
        ax.plot([cx-32,cx-22],[cy+26,cy+26],color='k',lw=4)
        ax.plot([cx-32,cx-22],[cy+26,cy+26],color='white',lw=2.2)
        ax.set_axis_off()
    label(.037,.104,'Top   •   CT intensity by depth, −13.5 to +13.5 from top to bottom. Red below marks samples beyond the first local singularity.', size=10,color=GRAY)
    label(.037,.072,f'Bottom   •   XY slice at global Z = {int(round(grid.rays(patch["box"])[0][row,40,2]))}. Aqua marks centers, gold −13.5, pink +13.5 within ±0.5 voxel of the plane. Bar = 10 voxels.', size=10,color=GRAY)
    label(.037,.026,'CT and mesh from Vesuvius Challenge   •   Giorgio Angelotti et al.   •   CC BY-NC 4.0   •   Cropped, resampled and annotated', size=9,color=GRAY)
    fig.savefig(dest/f'{key}-{j}.png',dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cache', type=Path)
    ap.add_argument('dest', type=Path)
    args = ap.parse_args()
    args.dest.mkdir(parents=True,exist_ok=True)
    for key,j in [('0009B',0), ('1447',0), ('0841',1)]:
        example(args.cache,args.dest,key,j)
