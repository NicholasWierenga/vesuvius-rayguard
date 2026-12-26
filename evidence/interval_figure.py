"""Draw a depth cross-section and geometric status maps on a fixed development bend."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from rayguard.grid import Grid
from rayguard.guard import check, correct as guard
from rayguard.preserve import correct
from rayguard.sample import sample, quantize
from .crops import crop
from .data import mesh


def figure(cache, output):
    key = '0306B'
    box = json.loads((Path(__file__).parent/'patches.json').read_text())[key]['patches'][0]['box']
    grid = Grid.read(mesh(cache,key))
    ct, origin = crop(cache,key,grid,box)
    p, n, valid = grid.rays(box)
    offsets = np.arange(28)-13.5
    stacks, statuses, stats = [],[],[]
    for d in (n,guard(p,n,valid,13.5)[0],correct(p,n,valid,13.5)[0]):
        bits, limits = check(p,d,valid,13.5,True)
        ok = limits[...,(offsets>0).astype(int)] > np.abs(offsets)
        raw, inside = sample(ct,origin,p,d,offsets)
        assert inside.all()
        stacks.append(quantize(raw,ct.dtype))
        statuses.append(ok)
        stats.append(np.count_nonzero(bits))
    old = statuses[0]
    row = int((old & ~statuses[1]).sum((1,2)).argmax())
    lo, hi = np.percentile(ct,[1,99])
    ink, gray, green, red = '#162c40','#536676','#007f70','#cc492f'
    fig = plt.figure(figsize=(12,7.1),facecolor='white')
    def text(x,y,message,color=ink,size=11,weight='normal'):
        fig.text(x,y,message,color=color,fontsize=size,weight=weight)
    text(.04,.94,'Where do local fold warnings change?',size=21,weight='bold')
    text(.04,.89,f'PHerc. 306B   /   development crop at ({box[0]}, {box[1]})   /   row {row}   /   28 layers at unit spacing',gray)
    for k,title in enumerate(['Bicubic','Guard','Preserve']):
        x=.04+k*.315
        s=statuses[k]
        text(x,.81,title,green if k==2 else ink,16,'bold')
        text(x,.767,f'{stats[k]:,} affected cells in the crop',gray,10)
        ax=fig.add_axes([x,.54,.29,.20])
        ax.imshow(stacks[k][:,row],vmin=lo,vmax=hi,aspect='auto',cmap='gray',interpolation='nearest')
        ax.axis('off')
        def draw(y,arr,colors):
            ax=fig.add_axes([x,y,.29,.102])
            ax.imshow(arr.T,cmap=ListedColormap(colors),vmin=0,vmax=1,aspect='auto',interpolation='nearest')
            ax.axis('off')
        draw(.398, ~s[row], ['#eef2f4','#36465e'])
        draw(.244, s[row] & ~old[row], ['#eef2f4',green])
        draw(.09, old[row] & ~s[row], ['#eef2f4',red])
        text(x,.356,f'{np.sum(s & ~old):,} gained',green,10,'bold')
        text(x,.202,f'{np.sum(old & ~s):,} lost',red,10,'bold')
    text(.04,.044,'Top to bottom    CT across depth   /   orientation warnings   /   gains vs bicubic   /   losses vs bicubic.     Counts cover the full crop.',gray,9)
    text(.04,.014,'Giorgio Angelotti et al.   •   Vesuvius Challenge   •   CC BY-NC 4.0   •   Cropped, resampled and annotated',gray,8)
    fig.savefig(output,dpi=124)
    plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('cache',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    figure(args.cache,args.output)
