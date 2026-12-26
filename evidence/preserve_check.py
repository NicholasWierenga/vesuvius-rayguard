"""Development geometry comparison for the interval-preserving solver."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from .data import mesh, SOURCES
from .methods import arms
from rayguard.grid import Grid
from rayguard.guard import check
from rayguard.preserve import correct, constrain


def compare(grid, patch, key, index, save):
    box=patch['box']
    methods=arms(grid,box)
    p,n=methods['bicubic']
    v=np.ones(p.shape[:2],bool)
    depth=13.5
    offsets=np.arange(28)-depth
    def usable(limits):
        return limits[..., (offsets>0).astype(int)] > np.abs(offsets)
    before, prior=check(p,n,v,depth,True)
    old=usable(prior)
    gauss = methods['gauss10'][1]
    methods['gaussian_revert']=(p,constrain(p,n,v,depth,gauss,sweeps=0)[0])
    methods['preserve']=(p,correct(p,n,v,depth)[0])
    for name,(q,d) in methods.items():
        if name not in ('bicubic','guard','gauss10','preserve','gaussian_revert'):
            continue
        flags,limits=check(q,d,v,depth,True)
        now=usable(limits)
        tilt=np.rad2deg(2*np.arcsin(np.minimum(1,np.linalg.norm(n-d,axis=-1)/2)))
        stat=dict(mesh=key,patch=index,method=name,group=patch['group'],
                  affected=int(np.count_nonzero(flags)), new_sites=int(np.count_nonzero(flags&~before)),
                  gained=int(np.count_nonzero(now&~old)),lost=int(np.count_nonzero(old&~now)),
                  shortened=int(((limits<=depth)&(limits<prior)).sum()),
                  warnings=int((~now).sum()),max_tilt=float(tilt.max()))
        for extra in (.05,.25,1.,2.):
            f=check(q,d,v,depth+extra)[0]
            stat['stress_'+str(extra)]=int(np.count_nonzero(f))
        if name=='preserve':
            assert stat['new_sites']==stat['lost']==stat['shortened']==0 and tilt.max()<=10
            if save:
                np.save(save/f'{key}-{index}.npy',d)
        yield stat


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('cache',type=Path)
    ap.add_argument('csv',type=Path)
    ap.add_argument('--save',type=Path)
    args=ap.parse_args()
    if args.save:
        args.save.mkdir(exist_ok=True,parents=True)
    rows=[]
    selected=json.loads((Path(__file__).parent/'patches.json').read_text())
    for key,src in SOURCES.items():
        if src['split']!='dev':
            continue
        grid=Grid.read(mesh(args.cache,key))
        for j,patch in enumerate(selected[key]['patches']):
            rows.extend(compare(grid,patch,key,j,args.save))
    with args.csv.open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for method in sorted(set(r['method'] for r in rows)):
        use=[r for r in rows if r['group']=='bend' and r['method']==method]
        print(method,{k:sum(r[k] for r in use) for k in ('affected','new_sites','gained','lost','shortened','warnings','stress_0.25','stress_1.0')})


if __name__=='__main__':
    main()
