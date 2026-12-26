"""Compute actual float32 sample-site changes separately from modeled motion."""
from pathlib import Path
import argparse,csv
import numpy as np
from evidence.block_study import original_cases,additional_cases
from evidence import data
from rayguard.grid import Grid
from rayguard.guard import correct
from rayguard.preserve import correct as preserve
from rayguard.rounded_gate import repair

DEPTH = np.arange(28,dtype='f')-13.5

def motion(p,d,r):
    edits=np.any(d!=r,axis=-1)
    model=float(np.max(np.linalg.norm((d-r)[edits].astype(float),axis=-1),initial=0)*13.5)
    x=p[edits]+DEPTH[:,None,None]*d[edits]
    y=p[edits]+DEPTH[:,None,None]*r[edits]
    actual=np.linalg.norm(x.astype(float)-y,axis=-1)
    return dict(edited_rays=int(edits.sum()),changed_query_sites=int(np.count_nonzero(actual)),
                maximum_model_tip_change=model,maximum_actual_change=float(np.max(actual,initial=0)),
                maximum_actual_tip_change=float(np.max(actual[[0,-1]],initial=0)))

def region(grid,box,name,label):
    p,n,v=grid.rays(box)
    for mode,solver in [('guard',correct),('preserve',preserve)]:
        d=solver(p,n,v,13.5)[0]
        r,_=repair(p,n,d,v,DEPTH,mode=mode)
        yield dict(mesh=name,window=label,method=mode,**motion(p,d,r))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--panel',choices=['original','additional','large'],default='original')
    args=ap.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    rows=[]
    if args.panel=='large':
        folder=args.source/data.SOURCES['0841']['mesh']
        if any(not (folder/file).is_file() for file in ('x.tif','y.tif','z.tif','meta.json')):
            raise FileNotFoundError(folder)
        g=Grid.read(data.mesh(args.source,'0841'))
        rows.extend(region(g,[384,1544,512,512],'0841','large'))
    else:
        inputs=(original_cases if args.panel=='original' else additional_cases)(args.source)
        for grid,source,label,patch,_,_ in inputs:
            rows.extend(region(grid,patch['box'],source['id'],label))
    with args.out.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for method in ('guard','preserve'):
        selected=[r for r in rows if r['method']==method]
        print(args.panel,method,{k:(max if k.startswith('maximum') else sum)(r[k] for r in selected) for k in list(rows[0])[3:]})

if __name__=='__main__':
    main()
