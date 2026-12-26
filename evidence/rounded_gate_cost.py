"""Compare the identical proposal with reset, local repairs, and exhaustive rounding."""
import argparse
import json
import time
from pathlib import Path
from statistics import median

import numpy as np
from evidence import data
from evidence.rounded import exact
from rayguard.grid import Grid
from rayguard.guard import correct
from rayguard.preserve import correct as protect
from rayguard.rounded_gate import repair

T = np.arange(28,dtype='f')-13.5

def verify(p,d,v):
    ends,full,prefix=exact.steps(p+T[:,None,None,None]*d,v)
    return np.bitwise_or.reduce(full),~exact.incident(prefix),ends[0,0]|ends[-1,1]

def timing(fn,reps):
    out=[];z=None
    for _ in range(reps):
        t=time.perf_counter()
        u=time.process_time()
        z=fn()
        out.append([1000*(time.perf_counter()-t),1000*(time.process_time()-u)])
    return z,dict(wall_median=median(a for a,b in out),cpu_mean=sum(b for a,b in out)/reps,trials=out)

def oracle(p,d,v,side=96):
    h,w=v.shape
    flags=np.zeros((h,w),np.uint8)
    tips=np.zeros((h,w),np.uint8)
    allowed=np.ones((28,h,w),bool)
    for i in range(0,h-1,side):
        for j in range(0,w-1,side):
            a=np.s_[i:i+side+1,j:j+side+1]
            if not v[a].any():continue
            bits,ok,ends=verify(p[a],d[a],v[a])
            flags[a]|=bits;tips[a]|=ends
            allowed[(slice(None),)+a]&=ok
    allowed &= v[None]
    return flags,allowed,tips

def region(grid,box,solve_reps,gate_reps):
    p,n,v=grid.rays(box)
    orig=oracle(p,n,v)
    print('region',box,'valid',v.sum(),'original',np.count_nonzero(orig[0]),flush=True)
    result={'box':box,'valid':int(v.sum()),'baseline_cells':int(np.count_nonzero(orig[0])),'baseline_profiles':int(orig[1].all(0).sum())}
    for mode,solver in [('guard',correct),('preserve',protect)]:
        solver(p,n,v,13.5)
        (field,_),solve=timing(lambda:solver(p,n,v,13.5),solve_reps)
        report=dict(solve=solve)
        print(mode,'solve',solve['wall_median'],'ms',flush=True)
        for tag in ('original','reset','repair','exhaustive'):
            if tag=='original':
                d=field
                stats={}
                t={}
            else:
                fn=lambda:repair(p,n,field,v,T,mode=mode,reset_only=tag=='reset',exhaustive=tag=='exhaustive')
                fn()
                (d,stats),t=timing(fn,gate_reps if tag!='exhaustive' else max(1,gate_reps//2))
            if tag=='repair':candidate=d.copy()
            if tag in ('exhaustive',):
                assert np.array_equal(candidate,d)
            if tag not in ('exhaustive',):
                flags,ok,tips=oracle(p,d,v)
                rec={'affected':int(np.count_nonzero(flags)),
                    'new_rounded_triangles':int(np.bitwise_count(flags&~orig[0]).sum()),
                    'new_rounded_cells':int(np.count_nonzero((flags!=0)&(orig[0]==0))),
                    'new_tip_only_cells':int(np.count_nonzero((tips!=0)&(orig[2]==0))),
                    'gained':int((ok&~orig[1]).sum()),'lost':int((orig[1]&~ok).sum()),
                    'complete':int(ok.all(0).sum()),'edits':int(np.any(field!=d,axis=2).sum()),
                    'max_tip_edit':float(np.linalg.norm(d-field,axis=2).max()*13.5)}
                if tag!='original':
                    assert rec['new_rounded_triangles']==0
                    if mode=='preserve':assert rec['lost']==0
            else:rec={}
            report[tag]={'timing':t,'stats':stats,'metrics':rec}
            print(mode,tag,round(t.get('wall_median',0),2),rec,flush=True)
        result[mode]=report
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path,help='Original study cache with PHerc. 841 mesh')
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    args.output.mkdir(parents=True)
    exact.build(args.output)
    folder=args.cache/data.SOURCES['0841']['mesh']
    if any(not (folder/name).is_file() for name in ('x.tif','y.tif','z.tif','meta.json')):
        raise FileNotFoundError(folder)
    grid=Grid.read(data.mesh(args.cache,'0841'))
    for name,box,solve,gate in [('small',[600,1760,80,80],9,21),('large',[384,1544,512,512],3,3)]:
        result=region(grid,box,solve,gate)
        with (args.output/(name+'.json')).open('x') as f:
            json.dump(result,f,indent=2)
