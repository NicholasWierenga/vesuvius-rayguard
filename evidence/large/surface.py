"""Generate four matched raw CT stacks in a temporary workspace for visual comparisons."""
from pathlib import Path
from itertools import product
import json
import numpy as np
from scipy.ndimage import uniform_filter
from rayguard.grid import Grid
from rayguard.guard import check, correct as guard
from rayguard.sample import sample,quantize
from rayguard.preserve import correct as preserve

DEPTHS=np.arange(28,dtype='f')-13.5
LABELS=['bicubic','linear','guard','preserve']
def read_grid(cache,case):
    row=case['source']
    g=Grid.read(cache/row['mesh'])
    p,n,v=g.rays(case['box'])
    q,m,w=g.rays(case['box'],'linear')
    if not v.all() or not w.all():
        raise ValueError('Incomplete surface')
    return p,n,v,q,m,w

class Volume:
    def __init__(self,cache,case):
        row=case['source']
        self.xyzkeys={tuple(map(int,k.split('/')[-3:])) for k in case['keys']}
        idx=np.asarray(list(self.xyzkeys))
        origin=idx.min(0)*128
        end=(idx.max(0)+1)*128
        if np.prod(end-origin)>520_000_000:
            raise MemoryError('CT bounding box')
        ct=np.zeros(end-origin,dtype=np.uint8)
        for loc in self.xyzkeys:
            key=row['volume']+'/'.join(map(str,loc))
            offset=128*np.asarray(loc)-origin
            sl=tuple(map(slice,offset,offset+128))
            ct[sl]=np.fromfile(cache/key,dtype=np.uint8).reshape((128,)*3)
        self.ct=ct
        self.origin=origin
    def verify(self,lo,hi):
        for chunk in product(*(range(a//128,b//128+1) for a,b in zip(lo,hi))):
            if chunk not in self.xyzkeys:
                raise ValueError(f'No CT chunk {chunk}')
    def verify_grid(self,p):
        for y in range(0,len(p),24):
            for x in range(0,p.shape[1],24):
                a=p[y:y+24,x:x+24]
                lo=np.floor(a.min((0,1))[::-1]-17).astype(int)
                hi=np.ceil(a.max((0,1))[::-1]+17).astype(int)
                self.verify(lo,hi)
    def xy(self,center,halfwidth,halfheight):
        x,y,z=np.rint(center).astype(int)
        lo=np.array([z,y-halfheight,x-halfwidth])
        hi=np.array([z,y+halfheight-1,x+halfwidth-1])
        self.verify(lo,hi)
        return self.ct[tuple(map(slice,lo-self.origin,hi-self.origin+1))][0].copy(),lo
    def render(self,p,d):
        raw,inside=sample(self.ct,self.origin,p,d,DEPTHS)
        if not inside.all(): raise ValueError('Queries outside CT')
        return quantize(raw,self.ct.dtype)

def materialize(cache,case,dest):
    p,n,v,q,m,w=read_grid(cache,case)
    first=guard(p,n,v,13.5)[0]
    second=preserve(p,n,v,13.5)[0]
    vol=Volume(cache,case)
    vol.verify_grid(p)
    vol.verify_grid(q)
    stats={}
    dest.mkdir(exist_ok=True,parents=True)
    for name,(a,d) in zip(LABELS,[(p,n),(q,m),(p,first),(p,second)]):
        flags,lim=check(a,d,v,13.5,True)
        stack=vol.render(a,d)
        np.savez(dest/(name+'.npz'),p=a,d=d,lim=lim,flags=flags,stack=stack)
        full=lim.min(-1)>13.5
        stats[name]=dict(cells=int((flags>0).sum()),full=int(full.sum()),
                         valid=int(stack.size),maxshift=float(np.max(np.linalg.norm(a-p,axis=-1))),
                         failed_ends=(lim<=13.5).sum((0,1)).tolist())
        print(name,stats[name],flush=True)
    (dest/'summary.json').write_text(json.dumps(stats,indent=2))
