"""Select geometry without generating any candidate or querying CT pixels."""
from pinned import *
from itertools import product
import numpy as np
from rayguard.grid import Grid
from rayguard.guard import check

OLD=json.loads((ROOT/'frozen'/'evidence'/'objects.json').read_text())
def blocks(arr):
    h,w=arr.shape
    return arr.reshape(h//20,20,w//20,20).sum((1,3))
def coarse(g):
    w,h=(n//40*40 for n in g.size)
    shape=(h//20,w//20)
    valid=np.zeros(shape,np.int32)
    risky=np.zeros(shape,np.int32)
    supported=fail=0
    step=480
    for y in range(0,h,step):
        for x in range(0,w,step):
            x1,y1=min(w,x+step),min(h,y+step)
            p,n,v=g.rays((x,y,min(g.size[0],x1+1)-x,min(g.size[1],y1+1)-y))
            if not v.any():
                continue
            bits=check(p,n,v,13.5)[0]
            sl=np.s_[y//20:y1//20,x//20:x1//20]
            valid[sl]=blocks(v[:y1-y,:x1-x])
            risky[sl]=blocks(bits[:y1-y,:x1-x]!=0)
    # Align 80×80 windows and their central 40×40 to the same 20-pixel subgrid.
    sw=np.lib.stride_tricks.sliding_window_view
    complete=sw(valid,(4,4))[::2,::2].sum((-1,-2))==6400
    score=sw(risky,(4,4))[::2,::2,1:3,1:3].sum((-1,-2))
    return complete,score
def chunk_ids(a,b):
    return list(product(*(range(int(i),int(j)+1) for i,j in zip(a//128,(b-1)//128))))
def propose(g,row,box,score,prior,taken):
    p,n,v=g.rays(box)
    q,_,u=g.rays(box,'linear')
    if not v.all() or not u.all():
        return None,'incomplete'
    flags=check(p,n,v,13.5)[0]
    assert np.count_nonzero(flags[20:60,20:60])==score
    if score==0 and flags.any():
        return None,'control_not_clear'
    xyz=np.reshape([p,q],(-1,3))
    start=np.floor(xyz.min(0)[::-1]-17).astype(int)
    end=np.ceil(xyz.max(0)[::-1]+18).astype(int)
    if (start<0).any() or (end>row['zarray']['shape']).any() or np.prod(end-start)>8_000_000:
        return None,'bounds'
    chunks=chunk_ids(start,end)
    if any(idx in taken for idx in chunks):
        return None,'within_set'
    if len(prior) and (np.max(np.abs(np.asarray(chunks)[:,None]-prior),axis=-1)<3).any():
        return None,'near_v1'
    return dict(box=list(map(int,box)),core=int(score),cells=int(np.count_nonzero(flags)),
                start=start.tolist(),end=end.tolist(),chunks=chunks),None
def select(row):
    grid=Grid.read(CACHE/row['mesh'])
    ok,score=coarse(grid)
    orig=int(ok.sum())
    positive=int((ok&(score>0)).sum())
    y,x=np.indices(score.shape)*40
    dist=(x+40-grid.size[0]/2)**2+(y+40-grid.size[1]/2)**2
    pref=row['volume']
    prior=np.array([list(map(int,k[len(pref):].split('/'))) for k in OLD if k.startswith(pref) and not k.endswith('.zarray')])
    taken=set()
    keep={}
    dropped=[]
    for label,q in [('max',1),('90',.90),('75',.75),('50',.50),('control',0)]:
        while True:
            pool=ok & ((score>0) if q else (score==0))
            if not pool.any():
                dropped.append(dict(request=label,reason='no_eligible'))
                break
            if q:
                threshold=np.quantile(score[pool],q,method='nearest')
                i,j=np.argwhere(pool & (score==threshold))[0]
            else:
                i,j=np.unravel_index(np.argmin(np.where(pool,dist,np.inf)),ok.shape)
            sx,sy=int(x[i,j]),int(y[i,j])
            box=[sx,sy,80,80]
            patch,why=propose(grid,row,box,score[i,j],prior,taken)
            if why:
                dropped.append(dict(request=label,reason=why,box=box))
                ok[i,j]=False
                continue
            keep[label]=patch
            ok&=(np.abs(x-sx)>=120)|(np.abs(y-sy)>=120)
            taken.update(patch['chunks'])
            break
    return dict(size=list(grid.size),n_valid=orig,n_positive=positive,kept=keep,dropped=dropped)
def run():
    out={}
    for row in rows:
        dest=ROOT/'private'/('geometry-'+row['id']+'.json')
        if dest.exists():
            item=json.loads(dest.read_text())
        else:
            item=select(row)
            write(dest,item)
        out[row['id']]=item
        print(row['id'],item['n_valid'],item['n_positive'],[(q,r['core'],len(r['chunks'])) for q,r in item['kept'].items()],flush=True)
    keys=[]
    for label in ('max','control','90','75','50'):
        for row in rows:
            pick=out[row['id']]
            if label not in pick['kept']:
                continue
            patch=pick['kept'][label]
            keys1=[row['volume']+'/'.join(map(str,idx)) for idx in patch['chunks']]
            assert not set(keys1).intersection(OLD) and not set(keys1).intersection(keys)
            patch['ct']=len(keys)+len(keys1)<=176
            if patch['ct']:
                keys.extend(keys1)
            else:
                pick['dropped'].append(dict(request=label,box=patch['box'],reason='CT_budget_only'))
    result=dict(source=SOURCE_LOCK,inputs=getall(),selections=out,chunks=keys,script=sha(Path(__file__).read_bytes()))
    target=LOCK/'selection.json'
    assert not target.exists()
    write(target,result)
    print(sha(target.read_bytes()),len(keys),used(),flush=True)
if __name__=='__main__':
    run()
