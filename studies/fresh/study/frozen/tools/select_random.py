"""Prospective seeded selection. Does not import a rendering method or CT intensities."""
import itertools
from collections import Counter
import numpy as np
from pins import *
from rayguard.grid import Grid
from rayguard.guard import check

def coverage(row,p,q,prior):
    xyz=np.stack((p,q)).reshape(-1,3)
    lo=np.floor(xyz.min(0)[::-1]-17).astype(int)
    hi=np.ceil(xyz.max(0)[::-1]+18).astype(int)
    if (lo<0).any() or (hi>row['zarray']['shape']).any() or np.prod(hi-lo)>16_000_000:
        return 'bounds',None
    chunks=list(itertools.product(*(range(i,j+1) for i,j in zip(lo//128,(hi-1)//128))))
    if len(chunks)>12: return 'over_12_chunks',None
    if len(prior) and np.any(np.abs(np.asarray(chunks)[:,None]-prior).max(-1)<3):
        return 'near_prior_ct',None
    return '',dict(origin=lo.tolist(),end=hi.tolist(),keys=[row['volume']+'/'.join(map(str,c)) for c in chunks])

def propose(g,row,x,y,prior,pool):
    p,n,v=g.rays((x+52,y+52,25,25))
    if not v.all(): return 'unsupported_probe',None
    n24=int(np.count_nonzero(check(p,n,v,13.5)[0]))
    role='bend' if n24 else 'control'
    if len(pool[role])>=24: return role+'_filled',None
    box=[x,y,128,128]
    p,n,v=g.rays(box)
    if not v.all(): return 'unsupported_bicubic',None
    bits=check(p,n,v,13.5)[0]
    assert int(np.count_nonzero(bits[52:76,52:76]))==n24
    if not n24 and bits.any(): return 'peripheral_risk',None
    q,_,u=g.rays(box,'linear')
    if not u.all(): return 'unsupported_linear',None
    issue,bounds=coverage(row,p,q,prior)
    if issue: return issue,None
    return role,dict(box=box,fail24=n24,fail64=int(np.count_nonzero(bits[32:96,32:96])),
                     fail_all=int(np.count_nonzero(bits)),**bounds)

def choose(index,earlier):
    row=ROWS[index]
    pins=get_mesh(row)
    g=Grid.read(CACHE/row['mesh'])
    prior=np.array([list(map(int,k.split('/')[-3:])) for k in COHORT['previous_chunks'] if k.startswith(row['volume'])])
    rng=np.random.Generator(np.random.PCG64([20261226,3,index]))
    dx,dy=map(int,rng.integers(0,32,size=2))
    xs=range(dx,g.size[0]-127,32)
    ys=range(dy,g.size[1]-127,32)
    order=rng.permutation(len(xs)*len(ys))[:4096]
    proposals={'bend':[],'control':[]}
    reasons=[]
    for visit,idx in enumerate(order):
        y,x=divmod(int(idx),len(xs))
        reason,item=propose(g,row,xs[x],ys[y],prior,proposals)
        reasons.append(reason)
        if item is not None:
            item['visit']=visit
            proposals[reason].append(item)
        if min(map(len,proposals.values()))>=24: break
    bends=sorted(proposals['bend'],key=lambda q:q['fail64'])
    buckets=[[bends[i] for i in s] for s in np.array_split(np.arange(len(bends)),3)]
    buckets.append(proposals['control'].copy())
    for b in buckets:
        rng.shuffle(b)
    rejected=Counter()
    selected={}
    for combo in itertools.product(*buckets):
        if any(max(abs(a-b) for a,b in zip(left['box'][:2],right['box'][:2]))<160
               for left,right in itertools.combinations(combo,2)):
            rejected['surface_separation']+=1
            continue
        keys=[key for q in combo for key in q['keys']]
        if len(keys)!=len(set(keys)) or earlier.intersection(keys):
            rejected['shared_ct']+=1
            continue
        selected=dict(zip(('low','medium','high','control'),combo))
        break
    return dict(alias=row['alias'],offset_xy=[dx,dy],proposals=proposals,
                permutation_sha256=sha(order.astype('<i8').tobytes()),visited=len(reasons),
                reasons=dict(Counter(reasons)),reason_log_sha256=sha('\n'.join(reasons).encode()),
                grouped_visits=[[q['visit'] for q in group] for group in buckets],
                rejected_combinations=dict(rejected),chosen=selected,inputs=pins)

def main():
    tried=[]
    current=set()
    for i,row in enumerate(ROWS):
        result=choose(i,current)
        write(ROOT/'private'/(row['alias']+'.json'),result)
        tried.append(result)
        current.update(k for q in result['chosen'].values() for k in q['keys'])
        print(row['alias'],result['reasons'],[(k,v['fail24'],v['fail64'],len(v['keys'])) for k,v in result['chosen'].items()],flush=True)
        if sum(bool(t['chosen']) for t in tried)==4: break
    assert len(current)<=192 and not set(COHORT['previous_chunks']).intersection(current)
    doc=dict(registration=R_SHA,script=sha(Path(__file__).read_bytes()),meshes=tried,ct_keys=sorted(current))
    target=LOCK/'selection.json'
    if target.exists():
        assert json.loads(target.read_text())==doc
    else:
        write(target,doc)
    print('lock',sha(target.read_bytes()),'count',len(current),'budget',used()+len(current)*128**3,flush=True)
    if sum(bool(t['chosen']) for t in tried)<3:
        raise RuntimeError('Fewer than three complete meshes available. No CT.')
if __name__=='__main__':
    main()
