"""Exclude structural sparse-fill touches without inspecting any CT values."""
from pathlib import Path
import numpy as np
from stage import *
from rayguard.grid import Grid

def chunk_xyz(key):
    return 128*np.asarray(list(map(int,key.split('/')[-3:]))[::-1])

def touched(p,d,missing):
    if not missing: return 0
    total=0
    for t in np.arange(28,dtype=np.float32)-13.5:
        xyz=p+t*d
        low=np.floor(xyz)
        high=np.ceil(xyz)
        mask=np.zeros(p.shape[:2],bool)
        for name in missing:
            start=chunk_xyz(name)
            mask|=((high>=start)&(low<=start+127)).all(-1)
        total+=int(mask.sum())
    return total

def audit(row,g,window,missing):
    a,n,_=g.rays(window['box'])
    q,m,_=g.rays(window['box'],'linear')
    target=np.rint(a[64,64]).astype(int)-12
    rows=[]
    for key in missing:
        start=chunk_xyz(key)
        end=start+127
        in_target=bool(((target+23>=start)&(target<=end)).all())
        def clearance(p):
            delta=np.maximum(0,np.maximum(p-end,start-p))
            return float(np.linalg.norm(delta,axis=-1).min())
        rows.append(dict(key=key,target=in_target,minimum_center_distance=min(clearance(a),clearance(q))))
    possible=any(x['minimum_center_distance']<=15.26 or x['target'] for x in rows)
    return dict(objects=rows,native=touched(a,n,missing),linear=touched(q,m,missing),
                may_intersect_sphere=possible)

def main():
    selection=json.loads((LOCK/'selection.json').read_text())
    if (LOCK/'objects.json').is_file():
        sparse=set(json.loads((LOCK/'objects.json').read_text())['sparse'])
    else:
        ledger=[json.loads(line) for line in LEDGER.read_text().splitlines()]
        sparse=set(z['key'] for z in ledger if z['key'] in selection['ct_keys'] and z['bytes']!=128**3)
    results={}
    for row,mesh in zip(ROWS,selection['meshes']):
        if not mesh['chosen']: continue
        g=Grid.read(CACHE/row['mesh'])
        for label,window in mesh['chosen'].items():
            missing=sorted(sparse.intersection(window['keys']))
            if not missing: continue
            name=mesh['alias']+'-'+label
            results[name]=audit(row,g,window,missing)
            print(name,results[name],flush=True)
    if (LOCK/'objects.json').is_file():
        output=LOCK/'sparse.json'
        doc=dict(objects=sha((LOCK/'objects.json').read_bytes()),windows=results)
        if not output.exists(): write(output,doc)
        assert json.loads(output.read_text())==doc
        print('sparse lock',sha(output.read_bytes()))
if __name__=='__main__': main()
