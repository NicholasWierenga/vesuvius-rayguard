"""Secondary registered CT recovery by complete exported profiles only."""
from pathlib import Path
import json
import sys
import csv

import numpy as np
from scipy.spatial import cKDTree
from rayguard.profiles import endpoint_pixels, rounded_endpoint_flags

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'fidelity'))
import score

def mask(p,d,status):
    ok = (status == 3).all(0)
    if not np.isin(status, (1,3)).all():
        raise ValueError('No unsupported samples permitted on CT benchmark')
    for a in score.OFFSETS:
        site = (p + a*d).astype(float)
        for k in range(2):
            delta = np.diff(site,axis=k)
            close = np.einsum('...i,...i->...',delta,delta) < .25**2
            np.moveaxis(ok,k,0)[:-1] &= ~np.moveaxis(close,k,0)
            np.moveaxis(ok,k,0)[1:] &= ~np.moveaxis(close,k,0)
    end = rounded_endpoint_flags(p,d,score.OFFSETS)
    return ok & ~endpoint_pixels(end[0] | end[1])

def rows(data, window, arms):
    ct, origin = data['ct'], data['origin']
    ref = data['native']
    assert np.array_equal(data['offsets'],score.OFFSETS)
    pts, sl = score._target(origin, ct.shape, ref)
    truth = ct[sl].astype(float).ravel()
    tree = cKDTree(pts)
    masks = {name:mask(data[name+'_p'], data[name+'_d'], data[name+'_status']) for name in arms}
    quota = min(int(m.sum()) for m in masks.values())
    order = {s:np.random.Generator(np.random.PCG64(s)).permutation(ref.shape[0]*ref.shape[1])
             for s in score.SEEDS}
    for arm in arms:
        p,d,stack = [data[arm+'_'+k] for k in ('p','d','stack')]
        m = masks[arm]
        edges = score._incidence(pts,tree,p,d,origin[::-1],(origin+ct.shape-1)[::-1])
        selector = {'all':m.ravel()}
        for s,x in order.items():
            sel = np.zeros(m.size,bool)
            sel[x[m.ravel()[x]][:quota]] = True
            selector[str(s)] = sel
        for key,keep in selector.items():
            use = np.tile(keep,len(score.OFFSETS))
            estimates,distance = score._decode(edges,stack.ravel(),use)
            counts = {k+'5':int(np.sum(np.abs(a-truth)<=5)) for k,a in estimates.items()}
            yield dict(**window,arm=arm,selection=key,profiles=int(keep.sum()),
                       gained=int((m&~masks['A01']).sum()),lost=int((~m&masks['A01']).sum()),
                       covered=int(np.isfinite(estimates['idw']).sum()),targets=len(pts),
                       **counts)

def main(src,dst):
    manifest = json.loads((src/'handoff.json').read_text())
    with dst.open('x',newline='') as out:
        writer=None
        for window in manifest['windows']:
            if not window['has_ct']:continue
            with np.load(src/'ct'/(window['window']+'.npz'),allow_pickle=False) as data:
                for row in rows(data,window,manifest['arms']):
                    if writer is None:
                        writer=csv.DictWriter(out,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
            out.flush()
            print(window['window'],flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
