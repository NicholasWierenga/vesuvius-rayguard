"""How far apart are neighboring queries, per requested depth?

Uses the four saved-method geometries in the held-out operator replay.
All distances use float32 global sample positions and float64 measurements.
"""
import argparse
import csv
from pathlib import Path

import numpy as np


def distances(q):
    return np.concatenate([np.linalg.norm(np.diff(q.astype(float),axis=i),axis=-1).ravel()
                           for i in (0,1)])


def summary(directory):
    for group in ('bend','control'):
        boxes = [p for p in sorted(directory.iterdir()) if (p/'guard').is_dir() and
                 (p.name.endswith('-control') == (group == 'control'))]
        if len(boxes) != (20 if group=='bend' else 5):
            raise ValueError('Use the complete 25-window operator output')
        for method in ('bicubic','linear','guard','preserve'):
            geometry=[]
            for box in boxes:
                with np.load(box/method/'geometry.npz',allow_pickle=False) as g:
                    if not g['valid'].all() or g['valid'].shape!=(80,80):
                        raise ValueError('Expected a complete locked patch')
                    np.testing.assert_array_equal(g['offsets'],np.arange(28)-13.5)
                    geometry.append((g['xyz'],g['direction']))
            center=np.concatenate([distances(p) for p,_ in geometry])
            for t in np.r_[np.arange(28)-13.5,0.]:
                edge=np.concatenate([distances(p+np.float32(t)*d) for p,d in geometry])
                flat=center>0
                ratio=edge[flat]/center[flat]
                lo,mid,hi=np.percentile(edge,[5,50,95])
                yield dict(group=group,method=method,depth=t,pairs=edge.size,
                           p05=lo,median=mid,p95=hi,mean=float(edge.mean()),
                           below_quarter=int((edge<.25).sum()),
                           above_one_and_half=int((edge>1.5).sum()),
                           above_two=int((edge>2).sum()),center_nonzero=int(flat.sum()),
                           compressed_half=int((ratio<.5).sum()),
                           expanded_one_and_half=int((ratio>1.5).sum()))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('exports',type=Path)
    ap.add_argument('table',type=Path)
    args=ap.parse_args()
    rows=list(summary(args.exports))
    with args.table.open('x',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
