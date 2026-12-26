"""Pack complete source profiles while independently checking their endpoint geometry."""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from .endpoint import rounded_endpoint_flags


def endpoint_pixels(bits):
    """Flag every vertex incident to any failed endpoint triangle."""
    h,w = bits.shape
    warn = np.zeros((h,w), bool)
    corners = ((0,0),(0,1),(1,1),(1,0))
    for i in range(4):
        failure = (bits[:-1,:-1] & (1 << i)) != 0
        for k in (i-1,i,(i+1)%4):
            y,x = corners[k]
            warn[y:y+h-1,x:x+w-1] |= failure
    return warn


def extract(folder, target, min_gap=.25):
    """Pack eligible [row, column] profiles. The input stack always stays intact."""
    folder,target = Path(folder),Path(target)
    if not np.isfinite(min_gap) or min_gap<0:
        raise ValueError('Need a finite nonnegative gap in voxels')
    if target.suffix != '.npz' or target.exists():
        raise ValueError('Choose a new .npz output path')
    report=json.loads((folder/'render.json').read_text())
    x,y,w,h = report['roi_xywh']
    if h*w>4_194_304 or h*w*len(report['offsets_along_geometric_normal_voxels']) > 128_000_000:
        raise ValueError('Use a smaller export. Profile packing is in memory.')
    with np.load(folder/'geometry.npz',allow_pickle=False) as data:
        p,d,valid,t=[data[k] for k in ('xyz','direction','valid','offsets')]
    if (p.shape!=(h,w,3) or d.shape!=p.shape or valid.shape!=(h,w) or valid.dtype!=bool or
            not np.isfinite(p).all() or not np.isfinite(d).all() or
            not np.array_equal(t,report['offsets_along_geometric_normal_voxels'])):
        raise ValueError('Inconsistent export geometry or offsets')
    status=tifffile.imread(folder/'status.tif')
    if status.shape!=(len(t),h,w) or not np.isin(status,[0,1,3]).all():
        raise ValueError('Inconsistent status mask')
    # Bit 0: incomplete. Bit 1: edge too short. Bit 2: rounded endpoint.
    reject=(~valid | (status!=3).any(axis=0)).astype('u1')
    for k,z in enumerate(t):
        xyz=p+z*d
        ok=(status[k]!=0) & valid
        for axis in (0,1):
            a,b=(np.s_[:-1,:],np.s_[1:,:]) if axis==0 else (np.s_[:,:-1],np.s_[:,1:])
            delta=xyz[a].astype(float)-xyz[b]
            close=(np.einsum('...i,...i->...',delta,delta)<min_gap**2) & ok[a] & ok[b]
            reject[a] |= 2*close.astype('u1')
            reject[b] |= 2*close.astype('u1')
    endpoints=rounded_endpoint_flags(p,d,t,valid)
    reject |= 4*endpoint_pixels(endpoints[0]|endpoints[1]).astype('u1')
    keep=reject==0
    iy,ix=np.nonzero(keep)
    dtype=np.dtype(report['dtype'])
    if dtype not in (np.uint8,np.uint16):
        raise ValueError('Expected integer source layers')
    values=np.empty((len(iy),len(t)),dtype)
    digits=max(2,len(str(len(t)-1)))
    for k in range(len(t)):
        plane=tifffile.imread(folder/'layers'/f'{k:0{digits}d}.tif')
        if plane.dtype!=dtype or plane.shape!=(h,w):
            raise ValueError('Unexpected layer shape or type')
        values[:,k]=plane[keep]
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as f:
        np.savez_compressed(f, intensity=values, canvas_yx=np.column_stack((iy+y,ix+x)),
                            xyz=p[keep], direction=d[keep], offsets=t, rejection_bits=reject,
                            endpoint_bits=endpoints, min_gap_voxels=float(min_gap),
                            render_metadata=json.dumps(report))
    return dict(profiles=int(h*w),complete=int(((reject&1)==0).sum()),
                complete_spaced=int(((reject&3)==0).sum()), accepted=int(keep.sum()),
                endpoint_excluded_among_complete=int(((reject&5)==4).sum()))


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--min-gap',type=float,default=.25)
    args=ap.parse_args()
    print(json.dumps(extract(args.folder,args.output,args.min_gap),indent=2))
