"""Replay a PHerc. 343 development crop and independently check the output TIFFs.

Use the pinned development cache. No network. This command creates local CT
files in the requested directory. It prints only aggregate measurements.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
import tifffile

from evidence import crops, data
from evidence.fidelity.replay import readonly
from rayguard.backproject import backproject
from rayguard.grid import Grid
from rayguard.render import render


ROI = (4760,960,80,80)


def check(export, out, ct, origin):
    """Independent gather via a KD-tree, with no dependence on scatter order."""
    meta = json.loads((out/"registration.json").read_text())
    arrays = {name:tifffile.imread(out/(name+".tif")) for name in
              ("values","distance","source_index","coverage","support_count")}
    shape = tuple(meta["shape_zyx"])
    for a in arrays.values():
        np.testing.assert_equal(a.shape,shape)
    start = np.asarray(meta["origin_xyz"])
    q = np.indices(shape).reshape(3,-1).T[:,::-1]+start
    with np.load(export/"geometry.npz",allow_pickle=False) as f:
        p,d,t = f["xyz"],f["direction"],f["offsets"]
        sites = p + d*t[:,None,None,None]
        status = tifffile.imread(export/"status.tif")
        allowed = status == 3
        layer_ids = np.arange(len(t))
        allowed &= np.isin(layer_ids,meta["selected_layers"])[:,None,None]
        for i,offset in enumerate(t):
            allowed[i] &= f["valid"] & (f["limits"][...,int(offset>=0)]>abs(float(offset)))
    files = sorted((export/"layers").glob("*.tif"))
    samples = np.stack([tifffile.imread(a) for a in files])
    points = sites[allowed].astype(float)
    tree = cKDTree(points)
    nearest = tree.query(q,workers=1)[0]
    radius = meta["radius_voxels"]
    counts = tree.query_ball_point(q,radius,return_length=True,workers=1)
    covered = counts > 0
    np.testing.assert_array_equal(arrays["coverage"].ravel(),covered)
    np.testing.assert_array_equal(arrays["support_count"].ravel(),counts)
    source = arrays["source_index"].ravel()
    np.testing.assert_equal(source[~covered],-1)
    ids = source[covered]
    if not ((ids >= 0) & (ids < samples.size)).all() or not allowed.ravel()[ids].all():
        raise AssertionError("unsupported or warning-valued source index")
    values = arrays["values"].ravel()
    dist = arrays["distance"].ravel()
    for field in (values,dist):
        if not np.isnan(field[~covered]).all() or not np.isfinite(field[covered]).all():
            raise AssertionError("missing or nonfinite output inconsistent with coverage")
    actual = np.linalg.norm(sites.reshape(-1,3)[ids]-q[covered],axis=1)
    np.testing.assert_allclose(actual,nearest[covered],rtol=1e-12,atol=1e-12)
    np.testing.assert_array_equal(dist[covered],nearest[covered].astype(np.float32))
    if meta["method"]=="nearest":
        np.testing.assert_array_equal(values[covered],samples.ravel()[ids])
    else:
        local_values = samples[allowed].astype(float)
        neighbors = tree.query_ball_point(q[covered],radius,workers=1)
        expected = []
        for pos,index in zip(q[covered],neighbors):
            squared = np.sum((points[index]-pos)**2,axis=1)
            if np.min(squared)==0:
                expected.append(local_values[min(i for i,s in zip(index,squared) if s==0)])
            else:
                expected.append(np.average(local_values[index],weights=1/squared))
        np.testing.assert_allclose(values[covered],expected,rtol=1e-6,atol=1e-6)
    # The source CT appears only in this final, independent comparison.
    xyz = q[covered]-origin[::-1]
    truth = ct[tuple(xyz.T[::-1])].astype(float)
    if int(covered.sum()) != meta["covered"] or int((~covered).sum()) != meta["missing"]:
        raise AssertionError("incorrect metadata coverage")
    return dict(covered=int(covered.sum()),total=len(covered),
                coverage=float(covered.mean()),mae=float(abs(values[covered]-truth).mean()),
                max_distance=float(actual.max()),source_status_violations=0)


def demo(cache, out):
    if out.exists():
        raise FileExistsError(out)
    with patch.object(data,"fetch",readonly),patch.object(crops,"fetch",readonly):
        grid = Grid.read(data.mesh(cache,"0343"))
        ct,origin = crops.crop(cache,"0343",grid,ROI)
    export = out/"render"
    render(grid,ct,ROI,export,mode="preserve",origin=origin,source=dict(sample="0343"))
    with np.load(export/"geometry.npz",allow_pickle=False) as f:
        center_xyz = np.rint(f["xyz"][40,40]).astype(int)
    box = [*map(int,center_xyz-16),32,32,32]
    result = dict(sample="0343",roi_xywh=ROI,box_xyz_size=box)
    for name,method,depth in [("nearest","nearest",None),("idw","idw",None),
                              ("slab","nearest",(-6.,6.))]:
        dest = out/name
        backproject(export,dest,box,method=method,depth=depth)
        result[name] = check(export,dest,ct,origin)
    (out/"checks.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    print(json.dumps(demo(args.cache,args.out),indent=2))
