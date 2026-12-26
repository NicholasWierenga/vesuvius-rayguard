"""Score local CT-box recovery from real operator exports, with no downloads."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter
import tifffile

from evidence.ablate import reject
from evidence.methods import capped
from evidence.holdout import replay_study as study
from rayguard.backproject import backproject
from rayguard.grid import unit
from rayguard.guard import check
from rayguard.render import render

MODES = ("bicubic", "linear", "guard", "preserve", "gauss10_rollback")


def lock(name, digest):
    raw = (study.HERE/"lock"/name).read_bytes()
    if study.sha(raw) != digest:
        lines = raw.replace(b"\r\n",b"\n").split(b"\n")
        endings = json.loads((study.HERE/"line_endings.json").read_text())
        for i in endings.get("lock/"+name,[]):
            lines[i] += b"\r"
        raw = b"\n".join(lines)
    if study.sha(raw) != digest:
        raise ValueError(f"changed study lock {name}")
    return json.loads(raw)


def freeze(exports, selection):
    plan = {}
    centers = np.indices((40,40)).reshape(2,-1).T + 20
    for key, choices in selection["selections"].items():
        for label, patch in choices["kept"].items():
            name = f"{key}-{label}"
            base = exports/name/"bicubic"
            with np.load(base/"geometry.npz",allow_pickle=False) as g:
                p, limits, offsets = g["xyz"], g["limits"], g["offsets"]
                if not g["valid"].all() or p.shape != (80,80,3):
                    raise ValueError("incomplete ground plane")
            count = np.sum([abs(float(t)) >= limits[...,int(t>=0)] for t in offsets],axis=0)
            neighborhoods = np.lib.stride_tricks.sliding_window_view(count,(9,9)).sum(axis=(-2,-1))
            score = neighborhoods[centers[:,0]-4,centers[:,1]-4]
            winner = np.lexsort((centers[:,1],centers[:,0],((centers-40)**2).sum(1),-score))[0]
            y,x = (40,40) if label=="control" else map(int,centers[winner])
            lo = np.rint(p[y,x]).astype(int)-12
            if (lo[::-1]<patch["start"]).any() or (lo[::-1]+24>patch["end"]).any():
                raise ValueError("requested CT box truncated")
            plan[name] = dict(id=key,window=label,row=y,column=x,
                              warnings=int(neighborhoods[y-4,x-4]),
                              box=[*lo.tolist(),24,24,24])
    if len(plan)!=25:
        raise ValueError("incomplete study")
    return plan


def crop(cache, source, patch, hashes):
    lo,hi = map(np.asarray,(patch["start"],patch["end"]))
    ct = np.empty(hi-lo, np.uint8)
    filled = np.zeros(ct.shape, bool)
    for index in patch["chunks"]:
        path = source["volume"] + "/".join(map(str,index))
        b = (cache/path).read_bytes()
        if study.sha(b) != hashes[path]:
            raise ValueError("unverified CT chunk")
        tile = np.frombuffer(b,np.uint8).reshape(128,128,128)
        origin = np.asarray(index)*128
        a,b = np.maximum(lo,origin),np.minimum(hi,origin+128)
        sl = tuple(map(slice,a-lo,b-lo))
        ct[sl] = tile[tuple(map(slice,a-origin,b-origin))]
        filled[sl] = True
    if not filled.all():
        raise ValueError("hole in CT coverage")
    return ct,lo


def gaussian(base, dest, box, ct, origin):
    with np.load(base/"bicubic"/"geometry.npz",allow_pickle=False) as g:
        p,n,v = g["xyz"],g["direction"],g["valid"]
    flags = check(p,n,v,13.5)[0]
    initial = capped(n,unit(gaussian_filter(n,(10,10,0))))
    d = reject(p,n,initial,flags,v,simultaneous=True)
    if np.any(check(p,d,v,13.5)[0] & ~flags):
        raise ValueError("rollback left a new triangle failure")
    info = json.loads((base/"bicubic"/"render.json").read_text())
    class Raster:
        size = info["canvas_wh"]
        def rays(self,roi,mode):
            return p,d,v
    render(Raster(),ct,box,dest,origin=origin,mode="gauss10_rollback")


def read_crop(path):
    estimate = tifffile.imread(path/"values.tif")
    ok = tifffile.imread(path/"coverage.tif")>0
    distance = tifffile.imread(path/"distance.tif")
    if not (np.isfinite(estimate[ok]).all() and np.isnan(estimate[~ok]).all()
            and np.isfinite(distance[ok]).all() and (distance[ok] <= 1).all()):
        raise ValueError("invalid support or intensity")
    return estimate.astype(float),ok


def metrics(values,ok,truth,common):
    error = values-truth
    edge_error = 0.
    edges = 0
    for axis in range(3):
        mask = np.diff(common.astype(np.int8),axis=axis)==0
        mask &= np.take(common,range(23),axis=axis)
        mask &= np.abs(np.diff(truth,axis=axis))>=10
        edge_error += np.abs(np.diff(error,axis=axis)[mask]).sum()
        edges += int(mask.sum())
    return dict(total=truth.size,covered=int(ok.sum()),
                **{f"within_{tol}":int(np.sum(ok & (abs(error)<=tol))) for tol in (2,5,10)},
                common_n=int(common.sum()),common_mae=float(abs(error[common]).mean()) if common.any() else None,
                contrast_edges=edges,contrast_mae=float(edge_error/edges) if edges else None)


def evaluate(cache,exports,out):
    sources = {r["id"]:r for r in lock("sources.json",study.SOURCES)["selected"]}
    selection = lock("selection.json",study.SELECTION)
    hashes = lock("objects.json",study.OBJECTS)["ct"]
    plan = freeze(exports,selection)
    out.mkdir(exist_ok=False,parents=True)
    (out/"boxes.json").write_text(json.dumps(plan,indent=2)+"\n",encoding="utf-8")
    print("Frozen boxes",study.sha((out/"boxes.json").read_bytes()),flush=True)
    with (out/"results.csv").open("w",newline="",encoding="utf-8") as f:
        writer = None
        for name,rec in plan.items():
            key,window = rec["id"],rec["window"]
            patch = selection["selections"][key]["kept"][window]
            ct,origin = crop(cache,sources[key],patch,hashes)
            base = exports/name
            with TemporaryDirectory(dir=out) as temp:
                tmp = Path(temp)
                gaussian(base,tmp/"gaussian",patch["box"],ct,origin)
                for method in ("idw","nearest"):
                    arrays = {}
                    for mode in MODES:
                        src = tmp/"gaussian" if mode==MODES[-1] else base/mode
                        meta = json.loads((src/"render.json").read_text())
                        if (meta["roi_xywh"]!=patch["box"] or meta["mode"]!=mode
                                or meta["supported_samples"]!=179200
                                or meta["volume_origin_zyx"]!=origin.tolist()
                                or meta["volume_shape_zyx"]!=list(ct.shape)):
                            raise ValueError("export registration mismatch")
                        dest = tmp/(method+"-"+mode)
                        with warnings.catch_warnings():
                            warnings.filterwarnings("ignore",message="Incomplete coverage:.*",category=RuntimeWarning)
                            backproject(src,dest,rec["box"],method=method)
                        arrays[mode] = read_crop(dest)
                    common = np.logical_and.reduce([v[1] for v in arrays.values()])
                    start = np.asarray(rec["box"][:3])[::-1]-origin
                    truth = ct[tuple(map(slice,start,start+24))].astype(float)
                    if truth.shape != (24,24,24):
                        raise ValueError("incorrect truth shape")
                    for mode,(values,ok) in arrays.items():
                        row = dict(id=key,window=window,method=method,arm=mode,
                                   **metrics(values,ok,truth,common))
                        if writer is None:
                            writer = csv.DictWriter(f,fieldnames=list(row),lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                    f.flush()
            print(name,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",type=Path)
    parser.add_argument("exports",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    evaluate(args.inputs,args.exports,args.out)
