"""Post hoc stronger Gaussian controls on the existing physical boxes.

Requires the frozen local input cache and retained four-mode operator exports.
Each alternative is rendered to a temporary TIFF stack with its own sidecars,
then decoded by the production backprojector. No network access is needed.
"""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter

from evidence.ablate import reject
from evidence.boxes import physical_boxes as boxes
from evidence.boxes.verify import check_exports
from evidence.holdout import replay_study as study
from evidence.methods import capped
from rayguard.backproject import backproject
from rayguard.grid import unit
from rayguard.guard import check
from rayguard.render import render

TABLES = Path(boxes.__file__).resolve().parent / "tables"
ARMS = (*boxes.MODES, "gauss10_sequential", "gauss10")


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def geometry(folder):
    with np.load(folder/"geometry.npz", allow_pickle=False) as f:
        p, d, v, bits = f["xyz"], f["direction"], f["valid"], f["after"]
        if not v.all() or not np.array_equal(f["offsets"], np.arange(28)-13.5):
            raise ValueError("changed pixel support or depth sampling")
        verified = check(p,d,v,13.5)[0]
        if not np.array_equal(verified,bits):
            raise ValueError("geometry differs from the current prism check")
    return p,d,v,bits


def gaussian_export(mode, dest, native, smooth, box, canvas, ct, origin):
    p,n,v,flags = native
    if mode == "gauss10":
        chosen = smooth
    elif mode in ("gauss10_sequential","gauss10_rollback"):
        chosen = reject(p,n,smooth,flags,v,simultaneous=mode=="gauss10_rollback")
    else:
        raise ValueError("unknown control")

    class PreparedRaster:
        size = canvas
        def rays(self, roi, arm):
            return p,chosen,v

    render(PreparedRaster(),ct,box,dest,origin=origin,mode=mode)


def score(folder, dest, record, truth, native):
    p,d,v,bits = geometry(folder)
    base,_,_,before = native
    metadata = json.loads((folder/"render.json").read_text())
    if metadata["supported_samples"] != 28*80*80:
        raise ValueError("incomplete input CT support")
    if metadata["mode"] != "linear" and not np.array_equal(p,base):
        raise ValueError("unexpected displacement")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Incomplete coverage:.*",category=RuntimeWarning)
        backproject(folder,dest,record["box"],method="idw",radius=1.)
    pred,valid = boxes.read_crop(dest)
    err = abs(pred-truth)
    new = bits & ~before
    return dict(total=truth.size,covered=int(valid.sum()),
                **{f"within_{t}":int(np.sum(valid & (err<=t))) for t in (2,5,10)},
                cells=int(np.count_nonzero(bits)),
                new_cells=int(np.sum((bits!=0) & (before==0))),
                new_triangle_sites=int(np.count_nonzero(new)),
                new_triangles=sum(int(np.count_nonzero(new & (1<<i))) for i in range(4)))


def summarize(rows):
    groups = []
    for group in ("bend","control"):
        subset = [r for r in rows if (r["window"]=="control")== (group=="control")]
        keys = sorted({r["id"] for r in subset})
        for arm in ARMS:
            data = [r for r in subset if r["arm"]==arm]
            delta = [r["guard_minus_arm"] for r in data]
            worst = data[delta.index(min(delta))]
            total = sum(r["total"] for r in data)
            fields = ("total","covered","within_2","within_5","within_10","cells",
                      "new_cells","new_triangle_sites","new_triangles")
            groups.append(dict(group=group, arm=arm,
                               **{k:sum(r[k] for r in data) for k in fields},
                               guard_minus_arm=sum(delta),guard_pp=100*sum(delta)/total,
                               guard_wins=sum(x>0 for x in delta),ties=sum(x==0 for x in delta),
                               guard_losses=sum(x<0 for x in delta),
                               worst_delta=min(delta),
                               worst_patch=worst["id"]+"-"+worst["window"] if min(delta)<0 else "",
                               **{f"delta_{k}":sum(r["guard_minus_arm"] for r in data if r["id"]==k)
                                  for k in keys}))
    return groups


def replay(cache, exports, out):
    sources = {r["id"]:r for r in boxes.lock("sources.json",study.SOURCES)["selected"]}
    selection = boxes.lock("selection.json",study.SELECTION)
    hashes = boxes.lock("objects.json",study.OBJECTS)["ct"]
    plan = json.loads((TABLES/"boxes.json").read_text())
    with (TABLES/"results.csv").open(encoding="utf-8",newline="") as f:
        frozen = {(r["id"],r["window"],r["arm"]):r for r in csv.DictReader(f)
                  if r["method"]=="idw"}
    check_exports(exports,plan)
    out.mkdir(parents=True,exist_ok=False)
    rows = []
    for name,record in plan.items():
        key,window = record["id"],record["window"]
        patch = selection["selections"][key]["kept"][window]
        ct,origin = boxes.crop(cache,sources[key],patch,hashes)
        start = np.array(record["box"][:3])[::-1]-origin
        truth = ct[tuple(map(slice,start,start+24))].astype(float)
        if truth.shape != (24,24,24):
            raise ValueError("truncated physical box")
        root = exports/name
        info = json.loads((root/"bicubic"/"render.json").read_text())
        native = geometry(root/"bicubic")
        n = native[1]
        smooth = capped(n,unit(gaussian_filter(n,(10,10,0))))
        current = {}
        with TemporaryDirectory(dir=out) as tmp:
            for mode in ARMS:
                src = root/mode
                if mode.startswith("gauss"):
                    src = Path(tmp)/mode
                    gaussian_export(mode,src,native,smooth,patch["box"],info["canvas_wh"],ct,origin)
                fields = score(src,Path(tmp)/(mode+"-box"),record,truth,native)
                if mode in boxes.MODES:
                    reference = frozen[key,window,mode]
                    for k in ("covered","within_2","within_5","within_10"):
                        if fields[k] != int(reference[k]):
                            raise ValueError(f"frozen measurement changed: {name} {mode} {k}")
                if mode in ("guard","preserve","gauss10_rollback","gauss10_sequential"):
                    if fields["new_triangles"]:
                        raise ValueError(f"new failing triangle for constrained mode {mode}")
                current[mode] = dict(id=key,window=window,arm=mode,**fields)
        for row in current.values():
            row["guard_minus_arm"] = current["guard"]["within_5"] - row["within_5"]
            rows.append(row)
        print(name,flush=True)
    if len(rows)!=175:
        raise ValueError("expected all 25 windows and seven arms")
    write(out/"gaussian_windows.csv",rows)
    write(out/"gaussian_summary.csv",summarize(rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",type=Path)
    parser.add_argument("exports",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    replay(args.inputs,args.exports,args.out)
