"""Export one measured replay arm with the frozen profile packer and old-row mapping."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
import tifffile


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def export(work,output,window,arm,run="run-1"):
    work,output=Path(work).resolve(),Path(output).resolve()
    if output.exists():
        raise FileExistsError("Choose a new output path")
    if Path(run).name!=run or not run.startswith("run-") or not run[4:].isdigit():
        raise ValueError("Expected a numbered run directory")
    folder=work/run
    keys=load(folder/"dictionary.json")
    if arm not in keys["arms"] or window not in keys["windows"]:
        raise ValueError("Unknown arm or window")
    if not any(x["window"]==window and x["has_ct"] for x in load(folder/"handoff.json")["windows"]):
        raise ValueError("Geometry-only window. Missing chunks cannot supply measured profiles.")
    source,level=keys["windows"][window].split("-",1)
    region=next(x for x in load(work/"lock"/"selection.json")["meshes"] if x["alias"]==source)
    box=region["chosen"][level]["box"]
    x,y,w,h=box
    dataset=next(x for x in load(work/"lock"/"cohort.json")["rows"] if x["alias"]==source)
    rel="ct/"+window+".npz"
    if hashlib.sha256((folder/rel).read_bytes()).hexdigest()!=load(folder/"manifest.json")["fixtures"][rel]:
        raise ValueError("Replay fixture changed")
    sys.path[:0]=[str(work/"active"),str(work/"fidelity"),str(Path(__file__).resolve().parent/"profiles")]
    from rayguard.profiles import extract
    from packscore import mask
    ref=keys["arms"]["bicubic"]
    tag=keys["arms"][arm]
    with np.load(folder/rel,allow_pickle=False) as f:
        p,d,stack,status=[f[tag+"_"+k] for k in ("p","d","stack","status")]
        p0,d0,before=[f[ref+"_"+k] for k in ("p","d","status")]
        offsets=f["offsets"]
    if stack.shape!=(len(offsets),h,w):
        raise ValueError("ROI mismatch")
    old=mask(p0,d0,before)
    new=mask(p,d,status)
    expected=int(old.sum())
    old_order=np.full((h,w),-1,np.int32)
    old_order[old]=np.arange(expected,dtype=np.int32)
    new_order=np.full((h,w),-1,np.int32)
    new_order[new]=np.arange(int(new.sum()),dtype=np.int32)
    names=dict(arm=arm,window=window,segment=dataset["mesh"],ct=dataset["volume"],
               source_license="CC BY-NC 4.0",source_credit="Giorgio Angelotti et al., Vesuvius Challenge",
               roi_xywh=box,dtype=str(stack.dtype),offsets_along_geometric_normal_voxels=offsets.tolist())
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent,prefix=".profiles-") as tmp:
        staging=Path(tmp)
        layers=staging/"layers"
        layers.mkdir()
        dest=staging/"export"
        dest.mkdir()
        for k,z in enumerate(stack):
            tifffile.imwrite(layers/f"{k:02d}.tif",z,photometric="minisblack")
        tifffile.imwrite(staging/"status.tif",status,photometric="minisblack")
        np.savez(staging/"geometry.npz",xyz=p,direction=d,valid=np.ones_like(new),offsets=offsets)
        (staging/"render.json").write_text(json.dumps(names),encoding="utf8")
        counts=extract(staging,dest/"profiles.npz")
        ij=np.column_stack(np.nonzero(new))+(y,x)
        with np.load(dest/"profiles.npz",allow_pickle=False) as f:
            for k,q in [("canvas_yx",ij),("xyz",p[new]),("direction",d[new]),
                        ("intensity",stack[:,new].T),("rejection_bits",None)]:
                ok=np.array_equal(f[k],q) if q is not None else np.array_equal(f[k]==0,new)
                if not ok:
                    raise ValueError("Frozen profile export disagrees with geometry or measurements")
        np.savez_compressed(dest/"index.npz",old_to_new=new_order[old],new_to_old=old_order[new])
        info=dict(**names,**counts,prior_accepted=expected,added=int((new&~old).sum()),
                  dropped=int((old&~new).sum()),all_centers_unchanged=bool(np.array_equal(p,p0)),
                  source_field="Profiles at retained indices may have changed directions and values.")
        (dest/"summary.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
        if output.exists():
            raise FileExistsError(output)
        dest.rename(output)
    return info


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--window",default="W01")
    ap.add_argument("--arm",default="spaced")
    ap.add_argument("--run",default="run-1")
    print(json.dumps(export(**vars(ap.parse_args())),indent=2))
