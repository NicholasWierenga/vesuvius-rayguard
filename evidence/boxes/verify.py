"""Check input TIFF hashes, independently enumerate native anchors and compare results."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
TABLES = HERE/"tables"


def read_csv(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def require(test, message):
    if not test:
        raise ValueError(message)


def check_exports(root, plan):
    index=read_csv(root/"operator.csv")
    expected={(name,mode) for name in plan for mode in ("bicubic","linear","guard","preserve")}
    require(len(index)==100 and len(plan)==25,"expected 100 exports")
    for rec in index:
        key=rec["id"]+"-"+rec["window"]
        expected.remove((key,rec["mode"]))
        folder=root/key/rec["mode"]
        status=tifffile.imread(folder/"status.tif")
        h=hashlib.sha256()
        layers=sorted((folder/"layers").glob("*.tif"))
        for p in layers:
            h.update(tifffile.imread(p).tobytes())
        h.update(status.tobytes())
        require(len(layers)==28 and h.hexdigest()==rec["pixels_status_sha256"],
                f"operator pixel/status hash mismatch for {key} {rec['mode']}")
        if rec["mode"]!="bicubic":
            continue
        # Independently use the exported integer status pages in place of
        # geometric limits. Exhaustive ranking also checks the tie breaker.
        entry=plan[key]
        if rec["window"]!="control":
            warning=(status==1).sum(0)
            count,_,i,j=min((-int(warning[y-4:y+5,x-4:x+5].sum()),(y-40)**2+(x-40)**2,y,x)
                            for y in range(20,60) for x in range(20,60))
            require(entry["warnings"]==-count,"wrong native warning count")
        else:
            i,j=40,40
        require((entry["row"],entry["column"])==(i,j),"wrong anchor")
        with np.load(folder/"geometry.npz",allow_pickle=False) as g:
            start=np.rint(g["xyz"][i,j]).astype(int)-12
        require(start.tolist()+[24,24,24]==entry["box"],"wrong box")


def compare(actual, expected):
    require(len(actual)==len(expected),"unexpected number of rows")
    for n,(a,b) in enumerate(zip(actual,expected)):
        require(a.keys()==b.keys(),"changed fields")
        for key,text in a.items():
            if text==b[key]:
                continue
            try:
                equal=math.isclose(float(text),float(b[key]),rel_tol=0,abs_tol=1e-8)
            except ValueError:
                equal=False
            require(equal,f"row {n} {key} differs from the reference")


def verify(exports, run):
    plan=json.loads((run/"boxes.json").read_text())
    require(plan==json.loads((TABLES/"boxes.json").read_text()),"different boxes")
    check_exports(exports,plan)
    scores=read_csv(run/"results.csv")
    compare(scores,read_csv(TABLES/"results.csv"))
    compare(read_csv(run/"summary.csv"),read_csv(TABLES/"summary.csv"))
    require(len(scores)==250,"incomplete score table")
    for row in scores:
        require(0<=int(row["within_2"])<=int(row["within_5"])<=int(row["within_10"])
                <=int(row["covered"])<=int(row["total"])==13824,"inconsistent counts")
        require(0<int(row["common_n"])<=int(row["covered"]),"inconsistent common support")
        twin=next(t for t in scores if all(t[k]==row[k] for k in ("window","arm","id"))
                  and t["method"]!=row["method"])
        for k in ("covered","common_n","contrast_edges"):
            require(twin[k]==row[k],"decoder changed target set")
    print("Verified 100 pixel/status hashes, 25 native anchors and 250 rows against the reference.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    verify(args.exports,args.run)
