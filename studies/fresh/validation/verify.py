"""Offline confirmation of the frozen physical CT-box replay.

Usage: python validation/verify.py WORK/fidelity WORK/run-1 NEW_OUTPUT
No volume, calibration, method dictionary or precomputed score file is read.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from statistics import mean
from types import ModuleType

for _var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[_var]="1"

import numpy as np

REFERENCE = "fba6109b8c426ba3fb6f2c0a8c4d28a3b0bdd3b0a26ac46c0c0f44d2cb86c7f4"
MODES = ("positive","matched")
SEEDS = ("17","83","241")


def require(test,reason):
    if not test:
        raise ValueError(reason)


def canonical(obj):
    text=json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)
    return hashlib.sha256((text+"\n").encode("utf-8")).hexdigest()


def frozen(path,digest):
    """Load exactly the checked source, without a module search or .pyc fallback."""
    source=path.read_bytes().replace(b"\r\n",b"\n")
    require(hashlib.sha256(source).hexdigest()==digest,f"changed source: {path.name}")
    module=ModuleType("_box_"+path.stem)
    module.__file__=str(path)
    exec(compile(source,str(path),"exec"),module.__dict__)
    return module


def rescore(file,arms,evaluate):
    with np.load(file,allow_pickle=False) as src:
        names={"ct","origin","native","offsets"}
        names.update(f"{a}_{tag}" for a in arms for tag in ("p","d","stack","status"))
        require(set(src.files)==names and len(src.files)==len(names),"unexpected handoff schema")
        fields={a:tuple(src[f"{a}_{tag}"] for tag in ("p","d","stack","status")) for a in arms}
        record=evaluate(src["ct"],src["origin"],src["native"],src["offsets"],fields)
        counts=np.array([np.count_nonzero(v[3]==3,axis=(1,2)) for v in fields.values()])
        require(record["targets"]==24**3 and record["requested_per_layer"]==[128**2]*28,
                "unexpected panel shape")
        require(record["matched_per_layer"]==counts.min(axis=0).tolist(),"wrong per-layer quota")
        for i,a in enumerate(arms):
            v=record["arms"][a]
            require(v["positive_per_layer"]==counts[i].tolist(),"incorrect eligibility")
            for decoder in ("idw","nearest"):
                for field in ("within_2","within_5","within_10"):
                    trials=[v["seeds"][seed][decoder][field] for seed in SEEDS]
                    require(math.isclose(v["matched"][decoder][field],mean(trials),abs_tol=1e-9),
                            "matched score differs from seed counts")
    return record


def numerator(row,arm,mode,decoder):
    """Use integer seed sums to independently count paired ties and losses."""
    d=row["arms"][arm]
    if mode=="positive":
        return d["positive"][decoder]["within_5"]
    return sum(d["seeds"][s][decoder]["within_5"] for s in SEEDS)


def checks(records,summary,arms):
    """Derive differences and mesh sensitivity from individual window counts."""
    for group,mode in itertools.product(("bend","control"),MODES):
        rows=[r for r in records if r["group"]==group]
        meshes=sorted({r["mesh"] for r in rows})
        scale=1 if mode=="positive" else len(SEEDS)
        for a,b in itertools.permutations(arms,2):
            reference=summary[group]["all"]["paired"][a][b][mode]

            def compare(decoder):
                diff=[numerator(r,a,mode,decoder)-numerator(r,b,mode,decoder) for r in rows]
                effects={m:mean(100*x/(scale*r["targets"]) for x,r in zip(diff,rows)
                                if r["mesh"]==m) for m in meshes}
                return diff,effects

            delta,pp=compare("idw")
            nearest,near_pp=compare("nearest")
            totals=dict(delta=sum(delta)/scale,pp=mean(pp.values()),wins=sum(d>0 for d in delta),
                        ties=sum(d==0 for d in delta),losses=sum(d<0 for d in delta),
                        worst_delta=min(delta)/scale,nearest_pp=mean(near_pp.values()))
            for k,v in totals.items():
                require(math.isclose(v,reference[k],abs_tol=1e-9,rel_tol=0),
                        f"paired check failed: {a}, {b}, {k}")
            for mesh in meshes:
                m=summary[group]["by_mesh"][mesh]["paired"][a][b][mode]
                require(math.isclose(pp[mesh],m["pp"],abs_tol=1e-9,rel_tol=0),
                        "per-mesh gain mismatch")
            omit={m:mean(v for k,v in pp.items() if k!=m) for m in meshes}
            yield dict(group=group,mode=mode,arm=a,comparator=b,windows=len(rows),**totals,
                       nearest_delta=sum(nearest)/scale,omit_min_pp=min(omit.values()),
                       omit_max_pp=max(omit.values()),**{m+"_pp":pp[m] for m in meshes},
                       **{"omit_"+m+"_pp":omit[m] for m in meshes})


def verify(fidelity,opened,out):
    if out.exists():
        raise FileExistsError("choose a new output directory")
    lock=json.loads(Path(__file__).with_name("reference.json").read_text(encoding="utf-8"))
    require(canonical(lock)==REFERENCE,"changed reference manifest")
    score=frozen(fidelity/"score.py",lock["source_lf"]["score.py"])
    aggregate=frozen(fidelity/"aggregate.py",lock["source_lf"]["aggregate.py"])
    handoff=json.loads((opened/"handoff.json").read_text(encoding="utf-8"))
    require(canonical(handoff)==lock["handoff"],"changed panel membership or masked identifiers")
    arms=handoff["arms"]
    eligible=[r for r in handoff["windows"] if r["has_ct"]]
    require(sorted(r["window"] for r in eligible)==sorted(lock["windows"]),"changed eligibility")
    records=[]
    for r in eligible:
        w=r["window"]
        result=rescore(opened/"ct"/(w+".npz"),arms,score.evaluate)
        result.update({k:r[k] for k in ("mesh","window","group")})
        require(canonical(result)==lock["windows"][w],f"window score digest differs: {w}")
        records.append(result)
        print(w,"verified",flush=True)
    full=aggregate.aggregate(records)
    digest=canonical(full)
    require(digest==lock["aggregate"],"aggregate score digest differs")
    pairs=list(checks(records,full,arms))
    report=dict(aggregate_sha256=digest,verified_windows=len(records),methods=len(arms),
                excluded_geometry_only=[r["window"] for r in handoff["windows"] if not r["has_ct"]],
                ordered_paired_checks=len(pairs),groups={})
    for group,summary in full.items():
        panel=summary["all"]
        report["groups"][group]=dict(windows=panel["windows"],targets=panel["targets"],
                                     matched_samples_per_seed=panel["matched_samples"])
    out.mkdir(parents=True)
    with (out/"sensitivity.csv").open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(pairs[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)
    text=json.dumps(report,sort_keys=True,indent=2)
    (out/"verification.json").write_text(text+"\n",encoding="utf-8")
    print(text)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fidelity",type=Path,help="directory containing frozen score.py and aggregate.py")
    parser.add_argument("opened",type=Path,help="directory containing handoff.json and ct/*.npz")
    parser.add_argument("out",type=Path,help="new output directory for numeric comparisons")
    args=parser.parse_args()
    verify(args.fidelity,args.opened,args.out)
