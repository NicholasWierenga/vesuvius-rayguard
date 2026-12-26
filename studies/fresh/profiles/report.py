"""Join registered recovery, complete-profile recovery and independent geometry."""
from pathlib import Path
from statistics import mean
import argparse
import csv
import json
import math

HERE=Path(__file__).resolve().parents[1]


def read(path):
    with Path(path).open(newline="",encoding="utf8") as f:
        return list(csv.DictReader(f))


def get(rows,**key):
    found=[r for r in rows if all(r[k]==v for k,v in key.items())]
    if len(found)!=1:
        raise ValueError(f"Expected one result for {key}")
    return found[0]


def write(path,records):
    with path.open("x",newline="",encoding="utf8") as handle:
        writer=csv.DictWriter(handle,fieldnames=records[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def balanced(rows):
    distinct={x["mesh"] for x in rows}
    return mean(mean(int(r["idw5"])/int(r["targets"]) for r in rows if r["mesh"]==m)
                for m in sorted(distinct))*100


def compare(work,out):
    assignment=json.loads((work/"run-1"/"dictionary.json").read_text(encoding="utf8"))["arms"]
    tab=work/"tables-1"
    ct,geometry,wall=[read(tab/(k+".csv")) for k in ("ct","geometry","time")]
    audit=read(out/"geometry"/"summary.csv")
    packed=read(out/"profiles.csv")
    expected=read(HERE/"reference"/"ct.csv")
    geom_expected=read(HERE/"reference"/"geometry.csv")
    results=[]
    for ref in expected:
        g,name=ref["group"],ref["method"]
        data=get(ct,group=g,scope="all",method=name)
        timing=get(wall,group=g,scope="all",method=name)
        geometrical=get(geometry,group=g,scope="all",method=name)
        report=get(audit,group=g,method=assignment[name],has_ct="all")
        old=get(geom_expected,group=g,method=name)
        group=[r for r in packed if r["arm"]==assignment[name] and r["group"]==g]
        all_rows=[r for r in group if r["selection"]=="all"]
        equal=[r for r in group if r["selection"]!="all"]
        if len(all_rows)!=int(ref["n"]) or len(equal)!=3*len(all_rows):
            raise ValueError("Unequal matched profile sets")
        metrics=dict(recovered=int(data["positive_idw_within_5"]),
                    pct=float(data["positive_idw_within_5_pct"]),
                    matched_pct=float(data["matched_idw_within_5_pct"]),
                    all_status_pct=float(data["all_idw_within_5_pct"]),
                    nearest_pct=float(data["positive_nearest_within_5_pct"]),
                    contrast_pct=float(data["positive_idw_contrast_within_5_pct"]),
                    complete_packed=sum(int(r["profiles"]) for r in all_rows),
                    gained=sum(int(r["gained"]) for r in all_rows),
                    lost=sum(int(r["lost"]) for r in all_rows),
                    packed_recovered=sum(int(r["idw5"]) for r in all_rows),
                    packed_pct=balanced(all_rows),packed_matched_pct=balanced(equal))
        for key,value in metrics.items():
            if not math.isclose(value,float(ref[key]),rel_tol=0.,abs_tol=1e-6):
                raise ValueError(f"Different registered result for {g} {name} {key}")
        if int(data["integer_mismatches"]) or int(geometrical["supported_accepted"])!=metrics["complete_packed"]:
            raise ValueError("Raster or profile-mask disagreement")
        counts=dict(new_actual_triangles=report["rounded_span_new_triangles"],
                    actual_affected=report["rounded_span_cells"],rounded_whole_lost=report["rounded_full_lost"],
                    rounded_positive_lost=report["rounded_positive_to_warning"],
                    rounded_positive_gained=report["rounded_warning_to_positive"],
                    rounded_separated_lost=report["rounded_separated_lost"],
                    ideal_affected=report["model_cells"],gap_violations=geometrical["gap_violations"])
        for key,value in counts.items():
            if int(value)!=int(old[key]):
                raise ValueError(f"Different geometry for {g} {name} {key}")
        results.append(dict(group=g,arm=name,ct_windows=ref["n"],geometry_windows=old["n"],
                    **metrics,**counts,local_ms=timing["median_total_ms"],
                    local_cpu_ms=timing["median_cpu_ms"],original_ms=ref["median_wall_ms"]))
    if len(results)!=28:
        raise ValueError("Expected 14 arms in two groups")
    write(out/"comparison.csv",results)
    print("Reconciled all 28 rows against the measured reference. Local timings vary.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work",type=Path)
    ap.add_argument("out",type=Path)
    compare(**vars(ap.parse_args()))
