"""Paired box-level counts. Every comparison uses the same signed-off targets."""
import csv
from itertools import product
from pathlib import Path
from statistics import mean
import sys


def summarize(folder):
    records=list(csv.DictReader((folder/"results.csv").open(encoding="utf-8")))
    if len(records)!=250:
        raise ValueError("incomplete results")
    arms=("bicubic","linear","gauss10_rollback","guard","preserve")
    summary=[]
    for group,method in product(("bend","control"),("idw","nearest")):
        table={(r["id"],r["window"],r["arm"]):r for r in records
               if r["method"]==method and (r["window"]=="control")== (group=="control")}
        pairs=sorted({(key,w) for key,w,_ in table})
        if len(pairs)!=(5 if group=="control" else 20):
            raise ValueError("missing windows")
        for a in arms:
            def values(arm,k):
                return [float(table[key,w,arm][k]) for key,w in pairs]
            def total(arm,k):
                return int(sum(values(arm,k)))
            n=total(a,"total")
            if n!=13824*len(pairs):
                raise ValueError("changed target count")
            record=dict(group=group,method=method,arm=a,total=n,covered=total(a,"covered"),
                        **{f"within_{t}":total(a,f"within_{t}") for t in (2,5,10)},
                        success_pct=100*total(a,"within_5")/n,
                        common=total(a,"common_n"), common_mae=mean(values(a,"common_mae")),
                        high_contrast_edges=total(a,"contrast_edges"),
                        contrast_mae=mean(values(a,"contrast_mae")))
            for b in ("bicubic","gauss10_rollback","guard"):
                diff=[int(x-y) for x,y in zip(values(a,"within_5"),values(b,"within_5"))]
                record.update({f"{b}_delta":sum(diff),f"{b}_pp":100*sum(diff)/n,
                               f"{b}_wins":sum(d>0 for d in diff),f"{b}_ties":sum(d==0 for d in diff),
                               f"{b}_losses":sum(d<0 for d in diff),f"{b}_worst":min(diff),
                               f"{b}_worst_patch":"-".join(pairs[diff.index(min(diff))])})
            summary.append(record)
    with (folder/"summary.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    for r in summary:
        print(r["group"],r["method"],r["arm"],*(round(r[k],5) if isinstance(r[k],float) else r[k] for k in list(r)[3:-7]))


if __name__=="__main__":
    summarize(Path(sys.argv[1]))
