"""Recount screened blocks with the unchanged native render always tried first."""

import csv
from collections import defaultdict
from pathlib import Path

def recount(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        blocks = defaultdict(dict)
        for row in csv.DictReader(f):
            if row["window"] == "control":
                continue
            key = (int(row["side"]),row["mesh"],row["window"],int(row["x"]),int(row["y"]))
            method = row["method"]
            if method in blocks[key]:
                raise ValueError(f"Duplicate {method} block: {key}")
            own, origin = int(row["spaced"]), int(row["native_spaced"])
            if own not in (0,1) or origin not in (0,1):
                raise ValueError("Eligibility must be binary")
            blocks[key][method] = own, origin

    names = set(next(iter(blocks.values())))
    seen = defaultdict(list)
    for key, methods in blocks.items():
        if set(methods) != names:
            raise ValueError(f"Incomplete methods at {key}")
        native = methods["bicubic"][0]
        for name, (qualifies, pair_native) in methods.items():
            if pair_native != native:
                raise ValueError(f"Inconsistent native flag at {key}")
            seen[key[0],name].append((native,qualifies))

    for (side,method), values in sorted(seen.items()):
        native = sum(i for i,_ in values)
        own = sum(j for _,j in values)
        extra = sum(j and not i for i,j in values)
        yield side,method,len(values),native,own,extra,native+extra

if __name__ == "__main__":
    print("panel,side,method,total,native,method_only,added,native_first")
    for name in ("original","additional"):
        for row in recount(Path(__file__).parent / "results" / f"blocks_{name}.csv"):
            print(name,*row,sep=",")
