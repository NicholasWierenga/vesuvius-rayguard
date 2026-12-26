"""Export reproducible aggregate-only tables from full numerical reports."""

import csv, json
from pathlib import Path


def get(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def table(path, rows):
    if not rows:
        raise ValueError(path)
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def expand(x, names):
    if x is None:
        x = [None] * len(names)
    return dict(zip(names, x, strict=True))


def bounds(x, names):
    out = {}
    for i, side in enumerate(("lo", "hi")):
        for k, v in expand(None if x is None else x[i], names).items():
            out[k + "_" + side] = v
    return out


def run():
    scores, changes, warnings, impact = [], [], [], []
    for folder in ("reports", "reports_polarity"):
        corrected = folder == "reports_polarity"
        groups = list(get("cases.json"))
        groups = groups[2:] if corrected else ["primary", *groups]
        for case in groups:
            root = Path(folder)
            report = get(root / (case + ".json"))
            run = "original" if not corrected else "correction"
            public = corrected or case in ("primary", "w058", "w060")
            identity = {"case": case, "run": run, "reader_order": public}
            for name, row in report["populations"].items():
                key = {
                    **identity,
                    "stratum": name,
                    **{k: row[k] for k in ("reviewed", "positive", "negative")},
                }
                for arm, record in row["scores"].items():
                    scores.append(
                        {**key, "arm": arm, **expand(record, report["metric_order"])}
                    )
                for contrast, c in row["comparisons"].items():
                    for size, grid in row["grids"].items():
                        record = grid["comparisons"][contrast]
                        m, r = report["metric_order"], report["raw_order"]
                        changes.append(
                            {
                                **key,
                                "contrast": contrast,
                                "side": size,
                                "draws": grid["valid_draws"],
                                **expand(c["delta"], m),
                                **bounds(record["ci95"], m),
                                **c["raw"],
                                **bounds(record["raw_ci95"], r),
                            }
                        )
            if case == "primary":
                continue
            geometry = get(root / (case + "-warnings.json"))
            support = get(root / (case + "-support.json"))
            for method, entry in geometry["arms"].items():
                for key in ("full28", "reader17"):
                    warnings.append(
                        {
                            **identity,
                            "arm": method,
                            "depth": key,
                            **{
                                v: entry[key][v]
                                for v in (
                                    "before",
                                    "after",
                                    "new",
                                    "cleared",
                                    "retained",
                                )
                            },
                            "unsupported": entry["support"]["any_unsupported"]["after"],
                        }
                    )
            for region, counts in support["guard_reviewed"].items():
                impact.append({**identity, "region": region, **counts})
            if support["guard_reviewed"]["outside"]["changed_raw"]:
                raise ValueError("Unexplained out-of-footprint change for " + case)
    dest = Path("tables")
    dest.mkdir(exist_ok=True)
    for name, data in (
        ("rates", scores),
        ("paired", changes),
        ("warnings", warnings),
        ("impact", impact),
    ):
        table(dest / (name + ".csv"), data)
        print(name, len(data))


if __name__ == "__main__":
    run()
