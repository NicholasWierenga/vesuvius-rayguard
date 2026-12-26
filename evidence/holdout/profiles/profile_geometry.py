"""Additional geometry-only profile overlap replay, using the prepared holdout workspace.

Call after the locked study. This pass reads mesh coordinates and checks the
solver outputs against the reported full-profile and near-pair counts. It
does not sample intensities, repair additional rays, or choose any threshold.
"""
import argparse
import csv
from pathlib import Path
import sys
from profile_counts import METHODS, per_window, write

def evaluate(root, published):
    sys.path[:0] = [str(root / x) for x in ("tools", "frozen", ".")]
    import numpy as np
    import adapter
    from pinned import CACHE, rows
    from stage import load_selection
    from replay import SELECTION_SHA, methods, run_candidate, DEPTHS, THRESHOLD
    from rayguard.grid import Grid
    from rayguard.guard import check

    sel = load_selection(SELECTION_SHA)
    expected = {(r["sample"], r["window"], r["method"]): r for r in per_window(published)}

    def features(p, d, v):
        flags, limits = check(p, d, v, THRESHOLD, True)
        full = limits.min(axis=-1) > THRESHOLD
        sites = p + DEPTHS[:, None, None, None] * d
        near = []
        compressed = []
        touched = np.zeros_like(full)
        relative = np.zeros_like(full)
        for axis in (1, 2):
            gaps = np.diff(sites, axis=axis)
            sq = np.sum(gaps * gaps, axis=-1)
            spacing = np.diff(p.astype(float), axis=axis - 1)
            mid = np.sum(spacing * spacing, axis=-1)
            absolute = sq < 0.25 ** 2
            ratio = sq < 0.25 ** 2 * mid
            near.append(absolute.ravel())
            compressed.append(ratio.ravel())
            for mask, out in ((absolute, touched), (ratio, relative)):
                incident = mask.any(axis=0)
                target = np.swapaxes(out, 0, axis - 1)
                incident = np.swapaxes(incident, 0, axis - 1)
                target[:-1] |= incident
                target[1:] |= incident
        return (full, np.concatenate(near), touched, np.concatenate(compressed), relative)

    for row in rows:
        key = row["id"]
        grid = Grid.read(CACHE / row["mesh"])
        for label, patch in sel["selections"][key]["kept"].items():
            arms, valid, flags, _ = methods(grid, patch, adapter.correct)
            p, n = arms["bicubic"]
            arms["exploratory_gaussian"] = p, run_candidate(
                adapter.matched, p, n, valid, flags
            )
            state = {METHODS[k]: features(q, d, valid) for k, (q, d) in arms.items()}
            assert valid.all() and set(state) == set(METHODS.values())
            for name, (full, near, touched, compressed, relative) in state.items():
                record = expected[key, label, name]
                if record["full"] != int(full.sum()) or record["under_quarter"] != int(near.sum()):
                    raise ValueError(f"Geometry differs from published measurements at {key} {label} {name}")
                for ref in ("bicubic", "guard"):
                    fb, nb, tb, cb, rb = state[ref]
                    unaffected = full & ~touched
                    prior = fb & ~tb
                    tally = dict(
                        full=int(full.sum()),
                        both_full=int((full & fb).sum()),
                        restored_full=int((full & ~fb).sum()),
                        lost_full=int((~full & fb).sum()),
                        near_pairs=int(near.sum()),
                        new_near_pairs=int((near & ~nb).sum()),
                        cleared_near_pairs=int((~near & nb).sum()),
                        touching_near=int(touched.sum()),
                        new_touching_near=int((touched & ~tb).sum()),
                        full_touching_near=int((full & touched).sum()),
                        restored_with_near=int((full & ~fb & touched).sum()),
                        full_without_near=int(unaffected.sum()),
                        gained_full_without_near=int((unaffected & ~prior).sum()),
                        lost_full_without_near=int((~unaffected & prior).sum()),
                        relative_compressed_pairs=int(compressed.sum()),
                        new_relative_compressed_pairs=int((compressed & ~cb).sum()),
                        touching_relative_compression=int(relative.sum()),
                        full_without_relative_compression=int((full & ~relative).sum()),
                    )
                    if ref == "bicubic":
                        assert tally["restored_full"] == record["restored"]
                        assert tally["lost_full"] == record["lost"]
                    yield dict(sample=key, window=label, method=name, reference=ref, **tally)
        print("Verified mesh", key, flush=True)


def aggregate(records):
    keys = [k for k, v in records[0].items() if isinstance(v, int)]
    for group in ("bend", "control"):
        for ref in ("bicubic", "guard"):
            for method in METHODS.values():
                subset = [r for r in records if r["reference"] == ref and r["method"] == method
                          and (r["window"] == "control") == (group == "control")]
                yield dict(group=group, method=method, reference=ref, windows=len(subset),
                           profiles=len(subset) * 6400, pairs=len(subset) * 353920,
                           **{k: sum(r[k] for r in subset) for k in keys})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("workspace", type=Path, help="Previously prepared external replay workspace")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    records = list(evaluate(args.workspace.resolve(), args.holdout.resolve()))
    summary = list(aggregate(records))
    args.destination.mkdir(parents=True, exist_ok=True)
    write(args.destination / "overlap_by_patch.csv", records)
    write(args.destination / "overlap.csv", summary)
    for row in summary:
        if row["method"] == "preserve":
            print(row)
