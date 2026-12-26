"""Run the frozen development study with an existing RayGuard cache.

From the checkout root, run python -m evidence.fidelity.replay CACHE NEW_OUTPUT.
The cache must contain the development meshes and corresponding benchmark chunks.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from evidence import crops, data
from evidence.ablate import reject
from evidence.ct_validation import evaluate
from evidence.methods import arms
from rayguard.grid import Grid
from rayguard.guard import check
from rayguard.sample import sample, quantize
from .scorer import (DEPTHS, SEEDS, Targets, capacities, digest, hard_rays,
                     rankings, score, status, tube_zyx)
from .summary import reports, write_csv

DEV = ("0343", "0306B", "0211")
BOXES = json.loads((Path(data.__file__).parent / "patches.json").read_text())


def readonly(cache, key, limit=16000000):
    if not any(key.startswith("PHerc"+m+"/") for m in DEV):
        raise ValueError("only development source objects are allowed")
    path = Path(cache) / key
    if path.stat().st_size > limit or sha256(path.read_bytes()).hexdigest() != data.PINS[key]:
        raise ValueError(f"unverified cached object {key}")
    return path


def geometry(grid, box):
    methods = arms(grid, box)
    p, n = methods["bicubic"]
    v = np.ones(n.shape[:2], bool)
    flags, native = check(p, n, v, 13.5, intervals=True)
    d = reject(p, n, methods["gauss10"][1], flags, v, simultaneous=False)
    methods["gauss10_rollback"] = p, d
    return methods, flags, native, v


def freeze(grid, box, base):
    """No CT reads. Anchor every population and budget before decoding."""
    methods, flags, native, v = geometry(grid, box)
    p, n = methods["bicubic"]
    points = np.stack([p, methods["linear"][0]]).reshape(-1, 3)
    origin = np.floor(points.min(0)[::-1] - 17).astype(int)
    shape = np.ceil(points.max(0)[::-1] + 18).astype(int) - origin
    limits = {key:check(q, d, v, 13.5, intervals=True)[1]
              for key, (q, d) in methods.items()}
    core = np.zeros(v.shape, bool)
    core[20:60,20:60] = True
    hard = hard_rays(core, native, limits["guard"])
    budget = capacities([status(lim) for lim in limits.values()])
    pos = p - origin[::-1]
    fail = tube_zyx(pos, n, hard, shape)
    opposite = tube_zyx(pos, n, hard, shape, opposite=True)
    shared = np.intersect1d(np.ravel_multi_index(tuple(fail.T), shape),
                            np.ravel_multi_index(tuple(opposite.T), shape))
    frozen = dict(box=box, origin=origin, shape=shape, hard=hard,
                  failing=fail, opposite=opposite, budget=budget)
    np.savez_compressed(base, **frozen)
    return dict(box=box, shape=shape.tolist(), origin=origin.tolist(),
                native_core_rays=int(np.sum(native[core].min(-1) <= 13.5)),
                v1_core_rays=int(np.sum(limits["guard"][core].min(-1) <= 13.5)),
                hard_signed=len(hard), hard_unique=len(np.unique(hard[:, :2], axis=0)),
                failing=len(fail), opposite=len(opposite), overlap=len(shared),
                budget=budget.tolist(), matched=int(budget.sum()),
                target_sha256=digest(*frozen.values()))



def proposed(p, n, valid, folder, stem):
    """Allow either an in-tree solver or an exported per-patch direction field."""
    if folder is None:
        from rayguard.preserve import correct
        raw = correct(p.copy(), n.copy(), valid.copy(), 13.5, lock_border=False)
        if isinstance(raw, tuple):
            raw = raw[0]
    else:
        raw = np.load(folder / (stem+".npy"), allow_pickle=False)
    if raw.shape != p.shape or raw.dtype.kind != "f" or not np.isfinite(raw).all():
        raise ValueError("need finite [H,W,3] floating candidate directions")
    if np.max(abs(np.linalg.norm(raw, axis=2)-1)) > 2e-5:
        raise ValueError("non-unit candidate directions")
    return raw.astype(np.float32)


def export(vol, origin, p, d):
    raw, inside = sample(vol, origin, p, d, DEPTHS)
    if not inside.all():
        raise ValueError("sample outside the CT crop")
    return quantize(raw, vol.dtype)


def run_patch(cache, mesh, grid, stem, info, fixed, folder):
    box = info["box"]
    vol, origin = crops.crop(cache, mesh, grid, box)
    p, n, valid = grid.rays(box)
    d = proposed(p, n, valid, folder, stem)
    methods, flags, native, v = geometry(grid, box)
    methods["preserve"] = p, d
    stacks = {k:export(vol, origin, q, r) for k,(q,r) in methods.items()}

    # Original broad decoder on every development bend, independent of hard eligibility.
    reference = p-origin[::-1]
    core = np.zeros(valid.shape, bool)
    core[20:60,20:60] = True
    broad = evaluate(vol, reference, DEPTHS.astype(float),
                     {k:(reference,methods[k][1],stacks[k])
                      for k in ("bicubic","guard","preserve")},core)
    if not info["hard_signed"]:
        return broad, None
    with np.load(fixed / (stem+".npz"), allow_pickle=False) as f:
        arrays = ("box","origin","shape","hard","failing","opposite","budget")
        if (digest(*(f[k] for k in arrays)) != info["target_sha256"]
                or not np.array_equal(f["box"], box)
                or not np.array_equal(origin, f["origin"])
                or not np.array_equal(vol.shape, f["shape"])):
            raise ValueError("mismatched frozen geometry")
        targets = {s:Targets(vol,f[s]) for s in ("failing","opposite")}
        # Exploratory only. A voxel in both signed tubes is counted once.
        union = np.unique(np.vstack((f["failing"], f["opposite"])),axis=0)
        if len(union) != info["union_posthoc"]:
            raise ValueError("incorrect union size")
        targets["union_posthoc"] = Targets(vol,union)
        budget = f["budget"]
        hy,hx,sign = f["hard"].T
    positive = status(native)
    hard_shell = DEPTHS[:, None] * sign >= 9.
    if (positive[:,hy,hx] & hard_shell).any():
        raise ValueError("invalid hard population")
    entry = dict(targets={k:t.counts for k,t in targets.items()},methods={},
                 freeze=info, seeds=list(SEEDS))
    orders = rankings(positive.shape)
    for name,(q,r) in methods.items():
        bits, limits = check(q,r,v,13.5,intervals=True)
        ok = status(limits)
        xyz = q + DEPTHS[:, None, None, None]*r - origin[::-1]
        res = score(xyz,stacks[name],ok,targets,budget,orders)
        tilt = np.rad2deg(2*np.arcsin(np.minimum(1,np.linalg.norm(r-n,axis=2)/2)))
        new_triangles = sum(int(np.count_nonzero(bits & ~flags & (1<<i))) for i in range(4))
        res.update(cells=int(np.count_nonzero(bits)), new_triangles=new_triangles,
                   shift=float(np.linalg.norm(q-p,axis=2).max()), tilt=float(tilt.max()),
                   fixed_geometry_ok=bool(not new_triangles and np.array_equal(q,p) and tilt.max() <= 10),
                   gained=int(np.sum(ok & ~positive)), lost=int(np.sum(~ok & positive)),
                   positive_sites=int(ok.sum()), hard_shell_sites=int(hard_shell.sum()),
                   hard_shell_positive=int(np.sum(ok[:,hy,hx] & hard_shell)))
        entry["methods"][name] = res
    return broad, entry


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def replay(cache, out, folder=None):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("use a new or empty output directory")
    fixed = out / "fixed"
    records = out / "records"
    fixed.mkdir(parents=True,exist_ok=True)
    records.mkdir(exist_ok=True)
    manifest = {}
    # Freeze every target population before rendering any candidate stack.
    for mesh in DEV:
        if data.SOURCES[mesh]["split"] != "dev":
            raise ValueError("expected development inputs")
        grid = Grid.read(data.mesh(cache,mesh))
        for j, region in enumerate(BOXES[mesh]["patches"]):
            stem = f"{mesh}-{j}"
            info = freeze(grid, region["box"], fixed/(stem+".npz"))
            info["union_posthoc"] = info["failing"]+info["opposite"]-info["overlap"]
            manifest[stem] = dict(group=region["group"],**info)
    save(fixed/"manifest.json",manifest)
    rows = []
    for mesh in DEV:
        grid = Grid.read(data.mesh(cache,mesh))
        for stem,info in manifest.items():
            if not stem.startswith(mesh+"-") or info["group"] != "bend":
                continue
            broad, entry = run_patch(cache, mesh, grid, stem, info, fixed, folder)
            save(records/(stem+"-broad.json"),broad)
            if entry is not None:
                save(records/(stem+".json"),entry)
            mae = {name:m["all"]["mae"] for name,m in broad["methods"].items()}
            rows.append(dict(mesh=mesh, patch=stem, targets=broad["n_targets"], **mae,
                             gain_vs_guard=100*(1-mae["preserve"]/mae["guard"]),
                             gain_vs_bicubic=100*(1-mae["preserve"]/mae["bicubic"])))
            print(stem, "hard signed rays",info["hard_signed"],flush=True)
    write_csv(out/"broad.csv",rows)
    for filename, table in zip(("patch","summary","geometry"),reports(out)):
        write_csv(out/(filename+".csv"),table)
    print("Broad MAE reduction vs guard (%)",mean(r["gain_vs_guard"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--directions",type=Path,help="optional directory of <mesh>-<index>.npy fields")
    args = parser.parse_args()
    # The parent benchmark can fetch missing files. This evaluation only reads
    # pinned data from the operator's local cache, and restores both loaders.
    with patch.object(data,"fetch",readonly), patch.object(crops,"fetch",readonly):
        replay(args.cache,args.output,args.directions)


if __name__ == "__main__":
    main()
