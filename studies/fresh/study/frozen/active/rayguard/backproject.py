"""Recover a registered CT crop from a RayGuard stack and its sidecars.

No CT file, mesh or compiled solver is used. Only status 3 samples contribute.
Output coordinates are integer centers in the original level-zero voxel frame.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import tifffile


_NEIGHBORS = np.indices((3, 3, 3)).reshape(3, -1).T - 1
_LIMIT = 2048**2


def _integers(values, count, name):
    items = np.asarray(values)
    if (items.shape != (count,) or items.dtype.kind not in "iu"
            or any(abs(int(i)) >= 2**51 for i in items)):
        raise ValueError(f"expected {count} integer entries for {name}")
    return items.astype(np.int64)


def _page(page, shape, dtype):
    if page.shape != shape or page.dtype != dtype:
        raise ValueError("unexpected TIFF page dimensions or dtype")
    return page.asarray(maxworkers=1)


class _Volume:
    """Bounded scatter to integer centers, independent of source sample density."""

    def __init__(self, origin, size, low, high, method, radius):
        self.origin = origin
        self.size = size
        self.low = np.maximum(low - origin, 0)
        self.high = np.minimum(high - origin, size)
        self.shape = tuple(map(int, size[::-1]))
        self.radius2 = radius**2
        n = int(np.prod(size))
        self.best = np.full(n, np.inf)
        self.source = np.full(n, -1, np.int32)
        self.values = np.full(n, np.nan, np.float32)
        self.count = np.zeros(n, np.uint32)
        self.idw = method == "idw"
        if self.idw:
            self.total = np.zeros(n)
            self.weight = np.zeros(n)

    def add(self, sites, intensity, ids):
        """Each valid measurement reaches every target within the closed radius."""
        local = sites.astype(np.float64) - self.origin
        # radius <= 1, so every possible integer target is in this neighborhood.
        xyz = np.rint(local).astype(np.int64)[:, None, :] + _NEIGHBORS
        delta = xyz - local[:, None, :]
        d2 = np.einsum("nki,nki->nk", delta, delta)
        keep = ((d2 <= self.radius2) & (xyz >= self.low).all(-1)
                & (xyz < self.high).all(-1))
        src, neighbor = np.nonzero(keep)
        if not len(src):
            return
        x, y, z = xyz[src, neighbor].T
        dest = (z*self.size[1]+y)*self.size[0]+x
        dist = d2[src, neighbor]
        np.add.at(self.count, dest, 1)
        if self.idw:
            # Zero distance is handled by the exact nearest sample at finish.
            use = dist > 0
            weights = 1./dist[use]
            np.add.at(self.total, dest[use], weights*intensity[src[use]])
            np.add.at(self.weight, dest[use], weights)

        # Reduce within the batch first. An exact tie goes to the smallest
        # row-major (layer,row,column) index, regardless of input chunking.
        order = np.lexsort((ids[src], dist, dest))
        ordered = dest[order]
        first = order[np.r_[True, ordered[1:] != ordered[:-1]]]
        target, sample, distance = dest[first], src[first], dist[first]
        old = self.best[target]
        replace = (distance < old) | ((distance == old) & (ids[sample] < self.source[target]))
        i, j = target[replace], sample[replace]
        self.source[i] = ids[j]
        self.values[i] = intensity[j]
        self.best[i] = distance[replace]

    def finish(self):
        mask = self.count > 0
        if self.idw:
            use = mask & (self.best > 0)
            self.values[use] = self.total[use]/self.weight[use]
        self.best[~mask] = np.nan
        arrays = dict(values=self.values, coverage=mask.astype(np.uint8),
                      distance=np.sqrt(self.best).astype(np.float32),
                      source_index=self.source, support_count=self.count)
        return {k:v.reshape(self.shape) for k,v in arrays.items()}


def backproject(export, out, box, *, radius=1., depth=None, method="nearest"):
    """Write a new registered ZYX TIFF crop. box is global X,Y,Z,NX,NY,NZ.

    The optional depth pair is inclusive in signed exported offset units,
    even for reversed layer order. Unknown intensity and distance are NaN.
    """
    export, out = Path(export), Path(out)
    if out.exists():
        raise FileExistsError(f"choose a new output directory: {out}")
    if method not in ("nearest", "idw") or not (0 < radius <= 1):
        raise ValueError("use nearest or idw, with radius in (0, 1] voxels")
    box = _integers(box, 6, "box")
    start, size = box[:3], box[3:]
    if (size < 1).any() or np.prod(size, dtype=float) > _LIMIT:
        raise ValueError("choose a positive crop with at most 4,194,304 voxels")
    info = json.loads((export/"render.json").read_text(encoding="utf-8"))
    roi = _integers(info["roi_xywh"], 4, "input ROI")
    w, h = map(int, roi[2:])
    if min(h, w) < 1 or h*w > _LIMIT:
        raise ValueError("use a stack with at most 4,194,304 surface pixels")
    dtype = np.dtype(info["dtype"])
    if dtype not in (np.uint8, np.uint16):
        raise ValueError("expected uint8 or uint16 input layers")
    if "volume_origin_zyx" not in info or "volume_shape_zyx" not in info:
        raise ValueError("This export lacks a recorded CT origin and shape. Re-render the ROI with the current version.")
    low = _integers(info["volume_origin_zyx"], 3, "volume origin")[::-1]
    shape = _integers(info["volume_shape_zyx"], 3, "volume shape")[::-1]
    if min(shape) < 1:
        raise ValueError("invalid source volume shape")
    high = low + shape

    with np.load(export/"geometry.npz", allow_pickle=False) as f:
        p, d, valid, limits, offsets = (f[k] for k in ("xyz","direction","valid","limits","offsets"))
    fields = ((p,(h,w,3),np.float32), (d,(h,w,3),np.float32), (valid,(h,w),np.bool_),
              (limits,(h,w,2),np.float64), (offsets,offsets.shape,np.float32))
    if any(a.shape != want or a.dtype != dt or not np.isfinite(a).all() for a,want,dt in fields):
        raise ValueError("inconsistent or nonfinite RayGuard geometry")
    if (offsets.ndim != 1 or not 2 <= len(offsets) <= 512
            or not np.array_equal(offsets, info["offsets_along_geometric_normal_voxels"])):
        raise ValueError("inconsistent signed offsets")
    if depth is None:
        depth = (float(offsets.min()), float(offsets.max()))
    edges = np.asarray(depth, float)
    if edges.shape != (2,) or not np.isfinite(edges).all() or edges[0] > edges[1]:
        raise ValueError("expected finite minimum and maximum signed offsets")
    selected = (edges[0] <= offsets.astype(float)) & (offsets.astype(float) <= edges[1])
    if not selected.any():
        raise ValueError("no exported layers in the requested depth interval")

    volume = _Volume(start, size, low, high, method, float(radius))
    digits = max(2, len(str(len(offsets)-1)))
    expected = {f"{k:0{digits}d}.tif" for k in range(len(offsets))}
    found = {a.name for a in (export/"layers").iterdir() if a.suffix.lower() in (".tif",".tiff")}
    if found != expected:
        raise ValueError("missing or stale TIFF layers in the export")
    supported = positive = eligible = 0
    with tifffile.TiffFile(export/"status.tif") as status:
        if len(status.pages) != len(offsets):
            raise ValueError("status page count does not match offsets")
        for k, t in enumerate(offsets):
            state = _page(status.pages[k], (h,w), np.uint8)
            if ((state != 0) & (state != 1) & (state != 3)).any():
                raise ValueError("unknown status code")
            supported += int(np.count_nonzero(state))
            num = int(np.count_nonzero(state == 3))
            positive += num
            with tifffile.TiffFile(export/"layers"/f"{k:0{digits}d}.tif") as layer:
                if len(layer.pages) != 1:
                    raise ValueError("expected one TIFF page per layer file")
                page = layer.pages[0]
                if page.shape != (h,w) or page.dtype != dtype:
                    raise ValueError("incorrect layer shape or dtype")
                if not selected[k]:
                    continue
                eligible += num
                values = _page(page, (h,w), dtype)
            for begin in range(0, h*w, 65536):
                end = min(h*w,begin + 65536)
                ids = begin + np.flatnonzero(state.ravel()[begin:end] == 3)
                if not len(ids):
                    continue
                if (not valid.ravel()[ids].all()
                        or np.any(limits.reshape(-1,2)[ids,int(t >= 0)] <= float(abs(t)))):
                    raise ValueError("status 3 contradicts geometry or depth limits")
                dirs = d.reshape(-1,3)[ids]
                if np.any(abs(np.linalg.norm(dirs,axis=1)-1) > 2e-5):
                    raise ValueError("invalid direction length")
                # Match the renderer's global float32 addressing before taking
                # distances in float64. Never infer support from the intensity.
                sites = p.reshape(-1,3)[ids] + dirs*t
                if np.any(sites < low) or np.any(sites > high-1):
                    raise ValueError("status 3 outside the registered source volume")
                near = ((sites >= start-radius) & (sites <= start+size-1+radius)).all(1)
                ids, sites = ids[near], sites[near]
                for i in range(0, len(ids), 8192):
                    sl = slice(i,i+8192)
                    volume.add(sites[sl], values.ravel()[ids[sl]], ids[sl]+k*h*w)
    if supported != info["supported_samples"] or positive != info["locally_positive_samples"]:
        raise ValueError("status counts disagree with render.json")
    arrays = volume.finish()
    covered = int(arrays["coverage"].sum())
    total = arrays["coverage"].size
    x,y,z = map(int,start)
    result = dict(origin_xyz=start.tolist(), shape_zyx=list(volume.shape),
                  xyz_voxel_from_zyx_index=[[0,0,1,x],[0,1,0,y],[1,0,0,z],[0,0,0,1]],
                  units="level-zero CT voxels, integer centers", input_mode=info["mode"],
                  input_roi_xywh=roi.tolist(), input_shape_dhw=[len(offsets),h,w],
                  input_dtype=dtype.name, offsets_voxels=offsets.tolist(),
                  selected_layers=np.flatnonzero(selected).tolist(), radius_voxels=float(radius),
                  method=method, status_required=3, eligible_samples=eligible,
                  covered=covered, missing=total-covered, coverage_fraction=covered/total,
                  source_index="nearest (layer * height + row) * width + column, -1 if missing",
                  missing_values="NaN intensity and distance, coverage and count zero")
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent,prefix=".backproject-") as tmp:
        stage = Path(tmp)/"crop"
        stage.mkdir()
        for key,a in arrays.items():
            tifffile.imwrite(stage/(key+".tif"), a, photometric="minisblack",
                             metadata=dict(axes="ZYX",origin_xyz=start.tolist()))
        (stage/"registration.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    if covered != total:
        warnings.warn(f"Incomplete coverage: {total-covered} of {total} voxels are missing. "
                      "Read coverage.tif before using values.tif.", RuntimeWarning, stacklevel=2)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("export",type=Path,help="directory containing render.json and layers/")
    ap.add_argument("out",type=Path,help="new directory for the registered crop")
    ap.add_argument("--box",type=int,nargs=6,required=True,metavar=("X","Y","Z","NX","NY","NZ"))
    ap.add_argument("--depth",type=float,nargs=2,metavar=("MIN","MAX"),
                    help="inclusive signed layer offsets in voxels")
    ap.add_argument("--radius",type=float,default=1.,help="maximum sample distance in voxels (0, 1]")
    ap.add_argument("--method",choices=("nearest","idw"),default="nearest")
    args = ap.parse_args()
    print(json.dumps(backproject(**vars(args)),indent=2))


if __name__ == "__main__":
    main()
