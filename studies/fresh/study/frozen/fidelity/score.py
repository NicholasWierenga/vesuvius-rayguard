"""Reconstruct one registered inspection box from anonymized measured stacks.

See PROTOCOL.md. Site-to-target incidence uses a KD-tree, independently of the
production backprojector. No CT intensity affects site selection or prediction.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

SEEDS = (17, 83, 241)
OFFSETS = np.arange(28, dtype=np.float32) - 13.5
SIDE = 24
N = SIDE ** 3


def _array(value, shape, dtype, label):
    a = np.asarray(value)
    if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
        raise ValueError(f"{label} must be finite {dtype} with shape {shape}")
    return a


def _target(origin, shape, ref):
    h,w = ref.shape[:2]
    start = np.rint(ref[h//2,w//2]).astype(np.int64) - SIDE//2
    low = start[::-1] - origin
    if (low < 0).any() or (low+SIDE > shape).any():
        raise ValueError("entire registered target cube must be inside the CT crop")
    sl = tuple(map(slice, low, low+SIDE))
    q = np.indices((SIDE,)*3).reshape(3,-1).T[:,::-1] + start
    return np.ascontiguousarray(q, dtype=np.float64), sl


def _orders(shape):
    return tuple(np.random.Generator(np.random.PCG64(s)).random(shape)
                 .reshape(len(OFFSETS),-1).argsort(axis=1,kind="stable") for s in SEEDS)


def _matched(positive, quota, order):
    """Common rank per layer, exact budget among each arm's positive samples."""
    ok = positive.reshape(len(OFFSETS),-1)
    chosen = np.zeros_like(ok, order="C")
    for i,(mask,rank,k) in enumerate(zip(ok,order,quota)):
        chosen[i,rank[mask[rank]][:k]] = True
    if not np.array_equal(chosen.sum(1),quota):
        raise ValueError("infeasible matched count")
    return chosen.ravel()


def _incidence(points, ref_tree, centers, directions, low, high):
    """Return each in-radius target/sample pair in ascending source order."""
    if np.max(abs(np.linalg.norm(directions,axis=-1)-1)) > 2e-5:
        raise ValueError("expected unit directions")
    xyz = (centers + OFFSETS[:,None,None,None]*directions).reshape(-1,3)
    if (xyz < low).any() or (xyz > high).any():
        raise ValueError("nominal site outside source CT")
    keep = ((xyz >= points[0]-1) & (xyz <= points[-1]+1)).all(-1)
    ids = np.flatnonzero(keep)
    sites = xyz[ids].astype(float)
    coo = ref_tree.sparse_distance_matrix(cKDTree(sites),1.,output_type="coo_matrix")
    order = np.lexsort((coo.col,coo.row))
    target,local = coo.row[order],coo.col[order]
    delta = sites[local] - points[target]
    squared = np.einsum("ij,ij->i",delta,delta)
    if (squared>1.).any():
        raise RuntimeError("KD-tree exceeded support radius")
    return target,ids[local],squared


def _decode(edges, stack, use):
    target,src,d2 = edges
    if use is not None:
        take = use[src]
        target,src,d2 = target[take],src[take],d2[take]
    nearest = np.full(N, np.inf)
    np.minimum.at(nearest,target,d2)
    present = np.isfinite(nearest)
    exact = nearest == 0.
    tied = d2 == nearest[target]
    chosen = np.full(N,stack.size,dtype=np.int64)
    np.minimum.at(chosen,target[tied],src[tied])
    copy = np.full(N,np.nan,np.float32)
    copy[present] = stack[chosen[present]]
    idw = copy.copy()
    weight = np.divide(1.,d2,out=np.zeros_like(d2),where=d2>0.)
    den = np.bincount(target,weights=weight,minlength=N)
    num = np.bincount(target,weights=weight*stack[src],minlength=N)
    mean = present & ~exact
    idw[mean] = num[mean]/den[mean]
    distance = float(np.sqrt(nearest[present]).mean()) if present.any() else None
    return {"nearest":copy,"idw":idw}, distance


def _contrasts(truth):
    ids = np.arange(N).reshape((SIDE,)*3)
    a,b = [],[]
    for axis in range(3):
        first = np.moveaxis(ids,axis,0)
        left,right = first[:-1].ravel(),first[1:].ravel()
        high = abs(truth[left]-truth[right])>=10
        a.append(left[high])
        b.append(right[high])
    return np.concatenate(a),np.concatenate(b)


def _metrics(estimate, truth, contrasts, common):
    error = estimate.astype(float)-truth
    left,right = contrasts
    # NaN never passes a threshold. Missing predictions stay in the denominator.
    return {
        "within_2":int(np.count_nonzero(abs(error)<=2)),
        "within_5":int(np.count_nonzero(abs(error)<=5)),
        "within_10":int(np.count_nonzero(abs(error)<=10)),
        "common_mae":float(abs(error[common]).mean()) if common.any() else None,
        "contrast_within_5":int(np.count_nonzero(abs(error[left]-error[right])<=5))
                            if len(left) else None,
    }


def _average(items):
    if isinstance(items[0],dict):
        return {k:_average([x[k] for x in items]) for k in items[0]}
    if any(x is None for x in items):
        return None
    return float(np.mean(items))


def evaluate(ct_zyx, origin_zyx, native_xyz, offsets, arms):
    """Return deterministic JSON-ready scores, with no identifying coordinates.

    CT and exported stack values are uint8. Arrays use global float32 XYZ
    voxel centers and unit directions, signed float32 offsets and uint8
    status. Each opaque method maps to (centers,directions,stack,status).
    """
    ct = np.asarray(ct_zyx)
    origin = np.asarray(origin_zyx)
    ref = np.asarray(native_xyz)
    if (ct.ndim!=3 or ct.dtype!=np.uint8 or origin.shape!=(3,) or origin.dtype.kind not in "iu"
            or ref.ndim!=3 or ref.shape[-1]!=3 or not ref.size):
        raise ValueError("invalid ZYX crop, integer origin or native XYZ grid")
    _array(ref,ref.shape,np.float32,"native grid")
    if not np.array_equal(_array(offsets,OFFSETS.shape,np.float32,"offsets"),OFFSETS):
        raise ValueError("expected the fixed unit-spaced 28-layer request")
    origin = origin.astype(np.int64)
    h,w = ref.shape[:2]
    shape = (len(OFFSETS),h,w)
    points,ct_slice = _target(origin,np.array(ct.shape),ref)
    low = origin[::-1]
    high = low+np.array(ct.shape[::-1])-1
    if not arms or (ref<low).any() or (ref>high).any():
        raise ValueError("missing method or out-of-bounds registration")
    checked = {}
    counts = {}
    for name,spec in arms.items():
        if not isinstance(name,str) or len(spec)!=4:
            raise ValueError("expected string ID and four input arrays")
        p = _array(spec[0],ref.shape,np.float32,"centers")
        d = _array(spec[1],ref.shape,np.float32,"directions")
        stack = _array(spec[2],shape,np.uint8,"stack")
        status = _array(spec[3],shape,np.uint8,"status")
        if ((status!=1)&(status!=3)).any():
            raise ValueError("incomplete CT sample or unsupported status code")
        checked[name] = p,d,stack,status
        counts[name] = (status==3).sum((1,2))
    quota = np.min(list(counts.values()),axis=0)
    orders = _orders(shape)
    tree = cKDTree(points)
    variants = ("positive","all",*(str(s) for s in SEEDS))
    predictions = {variant:{} for variant in variants}
    report = dict(targets=N,requested_per_layer=[h*w]*len(OFFSETS),
                  matched_per_layer=quota.tolist(), arms={})
    for name,(p,d,stack,status) in checked.items():
        positive = (status==3).ravel()
        flat = stack.ravel()
        edges = _incidence(points,tree,p,d,low,high)
        slot = dict(positive_per_layer=counts[name].tolist(),
                    warning_per_layer=(h*w-counts[name]).tolist())
        report["arms"][name] = slot
        predictions["positive"][name] = _decode(edges,flat,positive)
        predictions["all"][name] = _decode(edges,flat,None)
        for seed,order in zip(SEEDS,orders):
            use = _matched(positive,quota,order)
            predictions[str(seed)][name] = _decode(edges,flat,use)

    # Truth is first used after all methods have reconstructed the same box.
    truth = ct[ct_slice].astype(float).ravel()
    contrasts = _contrasts(truth)
    report["contrast_targets"] = len(contrasts[0])
    for variant,pred in predictions.items():
        common = np.logical_and.reduce([np.isfinite(a["idw"]) for a,_ in pred.values()])
        for name,(values,distance) in pred.items():
            result = dict(covered=int(np.isfinite(values["idw"]).sum()),
                          mean_distance=distance, common=int(common.sum()))
            for decoder,estimate in values.items():
                result[decoder] = _metrics(estimate,truth,contrasts,common)
            report["arms"][name][variant] = result
    for slot in report["arms"].values():
        trials = [slot.pop(str(s)) for s in SEEDS]
        slot["matched"] = _average(trials)
        slot["seeds"] = {str(s):m for s,m in zip(SEEDS,trials)}
    return report

