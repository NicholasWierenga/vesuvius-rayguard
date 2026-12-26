"""Neutral acceptance checks on final registered float32 ray fields.

No optimization, CT intensity classification or network access. Use one small
ROI at a time. The reference field is always the original bicubic geometry.
"""
from itertools import product
import numpy as np

from rayguard.guard import check
from rayguard.endpoint import rounded_endpoint_flags

DEFAULT = tuple(np.arange(28, dtype='f4') - 13.5)
_EDGES = ((np.s_[:, :-1], np.s_[:, 1:], 'x'),
          (np.s_[:-1, :], np.s_[1:, :], 'y'))


def _count(a):
    return int(np.count_nonzero(a))


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _settings(offsets, bounds, min_gap, occupancy):
    t = np.asarray(offsets, 'f4')
    if (t.ndim != 1 or not 2 <= len(t) <= 512 or not np.isfinite(t).all()
            or not (np.all(np.diff(t)>0) or np.all(np.diff(t)<0))
            or not np.array_equal(t, -t[::-1]) or np.max(np.abs(t)) > 128):
        raise ValueError('Need distinct monotone symmetric float32 offsets within ±128')
    b = np.asarray(bounds)
    if (b.shape != (2, 3) or b.dtype.kind not in 'iuf' or not np.isfinite(b).all()
            or (np.abs(b.astype(float)) >= 2**52).any() or (b != np.trunc(b)).any()
            or (b[0] > b[1]).any()):
        raise ValueError('Need inclusive integer XYZ volume bounds')
    lo, hi = b.astype(np.int64)
    if occupancy is not None and (occupancy.dtype != bool or
                                 occupancy.shape != tuple((hi-lo+1)[::-1])):
        raise ValueError('Expected a bool ZYX occupancy mask for the supplied bounds')
    if not np.isfinite(min_gap) or min_gap < 0:
        raise ValueError('Invalid spacing floor')
    return t, lo, hi, float(np.max(np.abs(t)))


def supported(q, valid, lo, hi, occupancy=None):
    """All nonzero-weight trilinear neighbors must exist. Zeros are data."""
    ok = valid & ((q >= lo) & (q <= hi)).all(-1)
    if occupancy is None or not ok.any():
        return ok
    xyz = q[ok]
    base = np.floor(xyz).astype(np.int64)
    fractional = xyz != base
    lower = base - lo
    present = np.ones(len(base), bool)
    for delta in product((0, 1), repeat=3):
        needed = (fractional | (np.asarray(delta) == 0)).all(-1)
        if needed.any():
            point = lower[needed] + delta
            present[needed] &= occupancy[tuple(point[:, ::-1].T)]
    ok[ok] = present
    return ok


def _tip_pixels(p, d, valid, t):
    bits = np.bitwise_or.reduce(rounded_endpoint_flags(p, d, t, valid), axis=0)
    warn = np.zeros_like(valid)
    slices = (np.s_[:-1,:-1], np.s_[:-1,1:], np.s_[1:,1:], np.s_[1:,:-1])
    for m in range(4):
        hit = (bits[:-1,:-1] & (1 << m)) != 0
        for k in (m-1, m, (m+1)%4):
            warn[slices[k]] |= hit
    return warn


def _squared(q, a, b):
    delta = q[a].astype(float) - q[b]
    return np.einsum('...i,...i->...', delta, delta)


def audit_field(p, n, valid, d, *, bounds, offsets=DEFAULT, min_gap=.25,
                occupancy=None, candidate_xyz=None, candidate_valid=None,
                before=None, status=None, lock_border=False, masks=None):
    """Return a JSON-compatible report. No sampling or field alteration.

    bounds=(lo_xyz,hi_xyz) is inclusive. None occupancy means a caller-
    attested complete array, otherwise supply actual bool availability in
    ZYX order. Optional candidate_xyz, candidate_valid, before and status
    are authoritative export fields to verify. A direction-only solver
    has fixed centers and support by construction.
    """
    t, lo, hi, depth = _settings(offsets, bounds, min_gap, occupancy)
    if (valid.ndim != 2 or min(valid.shape)<1 or valid.dtype != bool
            or any(q.dtype!=np.float32 or q.shape!=(*valid.shape,3)
                   or not np.isfinite(q).all() for q in (p,n,d))):
        raise ValueError('Expected finite H,W,3 float32 geometry and H,W bool validity')
    if status is not None and (status.dtype != np.uint8 or status.shape!=(len(t), *valid.shape)):
        raise ValueError('Expected uint8 status[D,H,W]')
    if not valid.any():
        raise ValueError('No input rays to test')
    x, y = n[valid].astype(float), d[valid].astype(float)
    if np.max(np.abs(np.linalg.norm(x, axis=-1)-1)) > 2e-6:
        raise ValueError('Original rays must have unit length')
    angles = np.degrees(np.arctan2(np.linalg.norm(np.cross(x,y),axis=-1), (x*y).sum(-1)))
    bad, oldlim = check(p,n,valid,depth,True)
    outp = p if candidate_xyz is None else np.asarray(candidate_xyz)
    if outp.shape != p.shape or outp.dtype != np.float32 or not np.isfinite(outp).all():
        raise ValueError('Malformed candidate center field')
    after, lim = check(outp,d,valid,depth,True)
    locked = np.zeros_like(valid)
    if lock_border:
        locked[[0,-1]] = True
        locked[:,[0,-1]] = True
    errors = dict(center_mismatch=int(candidate_xyz is not None and not _same(p,candidate_xyz)),
                  validity_mismatch=int(candidate_valid is not None and not _same(valid,candidate_valid)),
                  changed_invalid=_count(~valid & np.any(n!=d,-1)),
                  changed_border=_count(locked & np.any(n!=d,-1)),
                  incorrect_before=int(before is not None and not _same(before,bad)),
                  over_ten=_count(angles>10.), nonunit=_count(np.abs(np.linalg.norm(y,axis=-1)-1)>2e-6),
                  new_triangles=int(np.bitwise_count(after & ~bad).sum()),
                  support_losses=0, floor_violations=0, status_mismatches=0)
    info = dict(pixels=int(valid.size), valid_pixels=_count(valid), offsets=len(t),
                support_source='dense_bounds' if occupancy is None else 'voxel_mask',
                max_tilt_degrees=float(angles.max()), before_cells=_count(bad), after_cells=_count(after),
                changed_rays=_count(valid & np.any(n!=d,-1)), usable_sites_before=0, usable_sites_after=0,
                supported_before=0, supported_after=0, model_positive_lost=0, model_positive_gained=0,
                edges_tested=0, close_before=0, close_after=0, first_floor_violation=None)
    full = [valid.copy(),valid.copy()]
    tight = [np.zeros_like(valid),np.zeros_like(valid)]
    for k,z in enumerate(t):
        # Preserve the sampler's two sequential float32 operations, including
        # the global-coordinate rounding that can change a threshold decision.
        q = (p+n*z, outp+d*z)
        support = tuple(supported(a, valid, lo, hi, occupancy) for a in q)
        pos = tuple(a[...,int(z>=0)]>abs(z) for a in (oldlim,lim))
        info['model_positive_lost'] += _count(pos[0] & ~pos[1])
        info['model_positive_gained'] += _count(~pos[0] & pos[1])
        errors['support_losses'] += _count(support[0] & ~support[1])
        for m,tag in enumerate(('before','after')):
            full[m] &= pos[m] & support[m]
            info['supported_'+tag] += _count(support[m])
            info['usable_sites_'+tag] += _count(pos[m] & support[m])
        if status is not None:
            wanted = np.where(support[1],np.where(pos[1],3,1),0)
            errors['status_mismatches'] += _count(status[k]!=wanted)
        for a,b,axis in _EDGES:
            eligible = valid[a] & valid[b]
            old, new = (_squared(addr,a,b) for addr in q)
            failed = eligible & (new < np.minimum(old,float(min_gap)**2))
            errors['floor_violations'] += _count(failed)
            info['edges_tested'] += _count(eligible)
            if failed.any() and info['first_floor_violation'] is None:
                iy,ix = np.argwhere(failed)[0]
                info['first_floor_violation'] = dict(k=k, t=float(z), row=int(iy), col=int(ix),
                    axis=axis, native=float(np.sqrt(old[iy,ix])), candidate=float(np.sqrt(new[iy,ix])))
            for m,(gap,tag) in enumerate(((old,'before'),(new,'after'))):
                near = gap < float(min_gap)**2
                info['close_'+tag] += _count(eligible & near)
                both = near & support[m][a] & support[m][b]
                tight[m][a] |= both
                tight[m][b] |= both
    packed = [full[i] & ~tight[i] & ~_tip_pixels(pos,dirs,valid,t)
              for i,(pos,dirs) in enumerate(((p,n),(outp,d)))]
    if masks is not None:
        masks.update(complete=full[1], packed=packed[1], near=tight[1])
    for label,(a,b) in [('complete',full),('packed',packed)]:
        info[label+'_before'], info[label+'_after'] = _count(a), _count(b)
        info[label+'_gained'] = _count(b & ~a)
        errors[label+'_lost'] = _count(a & ~b)
    errors['no_source_support'] = int(info['supported_before']==0)
    info.update(errors=errors, accepted=not any(errors.values()))
    return info


def audit_solver(solver,p,n,valid,*,bounds,offsets=DEFAULT,min_gap=.25,
                 occupancy=None,lock_border=False,stride=None):
    """Call a candidate on copies, optionally solving shared-edge tiles."""
    t,lo,hi,depth = _settings(offsets,bounds,min_gap,occupancy)
    common = dict(bounds=(lo,hi), offsets=t, min_gap=min_gap, occupancy=occupancy)

    def call(region, lock):
        args = [a[region].copy() for a in (p,n,valid)]
        d,before = solver(*args,depth,lock_border=lock,offsets=t.copy(),
                          bounds=(lo.copy(),hi.copy()),min_gap=min_gap)
        if not all(_same(a[region],u) for a,u in zip((p,n,valid),args)):
            raise ValueError('Candidate changed an input array')
        return d,before

    if stride is None:
        d,before = call(np.s_[:,:],lock_border)
        return audit_field(p,n,valid,d,**common,before=before,lock_border=lock_border)
    if not isinstance(stride,int) or stride<2:
        raise ValueError('Tile stride must be at least two')
    h,w = valid.shape
    field = n.copy()
    seen = np.zeros_like(valid)
    merged = np.full((h,w,2),np.inf)
    for y in range(0,max(1,h-1),stride):
        for x in range(0,max(1,w-1),stride):
            s = np.s_[y:y+stride+1,x:x+stride+1]
            d,before = call(s,True)
            if (d.shape!=n[s].shape or d.dtype!=np.float32 or
                    not _same(d[[0,-1]],n[s][[0,-1]]) or not _same(d[:,[0,-1]],n[s][:,[0,-1]])
                    or not _same(d[seen[s]],field[s][seen[s]])):
                raise ValueError('Locked tile border mismatch')
            if not _same(before,check(p[s],n[s],valid[s],depth)[0]):
                raise ValueError('Incorrect tile baseline')
            _,lim = check(p[s],d,valid[s],depth,True)
            merged[s] = np.minimum(merged[s],np.where(lim<0,np.inf,lim))
            field[s],seen[s] = d,True
    merged[np.isinf(merged)] = -1
    if not seen.all() or not _same(merged,check(p,field,valid,depth,True)[1]):
        raise ValueError('Joined intervals do not include all incident triangles')
    return audit_field(p,n,valid,field,**common,lock_border=True)
