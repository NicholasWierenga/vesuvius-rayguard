"""Optional post-solve veto for rounded cardinal gaps. No field is modified."""
import numpy as np


class GapViolation(ValueError):
    """The rejected field and its caller-owned buffers remain untouched."""

    def __init__(self, report):
        self.report = report
        super().__init__(f"{report['violations']} rounded layer-edge gaps fell below the required floor")


def _squared(a, b):
    # Use exactly the established NumPy reduction, including the last bit.
    delta = a.astype(float) - b
    return np.einsum('...i,...i->...', delta, delta)


def validate_gaps(p, n, valid, d, offsets, min_gap=.25, *, max_examples=8):
    """Compare only H/V edges incident to a changed supported direction.

    p, n and d are H,W,3 float32 centers, original and candidate directions.
    valid is the shared geometric mask. A site is a same-layer edge.
    A candidate already at or above min_gap cannot violate the rule. Only
    shorter candidate edges need the old distance. Returned counts are exact
    under the existing NumPy profile convention, without threshold tolerance.
    This does not check the orientation, ray norm, support or spacing elsewhere.
    """
    p, n, valid, d = map(np.asarray, (p,n,valid,d))
    t = np.asarray(offsets, dtype=np.float32)
    if (valid.ndim != 2 or valid.dtype != bool or min(valid.shape) < 1 or
            any(a.dtype != np.float32 or a.shape != (*valid.shape,3) or
                not np.isfinite(a).all() for a in (p,n,d))):
        raise ValueError('Expected finite float32 XYZ fields sharing one H,W boolean mask')
    if (t.ndim != 1 or not 2 <= len(t) <= 512 or not np.isfinite(t).all()
            or np.max(np.abs(t)) > 128 or not np.isfinite(min_gap)
            or not 0 <= min_gap <= 2 or not isinstance(max_examples,(int,np.integer))
            or not 0 <= max_examples <= 1000):
        raise ValueError('Invalid offsets, spacing floor or example count')
    floor2 = float(min_gap)**2
    changed = valid & np.any(n != d, axis=-1)
    report = dict(ok=True, min_gap=float(min_gap), layers=len(t),
                  changed_rays=int(changed.sum()), valid_edges=0, changed_edges=0,
                  compared_sites=0, old_distances_needed=0,
                  new_short=0, shorter_existing=0, violations=0, examples=[])
    h,w = valid.shape
    # Each batch stores at most about 65k edge pairs on ordinary raster widths.
    rows = max(1,65536//w)
    with np.errstate(over='raise',invalid='raise'):
        for dy,dx,axis in ((1,0,'vertical'),(0,1,'horizontal')):
            for y0 in range(0,h-dy,rows):
                y1 = min(h-dy,y0+rows)
                a = np.s_[y0:y1,:w-dx]
                b = np.s_[y0+dy:y1+dy,dx:]
                supported = valid[a] & valid[b]
                report['valid_edges'] += int(supported.sum())
                y,x = np.nonzero(supported & (changed[a] | changed[b]))
                if not len(y):
                    continue
                y += y0
                report['changed_edges'] += len(y)
                origin = (y,x)
                neighbor = (y+dy,x+dx)
                p0,p1 = p[origin],p[neighbor]
                d0,d1 = d[origin],d[neighbor]
                for k,z in enumerate(t):
                    new = _squared(p0+z*d0,p1+z*d1)
                    near = np.flatnonzero(new < floor2)
                    if not len(near):
                        continue
                    report['old_distances_needed'] += len(near)
                    u,v = y[near],x[near]
                    old = _squared(p0[near]+z*n[u,v],p1[near]+z*n[u+dy,v+dx])
                    bad = new[near] < old
                    count = int(bad.sum())
                    if not count:
                        continue
                    fresh = int(np.count_nonzero(bad & (old >= floor2)))
                    report['new_short'] += fresh
                    report['shorter_existing'] += count-fresh
                    room = max_examples - len(report['examples'])
                    for j in np.flatnonzero(bad)[:room]:
                        f,g = float(old[j]),float(new[near[j]])
                        report['examples'].append(dict(
                            layer=k, offset=float(z), axis=axis, y=int(u[j]), x=int(v[j]),
                            old_squared=f, new_squared=g, required_squared=min(f,floor2),
                            old_hex=f.hex(), new_hex=g.hex()))
    report['compared_sites'] = len(t) * report['changed_edges']
    report['violations'] = report['new_short'] + report['shorter_existing']
    report['ok'] = report['violations'] == 0
    return report


def require_gaps(p, n, valid, d, offsets, min_gap=.25, *, max_examples=8):
    """Veto an output before export. The exception exposes .report."""
    report = validate_gaps(p,n,valid,d,offsets,min_gap,max_examples=max_examples)
    if not report['ok']:
        raise GapViolation(report)
    return report
