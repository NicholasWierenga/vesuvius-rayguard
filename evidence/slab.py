"""Offline, fixed-slab geometry sensitivity on the twelve development bends."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from rayguard.endpoint import rounded_endpoint_flags
from rayguard.grid import Grid
from rayguard.guard import check, correct as guard
from rayguard.preserve import correct as preserve

T = 13.5
PROBES = (12.5, 13.25, T, 13.75)
ROOT = Path(__file__).resolve().parent


def corners(q):
    return np.stack((q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]), -2)


def edges(q):
    return np.roll(q, -1, -2) - q, np.roll(q, 1, -2) - q


def dot(x, y):
    return np.einsum('...k,...k->...', x, y)


def jacobian(q, rays):
    u, v = edges(q)
    return dot(np.cross(u, v)[..., None, :], rays)


def endpoint(p, d, rays, t):
    """Test four triangles and all three vertex directions per pixel cell."""
    q = p.astype(float) + t*d.astype(float)
    u, v = edges(q)
    a = dot(u, u)[..., None]
    b = dot(v, v)[..., None]
    c = dot(rays, rays)
    ab = dot(u, v)[..., None]
    ac, bc = dot(u[..., None, :], rays), dot(v[..., None, :], rays)

    def small(eps):
        # sigma_min([u,v,D]) <= eps iff its shifted Gram matrix fails
        # positive definiteness. Use all leading minors, without an SVD.
        x, y, z = a-eps**2, b-eps**2, c-eps**2
        det2 = x*y - ab**2
        det3 = det2*z - x*bc**2 - y*ac**2 + 2*ab*ac*bc
        return ((x <= 0) | (det2 <= 0) | (det3 <= 0)).any((-2, -1))

    # Actual float32 positions passed to the trilinear sampler.
    rounded = (p + np.float32(t)*d).astype(float)
    e = edges(rounded)[0]
    return dict(sigma01=small(.01), sigma10=small(.10),
                edge25=(dot(e, e) < .25**2).any(-1),
                inverted=(jacobian(q, rays) <= 0).any((-2, -1)),
                rounded_inverted=(jacobian(rounded, rays) <= 0).any((-2, -1)))


def rounded_secants(p, d, limits):
    """One-sided depth derivative from the actual last two layers."""
    bits = rounded_endpoint_flags(p, d, np.arange(28, dtype='f4')-T)
    hit = bits[:, :-1, :-1] != 0
    inside = (corners(limits) > T).all(-2)
    clear = (hit & np.moveaxis(inside, -1, 0)).any(0)
    return hit.any(0), clear, hit[0], hit[1]


def analyze(p, d):
    # Independent continuous minima in normalized depth z=t/T.
    p, d = corners(p), corners(d)
    rays = np.stack((d, np.roll(d, -1, -2), np.roll(d, 1, -2)), -2).astype(float)
    q, w = p.astype(float), d.astype(float)
    jm, c, jp = (jacobian(q + t*w, rays) for t in (-T, 0, T))
    a, b = (jm+jp)*.5 - c, (jp-jm)*.5
    out = {}
    for t in PROBES:
        s = t/T
        z = np.clip(-.5*b/np.where(a > 0, a, 1.), -s, s)
        low = np.minimum(c+s*(a*s-np.abs(b)), c+z*(b+a*z))
        bits = ((low <= 0).any(-1) * (1 << np.arange(4))).sum(-1)
        m, n = (endpoint(p, d, rays, sign*t) for sign in (-1, 1))
        out[t] = dict(bits=bits, failed=(bits != 0), **{k: m[k] | n[k] for k in m})
    return out


def count(mask):
    return int(np.count_nonzero(mask))


def audit(grid, patch):
    p, n, v = grid.rays(patch['box'])
    if not v.all():
        raise ValueError('Expected a complete patch')
    # No re-solving at the shorter or longer half-depths.
    directions = dict(bicubic=n, guard=guard(p, n, v, T)[0], preserve=preserve(p, n, v, T)[0])
    data = {name: analyze(p, d) for name, d in directions.items()}
    for name, d in directions.items():
        for t in PROBES:
            expected = check(p, d, v, t)[0][:-1, :-1]
            np.testing.assert_array_equal(data[name][t]['bits'], expected)
    actual = {name: rounded_secants(p, d, check(p, d, v, T, True)[1])
              for name, d in directions.items()}
    raw = data['bicubic'][T]['failed']
    groups = dict(all=np.ones_like(raw), originally_clear=~raw,
                  guard_restored=raw & ~data['guard'][T]['failed'],
                  preserve_restored=raw & ~data['preserve'][T]['failed'])
    for group, mask in groups.items():
        for name, field in data.items():
            for t, z in field.items():
                ref = data['bicubic'][t]
                row = dict(group=group, method=name, half_depth=t, cells=count(mask))
                for k in ('failed', 'inverted', 'rounded_inverted', 'sigma01', 'sigma10', 'edge25'):
                    row[k] = count(mask & z[k])
                    row[k+'_new'] = count(mask & z[k] & ~ref[k])
                    row[k+'_cleared'] = count(mask & ~z[k] & ref[k])
                row['rounded_on_clear'] = count(mask & z['rounded_inverted'] & ~z['failed'])
                row['outside_request_only'] = count(mask & z['failed'] & ~field[T]['failed'])
                for k, a in zip(('secant_on_clear', 'secant_all_corners_clear', 'secant_minus', 'secant_plus'), actual[name]):
                    row[k] = count(mask & a & ~z['failed']) if t == T else ''
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    pins = json.loads((ROOT/'objects.json').read_text())
    patches = json.loads((ROOT/'patches.json').read_text())
    sources = json.loads((ROOT.parent/'sources.json').read_text())
    rows = []
    for key in ('0343', '0211', '0306B'):
        src = sources[key]
        if src['split'] != 'dev':
            raise ValueError('Expected development mesh')
        for name in ('x.tif', 'y.tif', 'z.tif', 'meta.json'):
            k = src['mesh'] + name
            if hashlib.sha256((args.cache/k).read_bytes()).hexdigest() != pins[k]:
                raise ValueError(f'Unexpected cache hash for {k}')
        grid = Grid.read(args.cache/src['mesh'])
        for i, patch in enumerate(patches[key]['patches']):
            if patch['group'] == 'bend':
                rows.extend(dict(mesh=key, patch=i, **r) for r in audit(grid, patch))
    with args.out.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
