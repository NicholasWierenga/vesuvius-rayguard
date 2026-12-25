"""Fixed-budget CT evaluation, optional comparison with upstream vc_reader."""
import argparse
import json
from pathlib import Path

import numpy as np

from .crops import crop
from .ct_validation import evaluate
from .data import mesh, SOURCES
from .methods import arms
from rayguard.grid import Grid
from rayguard.guard import check
from rayguard.sample import quantize, sample

DEPTHS = np.arange(28)-13.5


def geometry(p, d, ref, n, stack, original, core, before):
    bits, limits = check(p, d, np.ones(core.shape, bool), 13.5, intervals=True)
    tilt = np.rad2deg(2*np.arcsin(np.minimum(1, np.linalg.norm(d-n, axis=-1)/2)))
    # Count near-duplicate neighboring CT queries, independently of the determinant.
    sites = p + DEPTHS[:, None, None, None]*d
    close = similar = pairs = 0
    for axis in (1, 2):
        a = np.diff(sites, axis=axis)
        near = (a*a).sum(-1) < .25**2
        pairs += near.size
        close += int(near.sum())
        similar += int((near & (np.abs(np.diff(stack.astype(int), axis=axis)) <= 2)).sum())
    peak_jump = np.abs(np.argmax(stack, 0) - np.argmax(original, 0)) > 3
    return dict(cells=int(np.count_nonzero(bits)), core_cells=int(np.count_nonzero(bits[core])),
                new_triangle_sites=int(np.count_nonzero(bits & ~before)),
                new_cells=int(np.count_nonzero((bits > 0) & (before == 0))),
                tilt_max=float(tilt.max()), tilt_mean=float(tilt.mean()), above10=int((tilt>10).sum()),
                center_max=float(np.linalg.norm(p-ref, axis=-1).max()),
                rays_at_risk=int((limits.min(-1) <= 13.5).sum()),
                neighbor_pairs=pairs, close=close, close_and_similar=similar,
                peak_jump=int(peak_jump.sum()), changed=int(np.any(d != n, axis=-1).sum()))


def prepare(cache, key, patch, grid, native=False):
    box = patch['box']
    vol, o = crop(cache, key, grid, box)
    methods = arms(grid, box)
    p, n = methods['bicubic']
    v = np.ones(n.shape[:2], bool)
    core = np.zeros_like(v)
    core[20:60, 20:60] = True
    flags = check(p, n, v, 13.5)[0]
    samples, geo, parity = {}, {}, {}
    for name, (q, d) in methods.items():
        raw, inside = sample(vol, o, q, d, DEPTHS)
        if not inside.all():
            raise ValueError('CT outside crop')
        stack = quantize(raw, vol.dtype)
        if native and name in ('bicubic', 'linear', 'guard'):
            from .native import oracle
            xyz = np.where(grid.ok[..., None], grid.p, -1)
            if name != 'guard':
                a, b, ok = oracle.sample(xyz, (.05,.05), box, vol, name, origin=o)
                pp, nn = oracle.raster(xyz, (.05,.05), box, name)
            else:
                a, b, ok = oracle.reslice(q, d, vol, origin=o)
                pp, nn = q, d
            if not ok.all():
                raise ValueError('Native samples outside crop')
            parity[name] = dict(total=int(stack.size), max_raw=float(np.abs(raw-a).max()),
                                integer_diff=int((stack != b).sum()),
                                max_center=float(np.linalg.norm(pp-q, axis=-1).max()),
                                max_direction=float(np.linalg.norm(nn-d, axis=-1).max()))
        samples[name] = q-o[::-1], d, stack
        geo[name] = geometry(q, d, p, n, stack, samples['bicubic'][2], core, flags)
    assert not geo['guard']['new_triangle_sites']
    assert geo['guard']['tilt_max'] < 10 and geo['guard']['center_max'] == 0
    return vol, p-o[::-1], core, samples, dict(**patch, geometry=geo, native=parity)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cache', type=Path)
    ap.add_argument('split', choices=['dev', 'test'])
    ap.add_argument('--native', action='store_true')
    args = ap.parse_args()
    for key, src in SOURCES.items():
        if src['split'] != args.split:
            continue
        grid = Grid.read(mesh(args.cache, key))
        patches = json.loads((args.cache / (key+'.json')).read_text())['patches']
        for j, patch in enumerate(patches):
            vol, p, core, samples, record = prepare(args.cache, key, patch, grid, args.native)
            record['decoder'] = evaluate(vol, p, DEPTHS, samples, core)
            name = f'{key}-{j}.json'
            (args.cache / name).write_text(json.dumps(record, indent=2))
            print(name, flush=True)
