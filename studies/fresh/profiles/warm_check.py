"""Offline numerical parity and timing boundaries on the existing synthetic ridge.

Run from a built RayGuard checkout. No data files are read or written.
"""
import os
import sys
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True

import argparse
import importlib.util
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np


def module_at(name, filename):
    spec = importlib.util.spec_from_file_location(name, filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inputs(Grid):
    # The same synthetic ridge, crop and registered scalar pattern as
    # evidence.synthetic_demo.make_inputs, generated entirely in memory.
    origin = (1800, 930, 420)
    box = (9, 7, 96, 80)
    y, x = np.indices((11, 13))
    height = 39 + 14*np.exp(-.5*(x-6)**2) + 3*np.sin(.25*y)
    xyz = np.stack((10*x+18, 10*y+20, height), -1).astype('f4')
    xyz += np.array(origin[::-1], dtype='f4')
    grid = Grid(xyz, (.1, .1))
    z, y, x = np.ogrid[:96, :128, :144]
    vol = np.rint(120 + 32*np.sin(.27*x+.14*y) + 29*np.cos(.47*y+.13*z)
                  + 39*np.sin(.65*z+.11*x+.04*y)).astype('u1')
    vol[:32, :32, :24] = 0
    lo = np.array(origin[::-1], dtype=float)
    bounds = lo, lo + np.array(vol.shape[::-1]) - 1
    return grid, box, bounds, vol, origin


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def compare(a, b):
    for key in ('p', 'd', 'v', 'flags', 'lim', 'status', 'stack'):
        lhs, rhs = a[key], b[key]
        need(lhs.dtype == rhs.dtype and lhs.shape == rhs.shape and
             lhs.tobytes() == rhs.tobytes(), 'Repeat mismatch in '+key)


def veto_fixture(veto):
    # Reuse the .25 and .125 edges from the validator tests. A real
    # postcheck must reject a newly shortened old gap rather than retarget it.
    p = np.array([[[1,2,1], [1.3125,2,1]]], dtype='f4')
    n = np.zeros_like(p)
    n[...,1] = 1
    v = np.ones((1,2), bool)
    d = n.copy()
    d[0,0] = [-.125, np.sqrt(1-.125**2), 0]
    d[0,1] = [ .125, np.sqrt(1-.125**2), 0]
    t = np.array([-.25,.25], dtype='f4')
    initial = d.tobytes()
    need(veto.require_gaps(p,n,v,d,t)['ok'], 'Rejected exact .25 equality')
    p[0,1,0] = 1.125
    try:
        veto.require_gaps(p,n,v,d,t)
    except veto.GapViolation as exc:
        need(exc.report['shorter_existing'] == 1, 'Incorrect short-edge label')
    else:
        raise RuntimeError('Did not veto a shorter old subthreshold edge')
    need(initial == d.tobytes(), 'Veto mutated the proposal')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path.cwd(),
                    help='Trusted built candidate or minimal kit root')
    ap.add_argument('--veto', type=Path, help='External validation source if absent from the frozen checkout')
    ap.add_argument('--service', type=Path, help='Optional trusted original service.py for direct parity')
    args = ap.parse_args()
    sys.path.insert(0, str(args.root.resolve()))
    from rayguard import spaced, gaussian_revert
    from rayguard.guard import check
    from rayguard.grid import Grid
    from rayguard.fast import sample
    from rayguard.sample import quantize, sample as reference_sample
    from rayguard.endpoint import rounded_endpoint_flags
    if args.veto:
        veto = module_at('_post_freeze_gap_check', args.veto.resolve())
    else:
        from rayguard import validate_gap as veto
    service = module_at('_locked_service', args.service.resolve()) if args.service else None
    veto_fixture(veto)
    grid, box, bounds, vol, origin = inputs(Grid)
    t = np.arange(28, dtype=np.float32)-13.5
    methods = {'spaced': spaced.correct, 'gaussian_revert': gaussian_revert.correct}
    native_p, native_d, valid = grid.rays(box, 'bicubic')
    base, _ = check(native_p, native_d, valid, 13.5)
    prior_tips = rounded_endpoint_flags(native_p, native_d, t, valid)
    need(valid.all() and base.any(), 'Synthetic bend fixture is incomplete or flat')

    def timed(fn, checked):
        # Same service boundary for both arms. The checked path additionally
        # runs the gap veto immediately after the low-level solver returns.
        start = perf_counter_ns()
        p, n, v = grid.rays(box, 'bicubic')
        a = perf_counter_ns()
        d, before = fn(p, n, v, 13.5, lock_border=False, offsets=t,
                       bounds=bounds, min_gap=.25)
        b = perf_counter_ns()
        if checked:
            veto.require_gaps(p, n, v, d, t)
        c = perf_counter_ns()
        flags, lim = check(p, d, v, 13.5, True)
        status = np.empty((28, *v.shape), np.uint8)
        for j,z in enumerate(t):
            status[j].fill(1)
            status[j][lim[...,int(z>=0)]>abs(z)] = 3
        mid = perf_counter_ns()
        raw, inside = sample(vol, origin, p, d, t, v)
        stack = quantize(raw, vol.dtype)
        status[~inside] = 0
        end = perf_counter_ns()

        need(v.all() and inside.all(), 'Missing synthetic sample')
        need(np.array_equal(p,native_p) and np.array_equal(n,native_d)
             and np.array_equal(v,valid), 'Mutated reference geometry')
        need(np.array_equal(before,base) and not (flags & ~base).any(),
             'New analytical failure or wrong baseline')
        fields = dict(p=p, d=d, v=v, flags=flags, lim=lim, status=status, stack=stack)
        elapsed = dict(raster=a-start, solve=b-a, veto=c-b if checked else 0,
                       geometry=mid-start, sample=end-mid, total=end-start)
        return fields, elapsed

    def safety(out):
        p, d, v = out['p'], out['d'], out['v']
        need(d.dtype == np.float32 and np.isfinite(d).all(), 'Invalid field')
        x,y = native_d.astype(float), d.astype(float)
        angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(x,y),axis=-1),
                                     np.einsum('...i,...i->...',x,y)))
        need(np.max(abs(np.linalg.norm(y,axis=-1)-1)) <= 2e-6
             and angle.max() <= 9.95, 'Direction bounds failed')
        tips = rounded_endpoint_flags(p,d,t,v)
        need(not (tips & ~prior_tips).any(), 'New rounded tip failure')
        veto.require_gaps(p,native_d,v,d,t)
        raw, inside = reference_sample(vol, origin, p, d, t, v)
        need(inside.all() and np.array_equal(quantize(raw,vol.dtype),out['stack']),
             'Integer sampler mismatch')
        expected = np.stack([np.where(out['lim'][...,int(z>=0)]>abs(z),3,1) for z in t])
        need(np.array_equal(expected,out['status']), 'Status mismatch')

    # Single warmup, then three shuffled paired repeats. The two calls in
    # each pair alternate order so the extra validation has neither a fixed
    # first-run nor a fixed second-run position across both methods.
    names = list(methods)
    rng = np.random.default_rng([20261226,4,0])
    first = {}
    timings = {name:{'raw':[], 'checked':[]} for name in names}
    for rep in range(4):
        for pos,name in enumerate(rng.permutation(names).tolist()):
            for checked in ((True,False) if (rep+pos)%2 else (False,True)):
                out, timing = timed(methods[name],checked)
                if name in first:
                    compare(first[name],out)
                else:
                    first[name] = out
                if rep:
                    timings[name]['checked' if checked else 'raw'].append(timing)
    for out in first.values():
        safety(out)
    if service:
        extra = {name:(fn,{}) for name,fn in methods.items()}
        warm,_ = service.repeated(names,grid,box,bounds,extra,vol,origin,0)
        for name in names:
            compare(first[name],warm[name])
    summary = {name: {variant: {k:round(median(r[k] for r in repeats)/1e6,4)
                               for k in repeats[0]}
                      for variant,repeats in groups.items()}
               for name,groups in timings.items()}
    print(json.dumps(dict(synthetic_only=True, checked_veto=True,
                          original_service_parity=bool(service), median_ms=summary), indent=2))


if __name__ == '__main__':
    main()
