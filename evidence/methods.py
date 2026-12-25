"""Alternatives use identical CT, offsets and sample budgets."""
import numpy as np
from scipy.ndimage import gaussian_filter

from rayguard.grid import dot, unit
from rayguard.guard import correct


def capped(n, b, degrees=9.95):
    side = b - n * dot(n, b)[..., None]
    along = np.maximum(dot(n, b), np.sqrt(dot(side, side))/np.tan(np.deg2rad(degrees)))
    return unit(side + n * np.maximum(along, 1e-7)[..., None]).astype('f')


def arms(grid, box, **settings):
    p, n, v = grid.rays(box)
    q, d, ok = grid.rays(box, 'linear')
    assert v.all() and ok.all()
    methods = {'bicubic': (p, n), 'linear': (q, d), 'vertex': (p, capped(n, d))}
    for sigma in [5, 10]:
        m = unit(gaussian_filter(n, (sigma, sigma, 0)))
        methods['gauss'+str(sigma)] = p, capped(n, m)
    methods['guard'] = p, correct(p, n, v, 13.5, **settings)[0]
    return methods
