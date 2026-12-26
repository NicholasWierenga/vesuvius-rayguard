"""Fetch only chunks intersecting each crop. The cache is NOT a complete volume."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from .data import fetch, mesh, SOURCES
from rayguard.grid import Grid


def crop(cache, key, grid, box):
    path = SOURCES[key]['volume']
    info = json.loads(fetch(cache, path + '.zarray').read_text())
    assert info['dtype'] == '|u1' and not info['compressor'] and info['order'] == 'C'
    assert info['dimension_separator'] == '/' and not info['filters']
    points = []
    for mode in ('bicubic', 'linear'):
        p, _, valid = grid.rays(box, mode)
        if not valid.all():
            raise ValueError('Need a complete surface patch')
        points.append(p)
    xyz = np.reshape(points, (-1, 3))
    start = np.floor(xyz.min(0)[::-1] - 17).astype(int)
    end = np.ceil(xyz.max(0)[::-1] + 18).astype(int)
    chunk = np.array(info['chunks'])
    if (start < 0).any() or (end > info['shape']).any() or np.prod(end-start) > 64000000:
        raise ValueError('CT bounds or crop budget exceeded')
    ct = np.empty(end - start, np.uint8)
    for index in product(*(range(a, b+1) for a, b in zip(start//chunk, (end-1)//chunk))):
        src = fetch(cache, path + '/'.join(map(str, index)), int(np.prod(chunk)))
        tile = np.fromfile(src, np.uint8).reshape(chunk)
        corner = chunk * index
        lo, hi = np.maximum(corner, start), np.minimum(end, corner+chunk)
        def bounds(offset):
            return tuple(map(slice, lo-offset, hi-offset))
        ct[bounds(start)] = tile[bounds(corner)]
    return ct, start


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cache', type=Path)
    ap.add_argument('split', choices=['dev', 'test'])
    args = ap.parse_args()
    for k, source in SOURCES.items():
        if source['split'] == args.split:
            grid = Grid.read(mesh(args.cache, k))
            for patch in json.loads((args.cache / (k + '.json')).read_text())['patches']:
                vol, pos = crop(args.cache, k, grid, patch['box'])
                print(k, patch['box'], pos, vol.shape, vol.std(), flush=True)
