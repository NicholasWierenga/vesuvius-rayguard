"""Offline repeatability check using only the PHerc. 343 and 211 development cache."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import crops
from .data import PINS, SOURCES
from .stream_benchmark import decoded_hash
from rayguard.grid import Grid
from rayguard.guard import check
from rayguard.render import render
from rayguard.stream import render_stream


def local(cache, key, limit=16000000):
    path = Path(cache) / key
    if not path.is_file():
        raise FileNotFoundError(f'Missing benchmark input: {path}')
    if key in PINS and hashlib.sha256(path.read_bytes()).hexdigest() != PINS[key]:
        raise ValueError(f'Mismatch against pinned input: {path}')
    return path


def evaluate(cache, scratch, stride):
    patches = json.loads(Path(__file__).with_name('patches.json').read_text())
    results = []
    for sample in ('0343', '0211'):
        mesh = SOURCES[sample]['mesh']
        for f in ('x.tif','y.tif','z.tif','meta.json'):
            local(cache, mesh+f)
        grid = Grid.read(cache / mesh)
        for i, patch in enumerate(patches[sample]['patches']):
            box = patch['box']
            ct, origin = crops.crop(cache, sample, grid, box)
            with TemporaryDirectory(dir=scratch) as name:
                a, b = Path(name)/'memory', Path(name)/'stream'
                opts = dict(origin=origin, tile_step=stride)
                reference = render(grid, ct, box, a, **opts)
                joined = render_stream(grid, ct, box, b, **opts)
                digest = decoded_hash(b)
                if joined != reference or digest != decoded_hash(a):
                    raise RuntimeError(f'Difference in {sample} patch {i}')
                with np.load(b/'geometry.npz') as g:
                    for kind, flags, limits in (('direction','after','limits'),
                                                ('original','before','prior_limits')):
                        actual, lim = check(g['xyz'], g[kind], g['valid'], 13.5, intervals=True)
                        np.testing.assert_array_equal(actual, g[flags])
                        np.testing.assert_array_equal(lim, g[limits])
                    if np.any(g['after'] & ~g['before']):
                        raise RuntimeError('Unexpected new failure')
                results.append(dict(sample=sample, patch=i, group=patch['group'],
                                    decoded_sha256=digest, **{k:joined[k] for k in (
                                        'before_cells','after_cells','new_triangle_sites','changed_rays',
                                        'positive_offsets_gained','positive_offsets_lost','supported_samples')}))
    return dict(tile_step=stride, verified=len(results), results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('scratch', type=Path)
    parser.add_argument('--tile-step', type=int, default=40)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    with patch.object(crops, 'fetch', local):
        print(json.dumps(evaluate(args.cache, args.scratch, args.tile_step), indent=2))


if __name__ == '__main__':
    main()
