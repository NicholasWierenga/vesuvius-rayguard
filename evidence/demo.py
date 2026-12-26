"""Extract real, attributed local stacks with a bounded public download."""
import argparse
import json
from pathlib import Path

from .crops import crop
from .data import mesh, SOURCES
from rayguard.grid import Grid
from rayguard.render import render


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cache', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--sample', choices=list(SOURCES), default='0009B')
    ap.add_argument('--roi', type=int, nargs=4, metavar=('X','Y','W','H'))
    ap.add_argument('--rounded-gate',action='store_true',
                    help='apply the 28-layer trajectory repair to guard and preserve outputs')
    args = ap.parse_args()
    grid = Grid.read(mesh(args.cache, args.sample))
    if args.roi is None:
        with (Path(__file__).parent / 'patches.json').open() as f:
            args.roi = json.load(f)[args.sample]['patches'][0]['box']
    if min(args.roi[2:]) < 2 or max(args.roi[2:]) > 256:
        ap.error('Use a demo ROI with side lengths between 2 and 256')
    ct, origin = crop(args.cache, args.sample, grid, args.roi)
    for mode in ('bicubic', 'linear', 'guard', 'preserve'):
        info = render(grid, ct, args.roi, args.out/mode, origin=origin, mode=mode,
                      rounded_gate=args.rounded_gate and mode in ('guard','preserve'),
                      source={**SOURCES[args.sample], 'license':'CC BY-NC 4.0',
                              'credit':'Giorgio Angelotti et al. Vesuvius Challenge - CT Scans of Herculaneum Papyri. Vesuvius Challenge.'})
        print(mode, info['before_cells'], '->', info['after_cells'], 'affected cells,',
              info['supported_samples'], 'samples in volume')


if __name__ == '__main__':
    main()
