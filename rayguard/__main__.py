"""Render a TIFXYZ region from a local level-zero CT array."""
import argparse
import json
from pathlib import Path

from .grid import Grid
from .render import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mesh', type=Path, help='single-piece TIFXYZ directory')
    parser.add_argument('volume', type=Path, help='local complete ZYX Zarr array, e.g. scan.zarr/0')
    parser.add_argument('out', type=Path, help='new directory')
    parser.add_argument('--roi', nargs=4, required=True, type=int, metavar=('X','Y','WIDTH','HEIGHT'))
    parser.add_argument('--layers', default=28, type=int)
    parser.add_argument('--step', default=1., type=float)
    parser.add_argument('--flip-normals', action='store_true')
    parser.add_argument('--lock-border', action='store_true', help='keep the outermost pixels unchanged')
    parser.add_argument('--tile-step', type=int, help='solve with shared locked borders at this pixel stride and recheck the assembled ROI')
    parser.add_argument('--mode', choices=['guard','bicubic','linear'], default='guard')
    args = parser.parse_args()
    import zarr
    array = zarr.open_array(str(args.volume), mode='r')
    grid = Grid.read(args.mesh)
    report = render(grid, array, args.roi, args.out, layers=args.layers, step=args.step,
                    mode=args.mode, tile_step=args.tile_step, flip=args.flip_normals, lock_border=args.lock_border,
                    source=dict(mesh=args.mesh.name, array=args.volume.name, group=args.volume.parent.name))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
