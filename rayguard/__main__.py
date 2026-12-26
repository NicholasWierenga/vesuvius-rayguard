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
    parser.add_argument('--stream', action='store_true',
                        help='stream tiled guard rendering via disk, requires --tile-step 2..1024')
    parser.add_argument('--mode', choices=['guard','preserve','bicubic','linear'], default='guard')
    parser.add_argument('--rounded-gate', action='store_true',
                        help='repair new full-range failures on actual rounded queries at the default 28 depths')
    args = parser.parse_args()
    if args.rounded_gate and (args.mode not in ('guard','preserve') or args.tile_step is not None
                              or args.stream or args.layers!=28 or args.step!=1.):
        parser.error('--rounded-gate needs one untiled guard or preserve ROI, 28 layers at unit step')
    if args.stream and (args.mode not in ('guard','preserve') or args.tile_step is None):
        parser.error('--stream needs --mode guard or preserve and --tile-step 2..1024')
    import zarr
    array = zarr.open_array(str(args.volume), mode='r')
    grid = Grid.read(args.mesh)
    options = dict(layers=args.layers, step=args.step, tile_step=args.tile_step, flip=args.flip_normals,
                   source=dict(mesh=args.mesh.name, array=args.volume.name, group=args.volume.parent.name))
    if args.stream:
        from .stream import render_stream
        report = render_stream(grid, array, args.roi, args.out, mode=args.mode, **options)
    else:
        report = render(grid, array, args.roi, args.out, mode=args.mode, lock_border=args.lock_border,
                        rounded_gate=args.rounded_gate, **options)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
