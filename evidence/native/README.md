# Optional native CPU comparison

This check calls [Villa's vc_reader CPU sampler](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/grid/grid.cpp)
at revision `54e1f07ad8097953035351f4b1db834ee1d59c99`. It is independent of the Python renderer. The comparison library is optional and does not run during installation.

## Build and run

Use Python 3.10 or newer with NumPy and requests, plus a C++20 GNU compiler. The PHerc. 343 check also uses SciPy and tifffile. Only the first build needs network access. Choose an empty work directory **outside** this repository and run the following from the repository root.

```sh
export RAYS_NATIVE_DIR="$(mktemp -d)"
python evidence/native/build.py --work-dir "$RAYS_NATIVE_DIR"
python evidence/native/check.py
# Optional. Provide the directory containing x.tif, y.tif, z.tif and meta.json.
python evidence/native/check.py /path/to/20261007213123-on-20250521140437-8.64um.tifxyz
```

In PowerShell, use `$env:RAYS_NATIVE_DIR = Join-Path $env:TEMP "rays-cpu-oracle"` and `python evidence/native/build.py --work-dir $env:RAYS_NATIVE_DIR`. Keep the variable set in the shell that runs the comparison. GNU g++ 16.1.0 on 64-bit Windows with MinGW-w64 was tested. Ubuntu 24.04.3 under WSL2 with g++ 13.3 and Python 3.12.3 was also tested on the same physical host. Both platforms matched decoded samples on the three development regions in the [cross-platform comparison](../results/v2-comparison.json).

`build.py` retrieves the upstream files listed in `sources.json` and verifies each SHA-256 digest. It downloads [Villa's license](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/LICENSE) alongside the sources. Keep the work directory private and separate from the source checkout. No upstream implementation or binary is included here.

## What runs

- Native `Surface::pointsAt` and `Surface::resample` evaluate the two unmodified interpolation paths. Native `grid::sample` computes intensity values from either a surface or prepared point and direction arrays. Native display conversion rounds integer output.
- `serial.hpp` runs the thread pool's work in order on one thread. `memory.hpp` exposes an in-memory ZYX crop as a single chunk. An integer offset puts the crop in global volume coordinates. No Zarr reader, GPU kernels or image writers run. Differences in compiler, chunk layout and vectorization can affect rounding.
- The adapter sets the [CLI options](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/src/vc_render_tifxyz.cpp#L197-L244) for plain tifxyz at level 0 and output scale 1. It supplies the [canvas origin](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/src/vc_render_tifxyz.cpp#L164-L168) and [grid mapping](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/core/src/QuadSurface.cpp#L380-L395). It uses no affine, auto-crop, output reorientation, accumulation, composites or normal reversal. This tests the actual CPU routines through a harness. It does not launch VC3D or its command-line executable.
- The synthetic checks cover boundaries, one-sided derivatives, unequal grid spacing, a mask, a hole, a flipped surface, a singular patch, linear normal fallback, outside fill, half-step offsets and integer ties. The optional test checks **all** output pixel positions on one real mesh for support. For its fixed 128 × 128 crop, it also checks native surface sampling against prepared points and a SciPy trilinear reference **using synthetic intensities**.

The optional real mesh is [PHerc. 343 segment 20261007213123](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343/segments/20261007213123-concat_w047-w048_R5B2_z9500-11000/mesh/20261007213123-on-20250521140437-8.64um.tifxyz/meta.json),
Giorgio Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, Vesuvius Challenge, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
The check interpolates positions and directions and reports counts and numerical discrepancies. It includes no data files.

## Python interface

Import `oracle` with this directory on the Python path. Use `xyz[row, col, :]` with channels X,Y,Z, `scale=(sx, sy)` from the metadata, and `box=(x0, y0, width, height)` in output pixels. The volume and its integer crop origin are Z,Y,X. Mode is `"bicubic"` or `"linear"`. An optional two-dimensional byte mask can contain an integer-sized block per vertex. Any zero in that block excludes that vertex.

```python
p, n, du, dv = oracle.points(xyz, grid_xy, mode)
p, n = oracle.raster(xyz, scale, box, mode)
raw, integer, inside = oracle.sample(xyz, scale, box, volume, mode, origin=origin)
raw2, integer2, inside2 = oracle.reslice(p, n, volume, origin=origin)
```

Both intensity calls default here to 28 unit-spaced offsets from −13.5 to +13.5. The upstream CLI defaults to one center sample. Supply `offsets=` explicitly for other stacks. Negate those offsets for `--flip-normals`. `raw` and `integer` are layer-major arrays. `inside` is a two-dimensional boolean mask that requires the interpolation footprint of **every** layer to lie within the supplied crop. Check this before comparing a crop to a full volume. Outside neighbors contribute the requested `fill` value, which defaults to zero.
