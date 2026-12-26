# RayGuard

Render a fixed TIFXYZ surface into a depth stack while reducing local foldovers. RayGuard is a CPU extractor for an existing surface and its corresponding level-0 CT volume. It writes numbered TIFF layers, the sampling coordinates needed to put them back in 3D, and a separate depth mask. The original surface stays untouched.

When a surface turns sharply, neighboring normals can meet inside a requested stack. The outer layers can then sample a strip of papyrus twice, in opposite order. RayGuard changes the direction of selected rays by at most 10°. It preserves the bicubic centers, the number of layers and the physical step. It leaves the CT intensities unfiltered.

![Real CT cross-sections of PHerc. 9B. In the left XY view the gold offset doubles back near the corner. In the right view it bends smoothly while the aqua centers stay fixed.](evidence/figures/0009B-0.png)

PHerc. 9B, segment 20250919140325. In this crop, both linear interpolation and RayGuard clear all 371 affected cells. Linear moves the central surface by up to 1.63 voxels. RayGuard keeps it fixed. [Figure sources and CC BY-NC 4.0 credit](DATA.md) · [Two harder examples and the regressions](RESULTS.md)

## Numerical limits

Rebuild the native library after a source update. The numerical revision catches exact endpoint contacts missed by the earlier implementation and avoids excessive tilt for an almost antiparallel mean. The model checks local orientation continuously in depth. **Rounding CT query coordinates can still reverse a nearly collapsed edge.** On one PHerc. 841 crop, two previously clear cells failed at the rounded negative endpoint despite passing in the analytical model. [Exact rounded-coordinate example and offline test](evidence/rounded/README.md)

[Recheck the numerical fixes and rounding limits](RECHECK.md) · [Export complete rectangular stacks](BLOCKS.md)

## How this relates to Villa

[aviad12g’s Villa PR #1761](https://github.com/ScrollPrize/villa/pull/1761) already describes exporting final sampling rays and checking both triangulations throughout the depth interval. Its diagnostic leaves the images unchanged. [evilaliv3’s merged PR #2449](https://github.com/ScrollPrize/villa/pull/2449) gives linear patches continuous interpolated vertex normals. We use that improved linear mode as a baseline.

RayGuard uses the local orientation test to **change the extracted stack**. It limits ray rotations around fixed bicubic centers, restores original rays where a previously passing triangle would fail, and rechecks assembled tiles across shared edges. The [method notes](METHOD.md#prior-work-and-scope) distinguish these steps from the earlier diagnostics and interpolation work.

## Try it on papyrus

Use Python 3.12 in a virtual environment and GNU g++ with C++17 support. Run from the repository root. On Windows use 64-bit MinGW-w64 g++ on PATH. The optional upstream comparison needs C++20. No GPU or account is needed.

```sh
python -m pip install -r requirements.txt
python -m rayguard.build
python -m pytest -q
python -m evidence.demo ../ray-cache ../ray-demo
```

The last command downloads the public 9B mesh and only the required [CC BY-NC 4.0](DATA.md) CT chunks. It writes three separate stacks under `../ray-demo`. The corrected stack is `guard/layers/00.tif` through `27.tif`. The default real-data regression test skips until a benchmark cache is specified. Every output directory must be new. The cache is partial and cannot stand in for a complete Zarr volume.

## Use your own scan

Supply a plain single-piece TIFXYZ directory and its registered, complete, isotropic, level-zero Zarr **array** in ZYX order, uint8 or uint16. For a multiscale volume point to its `0` child. Change the coordinates below to a supported region on your surface.

```sh
python -m rayguard surface.tifxyz scan.zarr/0 output --roi 640 3800 80 80 --layers 28 --step 1
```

- `--roi X Y WIDTH HEIGHT` uses zero-based, uncropped scale-one VC3D canvas pixels. For the common grid scale 0.05 the first sample lies at grid coordinate 0.025. The final 20 pixels extend past the last grid vertex. Missing vertices or an optional `mask.tif` can also remove support.
- `--mode guard` is the default. `--mode bicubic` and `--mode linear` let you extract the comparison stacks. The normal points along column tangent × row tangent. `--flip-normals` reverses depth order.
- For the default 28 layers the offsets are −13.5 to +13.5 voxels. Zero lies between the two middle slices. Use 29 layers to include the exact center. A centered odd stack keeps its center intensity identical to bicubic.
- **Render each required region in one call.** Independently solved neighboring patches can fold at the join. For tiled processing use `--tile-step 640` within a region. It locks a shared row and column, then recomputes flags and per-ray limits over the assembled result. This changes the solution near tile edges. See the [tiling regression and manual protocol](METHOD.md#joining-regions).
- This is a bounded on-demand renderer. One call accepts up to 4,194,304 pixels and 128 million intensity samples, with 2–512 layers and a maximum half-depth of 128 voxels. Start small. It assumes the input registration and axes are correct. It does not perform registration, repair segmentation, detect missing sparse Zarr chunks, handle composite mesh transforms or read custom codecs without an installed Zarr decoder.

## Read the result

| Output | Meaning |
|---|---|
| `layers/*.tif` | One raw integer image per offset, trilinearly sampled. All requested layers are retained, including warnings. |
| `status.tif` | Layer-major uint8 pages. **3** is in bounds and locally positive from the center through this depth. **1** is in bounds with a geometry warning or no incident triangle. **0** means missing geometry or an out-of-volume sample. |
| `geometry.npz` | XYZ centers, directions before and after, offsets, valid mask, original and final triangle flags, original and final depth limits. |
| `render.json` | Source identifier, canvas, region, depth convention, tilt, support and gains/losses in local orientation. |

```python
from pathlib import Path
import numpy as np
import tifffile

out = Path("../ray-demo/guard")
stack = np.stack([tifffile.imread(p) for p in sorted((out / "layers").glob("*.tif"))])
status = tifffile.imread(out / "status.tif")
with np.load(out / "geometry.npz") as g:
    k = 0
    xyz = g["xyz"] + g["offsets"][k] * g["direction"]
    positions = xyz[status[k] == 3]
    intensities = stack[k][status[k] == 3]
```

Keep the status mask. Invalid geometry produces zeros. For partial CT footprints, missing neighbors contribute zero. A positive local test cannot exclude distant crossings or determine whether a ray reaches another sheet. [Field definitions, algorithm and edge cases](METHOD.md)

## Use complete profiles

For a small, complete export, run `python -m rayguard.profiles ../ray-demo/guard ../profiles.npz`. It packs measured intensity vectors with global canvas row and column, centers, directions and signed offsets. A profile must have status 3 at every layer. Profiles touching a horizontal or vertical neighbor closer than 0.25 voxel at any sampled layer, or a nonpositive rounded endpoint triangle, are excluded. The optional `--min-gap` sets the distance cutoff. The original TIFFs remain unchanged. The per-pixel `rejection_bits` array marks incomplete profiles with 1, close neighbors with 2 and rounded endpoint warnings with 4. Flags can combine. This extra filter does not exclude every possible distant overlap or between-layer reversal.

## What the tests show

Across four held-out meshes with 74.2 million supported pixels, the number of cells containing a failed orientation test fell from **475,285 to 295,114** (37.9%). No previously passing triangle failed under the same full-depth analytical test. Final float32 addresses can still collapse. The [PHerc. 841 regression](tests/test_0841_precision.py) demonstrates two new endpoint exceptions when evaluating differences between rounded samples. Linear interpolation had fewer affected cells in total, while moving centers and creating 84,567 newly affected cells.

On 12 held-out bend crops from three scrolls, RayGuard lowered error in reconstructing fixed CT voxels from the stack by **2.2%** on average. All four clean controls matched bicubic exactly. **Gaussian smoothing of directions did better on this error measure** (3.1%) and introduced new local failures. The right choice depends on whether preserving pixel registration and avoiding new folds matter. Many severe folds remain. The test measures recoverable CT signal with a fixed decoder. It establishes no improvement in reading or sheet identification.

[Full evidence](RESULTS.md) · [Reproduction](REPRODUCE.md) · [Optional native CPU comparison](evidence/native/README.md) · [Data and credits](DATA.md)

## Provenance

This is an independent, AI-developed research tool. Codex agents designed, implemented, tested and documented it, including an independent blinded evaluation by another agent. No human technical review, operator adoption, endorsement or upstream integration is claimed. The source is [MIT licensed](LICENSE). The [Vesuvius Challenge scans, meshes and derived figures](DATA.md) have separate noncommercial terms.
