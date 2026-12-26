# RayGuard

Render a fixed TIFXYZ surface into a depth stack while reducing local foldovers. RayGuard is a CPU extractor for an existing surface and its corresponding level-0 CT volume. It writes numbered TIFF layers, the sampling coordinates needed to put them back in 3D, and a separate depth mask. The original surface stays untouched.

When a surface turns sharply, neighboring normals can meet inside a requested stack. The outer layers can then sample a strip of papyrus twice, in opposite order. RayGuard changes the direction of selected rays by at most 10°. It preserves the bicubic centers, the number of layers and the physical step. It leaves the CT intensities unfiltered.

![Real CT cross-sections of PHerc. 9B. In the left XY view the gold offset doubles back near the corner. In the right view it bends smoothly while the aqua centers stay fixed.](evidence/figures/0009B-0.png)

PHerc. 9B, segment 20250919140325. In this crop, both linear interpolation and RayGuard clear all 371 affected cells. Linear moves the central surface by up to 1.63 voxels. RayGuard keeps it fixed. [Figure sources and CC BY-NC 4.0 credit](DATA.md) · [Two harder examples and the regressions](RESULTS.md)

## A larger bend and an adverse case

![A matched surface-aligned CT layer and registered XY cross-section on PHerc. 1447. Guard and preserve reduce local warnings while retaining the same centers.](evidence/large/figures/1447_75.png)

On the displayed PHerc. 1447 window the full-depth affected count falls from 4,588 to 1,265 with guard and 701 with preserve. Linear moves centers by up to 3.10 voxels and clears the most warnings **inside the magnified detail**. Compare [the persistent fold and the adverse PHerc. 139 window](evidence/large/README.md). These are selected examples. [Image credit and terms](DATA.md)

## Choose a correction

- **Guard** is the default. It rejects new triangle failures within the requested range of the analytical ray model. It had the lowest mean CT reconstruction error among the six original arms of the second study. On rays already affected, some individual depths can lose local positive status.
- **[Preserve](PRESERVE.md)** is opt-in. It also keeps the original model-positive interval on both sides of every pixel, within the requested range. It cannot preserve tissue identity or guarantee that a moved sample stays inside a clipped CT volume.
- **[Streaming](STREAMING.md)** works with either correction. It solves tiles with shared locked boundaries, checks the joined geometry, and writes through temporary disk arrays. Use this path for large regions.

For downstream code that needs a complete 16 × 16 × 28 stack, keep each qualifying native block first, then fill from one method. On 20 additional bends, 145 of 320 blocks qualified natively. Guard and preserve each reached **242**. Capped Gaussian smoothing gave 235 and simultaneous rollback gave 216. Linear reached 280 but moved the centers. Both the block layout and the checks matter. On the 32 × 32 layout plain smoothing narrowly beat guard, 49 to 48. [Matched comparisons and limits](BLOCKS-EXTENDED.md).

**Using Villa flat inference?** Villa can interpret a small Zarr block with shape (28, 16, 16) as 16 layers. Reversing a 17-plane window after cropping also shifts it by one layer compared with our Reader study. [Check the axes, patch context and layer order](evidence/villa/README.md) before inference.

## Numerical limits

For a single untiled 28-layer region at unit spacing, the [optional rounded-path repair](ROUNDED-REPAIR.md) checks all 27 steps between actual sample positions. Use `--rounded-gate` with guard or preserve after building the optional library. On the PHerc. 841 example below, it removed both new full-path failures while retaining every integer CT sample. It adds CPU cost and cannot guarantee agreement on a shorter subset of layers, a positive gap between rays, or correct sheet identity.

Rebuild the native library after a source update. The numerical revision catches exact endpoint contacts missed by the earlier implementation and avoids excessive tilt for an almost antiparallel mean. The model checks local orientation continuously in depth. **Rounding CT query coordinates can still reverse a nearly collapsed edge.** On one PHerc. 841 crop, two previously clear cells failed at the rounded negative endpoint despite passing in the analytical model. [Exact rounded-coordinate example and offline test](evidence/rounded/README.md)

[Recheck the numerical fixes and rounding limits](RECHECK.md) · [Export complete rectangular stacks](BLOCKS.md)

## Comparison versions

The current default contains the numerical fixes in [87d7fd9](https://github.com/NicholasWierenga/vesuvius-rayguard/tree/87d7fd9214cfc2f396fa0edd2a9102c53b5ae137). The frozen holdout uses [9cfd93d](https://github.com/NicholasWierenga/vesuvius-rayguard/tree/9cfd93d) for its historical guard reference. The revised guard produced identical directions and analytical flags on those 25 crops. On other inputs the builds can differ. The opt-in preserve mode is evaluated separately.

## How this relates to Villa

[aviad12g’s Villa PR #1761](https://github.com/ScrollPrize/villa/pull/1761) already describes exporting final sampling rays and checking both triangulations throughout the depth interval. Its diagnostic leaves the images unchanged. [evilaliv3’s merged PR #2449](https://github.com/ScrollPrize/villa/pull/2449) gives linear patches continuous interpolated vertex normals. We use that improved linear mode as a baseline.

[Villa issue #1150](https://github.com/ScrollPrize/villa/issues/1150#issuecomment-4981637410) asks how sample spacing changes with depth and whether the effect matters downstream. We measured [physical spacing at every offset](SPACING.md) and [reconstructed local CT boxes](evidence/boxes/README.md) from saved stacks. These tests do not establish an effect on ink detection.

RayGuard uses the local orientation test to **change the extracted stack**. It limits ray rotations around fixed bicubic centers, restores original rays where a previously passing triangle would fail, and rechecks assembled tiles across shared edges. The [method notes](METHOD.md#prior-work-and-scope) distinguish these steps from the earlier diagnostics and interpolation work.

## Try it on papyrus

Use Python 3.12 in a virtual environment and GNU g++ with C++17 support. Run from the repository root. On Windows use 64-bit MinGW-w64 g++ on PATH. The optional upstream comparison needs C++20. No GPU or account is needed.

```sh
python -m pip install -r requirements.txt
python -m rayguard.build
python -m pytest -q
python -m evidence.demo ../ray-cache ../ray-demo
python -m evidence.check_demo ../ray-demo
```

The demo downloads the public 9B mesh and only the required [CC BY-NC 4.0](DATA.md) CT chunks. It writes four stacks under `../ray-demo`. Compare `guard/layers/00.tif` through `27.tif` with `preserve/layers` and the two reference stacks. The last command checks the saved arrays and their geometry. The default real-data regression test skips until a benchmark cache is specified. Every output directory must be new. The cache is partial and cannot stand in for a complete Zarr volume.

To try the optional rounded-path repair on the counterexample, compile the additional checker and run

```sh
python -m rayguard.rounded_gate
python -m evidence.demo ../ray-cache ../checked841 --sample 0841 --roi 600 1760 80 80 --rounded-gate
python -m evidence.rounded.verify --demo ../checked841 --out ../verified841
```

## Use your own scan

Supply a plain single-piece TIFXYZ directory and its registered, complete, isotropic, level-zero Zarr **array** in ZYX order, uint8 or uint16. For a multiscale volume point to its `0` child. Change the coordinates below to a supported region on your surface.

```sh
python -m rayguard surface.tifxyz scan.zarr/0 output --roi 640 3800 80 80 --layers 28 --step 1
python -m rayguard surface.tifxyz scan.zarr/0 strict --roi 640 3800 80 80 --mode preserve
```

- `--roi X Y WIDTH HEIGHT` uses zero-based, uncropped scale-one VC3D canvas pixels. For the common grid scale 0.05 the first sample lies at grid coordinate 0.025. The final 20 pixels extend past the last grid vertex. Missing vertices or an optional `mask.tif` can also remove support.
- `--mode guard` is the default. `--mode preserve` adds signed interval protection. `--mode bicubic` and `--mode linear` let you extract the comparison stacks. The normal points along column tangent × row tangent. `--flip-normals` reverses depth order.
- For the default 28 layers the offsets are −13.5 to +13.5 voxels. Zero lies between the two middle slices. Use 29 layers to include the exact center. Guard and preserve keep that center intensity identical to bicubic. Linear can move the center.
- **Render each required region in one call.** Independently solved neighboring patches can fold at the join. For tiled processing use `--tile-step 640` within a region. It locks a shared row and column, then recomputes flags and per-ray limits over the assembled result. This changes the solution near tile edges. See the [tiling regression and manual protocol](METHOD.md#joining-regions).
- The in-memory renderer accepts up to 4,194,304 pixels and 128 million samples. `--stream --tile-step 640` removes these two limits for guard and preserve. Use an integer stride from 2 through 1024 in streaming mode. All paths require 2–512 layers, positive spacing and a maximum half-depth of 128 voxels. Start small. It assumes the input registration and axes are correct. It does not perform registration, repair segmentation, detect missing sparse Zarr chunks, handle composite mesh transforms or read custom codecs without an installed Zarr decoder.

## Read the result

| Output | Meaning |
|---|---|
| `layers/*.tif` | One raw integer image per offset, trilinearly sampled. All requested layers are retained, including warnings. |
| `status.tif` | Layer-major uint8 pages. **3** is in bounds and positive under the analytical ray model through this depth. It does not certify rounded coordinates. **1** is in bounds with a geometry warning or no incident triangle. **0** means missing geometry or an out-of-volume sample. |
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

## Use the stack

[Pack complete profiles](PROFILES.md) for a downstream tool that expects one full measured depth vector per input pixel. This optional filter also rejects profiles touching tightly compressed horizontal or vertical neighbors or a rounded endpoint reversal. It reports the reason for every exclusion. For a physical view, [backproject a CT crop](evidence/BACKPROJECT.md) from the stack and its geometry. The default copies the nearest supported intensity within one voxel. Uncovered voxels remain NaN.

```sh
python -m rayguard.profiles ../ray-demo/preserve ../profiles.npz
python -m evidence.demo ../ray-cache ../bend343 --sample 0343 --roi 4760 960 80 80
python -m rayguard.backproject ../bend343/preserve ../ct-crop --box 4840 3638 10263 32 32 32
```

### Can the exported intensities recover a CT region?

[On twenty previously opened bends](evidence/boxes/README.md), we backprojected a 24³ voxel box around each native warning concentration. Using bounded inverse-distance averaging, **guard recovered 200,470 of 276,480 requested positions within five CT levels**, counting missing estimates as failures. That was 3,855 more than bicubic and 1,798 more than Gaussian smoothing with simultaneous rollback. Guard beat the latter on 13 of 20 boxes, with 1,257 of the 1,798 additional positions coming from PHerc. 1447. [**Plain capped Gaussian smoothing recovered 280 more than guard**](evidence/boxes/GAUSSIAN.md) and introduced 866 newly failing analytical triangles across 288 cells, 221 previously clear. Guard beat sequential Gaussian rollback by 1,622. Linear had lower error on common support. The recovery requires both the TIFFs and the geometry and status sidecars. This is an exploratory downstream test, with no demonstrated effect on reading.

## First study · default guard mode

Across four held-out meshes with 74.2 million supported pixels, the number of cells containing a failed orientation test fell from **475,285 to 295,114** (37.9%). No previously passing triangle failed in the full-depth analytical test. Linear interpolation had fewer affected cells in total, while moving centers and creating 84,567 newly affected cells.

On 12 held-out bend crops from three scrolls, RayGuard lowered error in reconstructing fixed CT voxels from the stack by **2.2%** on average. All four clean controls matched bicubic exactly. **Gaussian smoothing of directions did better on this error measure** (3.1%) and introduced new local failures. The right choice depends on whether preserving pixel registration and avoiding new folds matter. Many severe folds remain. The test measures recoverable CT signal with a fixed decoder. It establishes no improvement in reading or sheet identification.

## Second study · preserve mode

On [20 additional bends across five meshes](evidence/holdout/README.md), affected cells fell from 13,100 bicubic to 5,960 with the original guard and **4,131 with preserve**. Preserve kept all previously positive depth positions in the analytical model and gained 41,809. [Interpolating between actual rounded layer addresses](evidence/rounded/HOLDOUT.md) instead revealed 11 newly affected cells and 31 lost positions for preserve. Guard had zero newly affected cells over the full rounded range on those twenty bends. Guard and preserve both left all five clean controls unchanged.

Fixed-target CT reconstruction error was **1.98% lower than bicubic and 0.52% higher than the original guard** on average. This is a geometric protection option with a measurable signal tradeoff. See the [interval comparison and limitations](PRESERVE.md) before deciding which mode fits your work.

**What counts as a positive profile matters.** Preserve yielded 1,352 more complete profiles than the original guard in the second study. With the [additional spacing and rounded endpoint filters](PROFILES.md) this lead shrank to 207. Linear retained more after filtering but moved the surface. [Endpoint stress](ENDPOINTS.md) found 41 cells on twelve development bends where the idealized local model passed and the rounded outer-layer geometry failed. Keep the masks. Do not interpret local positivity as a spacing, tissue or global safety guarantee.

[First study](RESULTS.md) · [Reproduction](REPRODUCE.md) · [Optional native CPU comparison](evidence/native/README.md) · [Data and credits](DATA.md)

[Rebuild and verify the numerical correction, held-out exports and physical CT task](VERIFY.md)

## Two independent follow-up questions

**Do the geometric gains give better CT reconstruction on fresh bends?** The [additional comparison](studies/fresh/RESULTS.md) used four unseen meshes, with CT available for ten of the twelve bends. Within five intensity levels of the source, bicubic recovered 102,753 of 138,240 fixed locations. Guard recovered 103,317, preserve 103,348 and capped Gaussian smoothing 103,326. These are similar outcomes. The study’s separate Spaced solver trades CPU time for retained profile indices. It is experimental and is available only through the [study replay](studies/fresh/README.md). The [renderer comparison](studies/fresh/COMPATIBILITY.md) shows which results carry over to this build and how to reproduce a bend where Guard lost ground.

**Does it help a fixed ink reader?** There was no clear overall improvement on two PHerc. 1447 windings. The mean AUROC difference was +0.000449 and the paired interval included zero. The [Reader v3 comparison](studies/reader/RESULTS.md) reports a local improvement over bicubic, a competitive Gaussian control and an adverse result on another surface. The full 28-plane orientation check is not sufficient for the 17 planes the reader uses. Guard cleared 9,561 warnings in that smaller window and introduced 3,147 there. Use the [signed-depth check](studies/reader/README.md) with the actual layer order.

## Provenance

This is an independent, AI-developed research tool. Codex agents designed, implemented, tested and documented it, including an independent blinded evaluation by another agent. No human technical review, operator adoption, endorsement or upstream integration is claimed. The source is [MIT licensed](LICENSE). The [Vesuvius Challenge scans, meshes and derived figures](DATA.md) have separate noncommercial terms.
