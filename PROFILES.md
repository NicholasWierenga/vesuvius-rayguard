# Export complete profiles for downstream use

A positive local Jacobian can coexist with tightly packed sampling sites. If you need complete, well-separated depth vectors, pack a subset of the measured profiles and keep the original stack. This step never edits the surface or its TIFFs.

```sh
python -m rayguard.profiles ../ray-demo/preserve ../complete.npz
```

The first argument is one exported method directory. The output must be new. The Python tool uses the recorded sample geometry, per-layer statuses and raw uint8 or uint16 TIFF intensities. It retains a profile only when **all** of the following are true.

1. Every requested sample has status 3. It is in bounds, with geometric support and positive local orientation under the analytical model from the center through that depth.
2. At every layer the float32 query location is at least 0.25 voxel from each supported horizontal or vertical neighbor. `--min-gap` changes this absolute cutoff. Zero disables the distance test. This is a heuristic spacing criterion, not a material label.
3. All incident supported triangles have positive signed determinants at both outermost layers using **rounded query coordinates**, both diagonals and the one-sided depth differences from their neighboring layers. See [endpoint sensitivity](ENDPOINTS.md).

Only the **two outer endpoints** receive the extra discrete test. It cannot certify every rounded step. See the [full rounded path comparison](evidence/rounded/HOLDOUT.md). The packer works on an in-memory export with up to 4,194,304 surface pixels and 128 million samples. It checks local neighbors only. It cannot rule out cross-layer or long-range overlaps, mixed tissue, poor conditioning, or missing data beyond the requested ROI. The optional filter can reject newly compressed profiles even when their original geometric intervals did not shrink.

## Use the arrays

```python
import numpy as np

with np.load("../complete.npz", allow_pickle=False) as batch:
    vectors = batch["intensity"]        # accepted pixels × layers
    canvas = batch["canvas_yx"]         # corresponding global canvas rows and columns
    xyz = batch["xyz"]                   # global CT centers, in XYZ order
    direction = batch["direction"]
    offsets = batch["offsets"]           # signed, in TIFF order
    first = xyz + offsets[0] * direction
    print(len(vectors), "complete profiles")
```

`rejection_bits` has the original H × W crop shape. Zero means accepted, bit 0 means incomplete, bit 1 means a near neighbor, and bit 2 means a rounded endpoint failed on an incident triangle. Reasons can overlap. `endpoint_bits` gives the individual endpoint triangle maps in negative/positive order. `render_metadata` is the original JSON text, and `min_gap_voxels` records the threshold.

## What it changes

We read all 100 [held-out operator exports](evidence/holdout/OPERATOR.md) back from disk and verified the retained samples exactly against the original TIFF at the corresponding canvas pixel. This **post-hoc** analysis uses the existing fixed exports. The twenty bend crops contain 128,000 rays per method.

| Method | Complete | Also passes spacing | Also passes rounded endpoints |
|---|---:|---:|---:|
| Bicubic | 112,687 | 107,369 | 107,368 |
| Linear | 122,032 | 120,263 | 120,261 |
| Guard | 121,184 | 118,491 | 118,491 |
| Preserve | 122,536 | 118,721 | 118,698 |

Preserve gave **1,352 more complete profiles** than guard. With these extra exclusions the difference fell to **207**. Linear retained more after filtering but changed the center geometry. The [related geometry-only table](evidence/holdout/profiles/README.md) uses float64 arithmetic for the offset test. Here the sampler rounds global addresses to float32 before distance measurement, changing a few borderline classifications.

[Raw counts](evidence/results/packed_profiles.csv) · [Distant-ray collisions](SLAB_COLLISIONS.md) · [CT backprojection](evidence/BACKPROJECT.md)

To repeat the export test, follow the [operator replay](evidence/holdout/OPERATOR.md) with `--keep-exports`, then run `python -m evidence.profile_export ../operator-check ../packed-profiles.csv`. Only numerical counts are included here. Generated stacks and packed vectors retain the [source data terms](DATA.md).
