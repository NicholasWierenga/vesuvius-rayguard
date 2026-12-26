# Open a stack in the original CT coordinate frame

Use a current RayGuard export (the original 9cfd93d export lacks the required CT origin and shape) to inspect a physical region without reopening the
source scan. This can answer which measured stack pixels support an
orthogonal CT cross-section, or which voxels are covered by a chosen
range of signed layers. The output is an approximation from the exported
intensities. Keep the coverage and distance files beside it.

## Run on an existing export

From the repository root, with NumPy and tifffile installed, choose a new
output directory. Substitute a box in the coordinate frame of your own scan.
The example below is the PHerc. 343 development crop described later.

```sh
python -m rayguard.backproject render crop --box 4840 3638 10263 32 32 32
python -m rayguard.backproject render slab --box 4840 3638 10263 32 32 32 --depth -6 6
```

The box is global **X Y Z NX NY NZ** in level-zero CT voxels. Its first three
numbers locate the **center of the first voxel**. The last three are sizes.
The first command requests centers X=4840 through 4871, Y=3638 through 3669
and Z=10263 through 10294. Read the multipage TIFFs as ZYX. If the array
index is [k,j,i], the global center is (4840+i, 3638+j, 10263+k). There is
no half-voxel shift. The original scanner spacing in micrometers must come
from the scan metadata.

The second command accepts only offsets in the closed interval [−6,+6]
voxels along the exported directions. Signed depth follows geometry.npz
even when the layer order is reversed. A signed slab can still contain
neighboring material. The backprojector makes no tissue assignment.

* The default copies the closest measured intensity exactly. Only samples
  with status 3, supported geometry, positive local orientation and in-bounds
  addresses can contribute. Zeros are valid measurements. The tool rejects
  nonfinite geometry, inconsistent selected signals, incompatible shapes,
  missing or extra TIFF levels, and disagreement with recorded status counts.
  Keep sidecars and layers together. These checks cannot detect every
  replacement of an image by a different image of the same shape and type.
* The closed support radius defaults to one voxel. Use `--radius 0.5` for
  stricter proximity. A smaller radius leaves more missing voxels. No value
  is extrapolated beyond the selected radius or outside the registered scan.
* `--method idw` optionally averages eligible samples with weights proportional
  to inverse squared distance. A coincident sample wins directly. This mode
  can smooth edges and mix nearby material. Distance and source index still
  describe the closest measurement. The source index alone does not describe
  all contributions to an average.
* Equal distances favor the smallest source index. All samples within the
  radius count, even repeated measurements at one point. Multiple supporting
  samples need not give independent evidence.
* The utility takes a single export, including a streamed export, with up
  to 4,194,304 surface pixels. The output box may contain up to 4,194,304
  voxels. It reads each requested layer separately. Use smaller renders
  or smaller output boxes for large jobs. The CLI warns about incomplete
  coverage, including the case of no nearby sample.

## Inspect the outputs

| File | Meaning |
|---|---|
| `values.tif` | Float32 intensity in original stack units. NaN where unknown. |
| `coverage.tif` | Uint8 mask, 1 for a covered target and 0 for missing. |
| `distance.tif` | Float32 distance in voxels to the closest usable measurement inside the radius. NaN if missing. |
| `support_count.tif` | Uint32 number of eligible samples in the closed ball. Zero if missing. |
| `source_index.tif` | Int32 index of the nearest measurement in the input stack. −1 if missing. |
| `registration.json` | Global origin, ZYX shape, voxel-index transform, input ROI, signed offsets, selected layers, method and coverage. |

To trace a supported voxel back to its stack location, read `source_index.tif`
and use the input dimensions in `registration.json`. The last two indices
are relative to the rendered crop. Add the original ROI's X and Y offsets
to column and row respectively for absolute surface raster coordinates.

```python
import json
from pathlib import Path
import numpy as np
import tifffile

crop = Path("crop")
meta = json.loads((crop / "registration.json").read_text())
source = tifffile.imread(crop / "source_index.tif")
sample = int(source[16, 16, 16])
if sample >= 0:
    layer, row, column = np.unravel_index(sample, meta["input_shape_dhw"])
    print(layer, row, column, meta["offsets_voxels"][layer])
```

## Verify the physical registration

Use the [development cache](../REPRODUCE.md) and compiled solver. The
following command creates a fresh local render and checks three physical
crops against a separate KD-tree query. It reads the source CT again only
for the final intensity comparison. No network calls are made.

```sh
python -m pytest -q tests/test_backproject.py
python -m evidence.backproject_check ../ray-cache ../registered-demo
```

The [source and attribution](../DATA.md) are those of the PHerc. 343
development scan. The input ROI is X=4760, Y=960, W=80, H=80 in preserve
mode with 28 unit-spaced layers. The test centers the requested 32³ box
on the rounded surface position at local row 40, column 40. The physical
box is identical to the examples above. Use `../registered-demo/render`
as the export path to repeat the commands. All generated CT files stay
local and retain the source data terms.

| Mode | Covered / requested voxels | MAE on covered voxels, 8-bit CT levels |
|---|---:|---:|
| Nearest measurement | 28,273 / 32,768 | 4.2314 |
| Bounded inverse-distance averaging | 28,273 / 32,768 | 2.9831 |
| Nearest, signed slab [−6,+6] | 15,557 / 32,768 | 4.3690 |

The first two rows use identical target voxels. The slab covers a different
subset. The independent check compares counts, nearest distances, source
indices, status flags, exact copied intensities and weighted averages. It
also verifies all uncovered intensities and distances are NaN. The results
come from one development crop. They do not establish recovery of a specific
sheet, a new scan, or lost information outside the exported measurements.

[Recorded coverage and error checks](results/backproject.json) · [Data credit](../DATA.md)
