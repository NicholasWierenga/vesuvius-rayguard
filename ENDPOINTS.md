# Endpoint spacing and sensitivity to slab depth

Preserve cleared more local orientation warnings than guard on twelve development bends. **Many restored cells remained compressed.** At the requested endpoints, 4,096 of the 8,797 cells restored by preserve had adjacent queries less than 0.25 voxel apart. Extending the same rays by 0.25 voxel brought 894 restored cells back into failure.

[Numerical table](evidence/results/endpoints.csv) · [Export filtered profiles](PROFILES.md)

## Fixed-direction comparison

Use the four 80 × 80 bend crops per mesh for PHerc. 343, 211 and 306B from [the patch manifest](evidence/patches.json). The [source credits and terms](DATA.md) apply. Each crop has 79 × 79 cells. Both corrected methods used the same bicubic centers and solved once at half-depth 13.5, without tiling. Guard is the revised default with the numerical fixes. Hold the directions fixed for all probes. Half-depth 12.5 is the penultimate actual layer on each side. The 13.25 and 13.75 probes are sensitivity tests at hypothetical layer positions.

| Half-depth | Method | Continuous failures | Endpoint σmin ≤ 0.01 | Endpoint σmin ≤ 0.10 | Edge < 0.25 voxel |
|---:|---|---:|---:|---:|---:|
| 12.50 | Bicubic | 16,674 | 1,311 | 6,651 | 6,490 |
| 12.50 | Guard | 12,045 | 1,248 | 6,060 | 5,377 |
| 12.50 | Preserve | 9,040 | 963 | 10,071 | 7,184 |
| 13.25 | Bicubic | 17,810 | 1,404 | 6,899 | 6,636 |
| 13.25 | Guard | 12,783 | 1,220 | 6,030 | 6,035 |
| 13.25 | Preserve | 9,328 | 1,125 | 11,354 | 8,143 |
| 13.50 | Bicubic | 18,165 | 1,365 | 6,984 | 6,668 |
| 13.50 | Guard | 12,978 | 1,174 | 6,001 | 6,251 |
| 13.50 | Preserve | 9,368 | 2,341 | 11,608 | 8,453 |
| 13.75 | Bicubic | 18,498 | 1,375 | 7,108 | 6,720 |
| 13.75 | Guard | 13,165 | 1,211 | 5,999 | 6,420 |
| 13.75 | Preserve | 10,707 | 3,635 | 11,836 | 8,710 |

Each column counts distinct cells among 74,892. A continuous failure occurs anywhere in the closed interval. The other columns test only its two ends. A cell counts once if any tested corner or edge qualifies. At a triangle corner, the Jacobian columns are the two displaced edges from its right-angle vertex and the corner's depth direction. The smallest singular value uses one canvas pixel and one voxel of depth as parameter units. All four triangles and their three corners are tested. The edge column measures the four horizontal or vertical neighbor distances after the sampler's float32 position rounding. Cutoffs are exploratory.

## Which cells changed?

A restored cell failed in bicubic and passed the full model interval at 13.5 after correction. Both methods restored 4,805 of the same cells. Guard alone restored 382 and preserve alone restored 3,992. These are overlapping cohorts. The final three rows below compare the same cells across methods.

| Cohort | Method | Cells | Failed at 13.5 | σmin ≤ 0.01 at 13.5 | Edge < 0.25 at 13.5 | Newly failing by 13.75 |
|---|---|---:|---:|---:|---:|---:|
| Guard-restored | Guard | 5,187 | 0 | 150 | 1,642 | 175 |
| Preserve-restored | Bicubic | 8,797 | 8,797 | 920 | 2,512 | 0 |
| Preserve-restored | Guard | 8,797 | 3,992 | 752 | 2,839 | 143 |
| Preserve-restored | Preserve | 8,797 | 0 | 1,025 | 4,096 | 894 |

At 13.5, preserve introduced 4,380 cells with a close edge and cleared 2,595 relative to bicubic. Guard introduced 2,098 and cleared 2,515. Increasing half-depth to 13.75 on the fixed fields caused 333, 187 and 1,339 additional continuous failures for bicubic, guard and preserve respectively. Of the last 1,339, 445 had been clear in bicubic at 13.5. Do not extrapolate a solve past the requested depth.

## Finite precision at the outer layers

The continuous model evaluates float32 centers and directions in float64. CT sampling first rounds each requested position to float32. Using those rounded positions, test the two outer layers on each side and take their one-sided finite difference in increasing signed depth. Recompute the 3 × 3 determinant at each triangle corner with that depth column and the outer layer's two edges.

Of 65,524 model-clear preserve cells, **41** had a nonpositive determinant in this discrete endpoint test. There were 23 at negative depth and 18 at positive depth, without overlap. Of those 41 cells, 23 were originally clear and 18 restored. For 26, all four corners' model intervals were positive at the tested end. No model-clear cell in either other method failed this endpoint check. Holding the depth column at the model direction while rounding the two edges instead gives 39 exceptions for preserve.

The endpoint check addresses only the two outermost layer pairs. It does not certify every sampled layer, physical sheet separation or CT fidelity. A positive interval by itself does not imply well-spaced samples. These development crops deliberately concentrate difficult bends. The counts are descriptive and cannot estimate a scroll-wide rate.

## Reproduction

With the library built and the original development mesh files cached, run the following from the source root. The script validates cached source hashes, reads geometry only and writes a new aggregate CSV. Independent quadratic minima agreed bit for bit with the native checker over all four probes.

```sh
python -m evidence.slab ../ray-cache ../endpoints.csv
```

For an exported stack, use the saved ray geometry directly. The two signed-end planes use the original cell bit convention, regardless of layer order.

```python
import numpy as np
from rayguard.endpoint import rounded_endpoint_flags

with np.load("output/geometry.npz") as g:
    flags = rounded_endpoint_flags(g["xyz"], g["direction"], g["offsets"], g["valid"])
    exceptions = (flags != 0).any(axis=0) & (g["after"] == 0)
    print(int(exceptions.sum()))
```
