# How much does rollback change CT recovery?

**Plain capped Gaussian smoothing led the five-level recovery comparison.**
It recovered 200,750 of 276,480 requested voxels across 20 bends, 280 more
than Guard. Guard recovered more voxels than either Gaussian variant that
rejected all new local triangle failures. The difference depends on the
operator's need to retain previously positive orientations.

This follow-up adds the plain and sequential controls to the [physical-box
study](README.md). It reuses [all 25 fixed boxes](tables/boxes.json),
including five controls. No thresholds or locations were retuned. The
score counts an estimate within five 8-bit levels of the original CT,
using inverse-distance averaging within one voxel. Missing estimates
count as failures. Each bend contributes 13,824 targets.

| Method | Recovered | Guard minus method | Guard wins / ties / losses | New failure sites | Newly failing triangles |
|---|---:|---:|---:|---:|---:|
| Native bicubic | 196,615 | +3,855 | 19 / 0 / 1 | 0 | 0 |
| Native linear | 199,885 | +585 | 11 / 0 / 9 | 1,463 | 5,600 |
| Gaussian σ10, simultaneous rollback | 198,672 | +1,798 | 13 / 0 / 7 | 0 | 0 |
| Gaussian σ10, sequential rollback | 198,848 | +1,622 | 13 / 0 / 7 | 0 | 0 |
| Gaussian σ10, no rollback | **200,750** | −280 | 9 / 0 / 11 | 288 | 866 |
| Guard | 200,470 | 0 | 0 / 20 / 0 | 0 | 0 |
| Preserve | 199,797 | +673 | 6 / 12 / 2 | 0 | 0 |

The Gaussian direction field uses σ=10 surface pixels, a 9.95° cap and
unchanged bicubic centers. [Simultaneous rollback](../ablate.py) restores
all rays in every newly failing triangle in a round. Sequential rollback
processes triangles in raster order and checks each local configuration
again before restoring its rays. Both repeat until no new triangle fails.
Each arm uses its own rechecked status mask. Even the plain arm contributes
only status 3 measurements to CT recovery.

## Where the differences arise

* Guard's gain over simultaneous rollback was **0.650 percentage points**.
  PHerc. 1447 supplied 1,257 of those 1,798 extra successes, about 70%.
  The other four inputs contributed +471, −132, +193 and +9 respectively
  for 9B, 139, 343P and 500P2. The largest single loss was 208 voxels on
  the maximum bend of 139.
* Against sequential rollback, Guard gained **0.587 points**. PHerc. 1447
  supplied 1,191 of 1,622 extra successes. The largest loss was 217 on
  the same 139 window. Against plain Gaussian, Guard lost **0.101 points**
  overall and 238 voxels on that window.
* All three Gaussian variants coincided on the five controls. Together
  those windows gave each Gaussian variant 48,534 successes versus
  48,489 for Guard and bicubic. Guard lost four comparisons and won one.
  None of these arms had an affected cell on the controls.

## Interpreting a failure site

The geometry columns cover the full 79 × 79 pixel cells of each 80 × 80
stack, not just samples near its smaller physical box. All comparisons are
against the native bicubic triangle flags over the signed depth interval.
The [local triangular test](../../METHOD.md) checks four triangles per cell
by including both diagonals. It does not rule out nonlocal crossings or
tell which sheet supplied an intensity.

* `new_cells` counts previously clear cells with any new failing triangle.
* `new_triangle_sites` counts cells with any newly failing triangle even
  when some other triangle in that cell already failed.
* `new_triangles` counts individual newly failing triangle bits.

Plain Gaussian introduced 866 newly failing triangles in 288 cells. Of
those cells, 221 were previously clear and 67 already had another failure.
Its total affected cell count was 7,001, compared with 5,960 for Guard and
13,100 for bicubic. These are geometry counts, separate from the measured
CT outcomes above.

## Reproduce offline

Build the package and retain the [operator exports](../holdout/OPERATOR.md)
using `--keep-exports`. Keep each stack's numbered TIFF layers, status TIFF,
geometry NPZ and render JSON together. The script also needs `operator.csv`
and the pinned local input cache to render the Gaussian alternatives and
score predictions against source CT. It performs no downloads.

```sh
python -m evidence.boxes.gaussian_controls ../rayguard-evaluation/inputs ../operator-check ../gaussian-check
```

Use a new output directory. The replay checks the 100 original stack and
status hashes, rechecks the triangle flags and regenerates all three
Gaussian stacks in temporary folders. The [production backprojector](../BACKPROJECT.md)
receives only the saved stack and its sidecars. The script verifies
coverage and success counts at two, five and ten levels against all 125
original method-window results before writing [individual rows](tables/gaussian_windows.csv)
and [paired summaries](tables/gaussian_summary.csv). Compare those two
files to the outputs in the new directory. [Data terms and credit](../../DATA.md)
apply to all derived examples. These results concern local CT recovery,
with no assertion about reading or ply identity.
