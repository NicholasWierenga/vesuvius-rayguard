# Optional repair of rounded sampling trajectories

The reference solver checks continuous, straight sampling rays. The float32 query coordinates sent to the CT sampler form a slightly different path. Near a collapse, rounding alone can make a formerly positive triangle nonpositive. The optional `--rounded-gate` step tests the actual sequence of coordinates, adjusts the proposed directions locally, then samples the CT at the updated positions. It leaves the bicubic centers and requested depth offsets fixed. It does not fill or discard pixels.

Use it for **one untiled ROI with 28 unit-spaced layers**. Flipping depth order is supported. Without this flag, the solver and file formats behave as before. Both C++ libraries require a rebuild after source changes. The optional checker requires signed 128-bit integers as provided by the tested GNU compilers on x86-64.

~~~sh
python -m rayguard.build
python -m rayguard.rounded_gate
python -m evidence.demo ../ray-cache ../checked841 --sample 0841 --roi 600 1760 80 80 --rounded-gate
python -m evidence.check_demo ../checked841
python -m evidence.rounded.verify --demo ../checked841 --out ../verified841
~~~

The demo uses the [public CT sources and credits](DATA.md). Choose fresh output paths. On the [documented PHerc. 841 counterexample](evidence/rounded/README.md), guard without this option had 1,325 affected cells on the continuous model and 1,327 on the actual 27 rounded steps. With the option, the independent integer checker measured 1,325 on both. It found **zero newly failing full-path triangles**. The repair moved two rays. Thirty-eight actual query positions changed by at most 0.00101 voxel. All decoded integer TIFF values and analytical status codes stayed identical. Two sample positions on already affected rays still have analytical status 3 but a rounded-path warning.

For a registered local scan, supply the same TIFXYZ and complete level-zero CT array described in the [main documentation](README.md).

~~~sh
python -m rayguard mesh.tifxyz scan.zarr/0 checked --roi 600 1760 80 80 --mode preserve --rounded-gate
~~~

The rendered stack keeps all layers. A new `rounded_gate` entry in `render.json` records violations detected in the proposal, local adjustments, fallback resets, the number of final edited rays and their largest modeled tip displacement. `status.tif` still records CT support and **analytical** depth reach. The optional step does not reinterpret those codes as rounded-path labels. Keep the geometry sidecar.

## What the two modes protect

- **Guard** rejects a new full-span triangle failure relative to the original bicubic field. A triangle that was positive everywhere on the native rounded path must stay positive across the requested rounded path. A triangle that already failed somewhere can still fail at a different depth. A newly failing outer tip can therefore coexist with zero new full-span failures.
- **Preserve** additionally requires that each signed layer position reached from the center without a native rounded failure keeps that local property. This commitment is to the discrete queried positions under the piecewise interpolation below. The original analytical test still checks continuous per-ray intervals.
- Neither choice prevents contact with nonadjacent rays, verifies the papyrus sheet, detects a missing CT chunk, guarantees in-volume coverage after a tilt or establishes readability. Use the exact all-layer checker when reviewing a new field. Do not extend the requested range without solving again.

## Two previously opened panels

These results are an exploratory follow-up. The earlier scores and two specific failure cases were already known. The repair was developed on 12 other bend crops, then fixed before this comparison. There was no new training. The two panels below are reported separately. They do not support a claim of independent blind confirmation.

| Panel and method | Affected rounded cells | New rounded triangles | Positive positions gained | Positive positions lost | Edited rays vs proposal |
|---|---:|---:|---:|---:|---:|
| Original 12 bends, native | 10,553 | 0 | — | — | — |
| Guard | 5,754 | 2 | 31,150 | 2,561 | — |
| Guard + local repair | 5,752 | 0 | 31,150 | 2,555 | 2 |
| Preserve | 4,019 | 16 | 32,880 | 42 | — |
| Preserve + reset only | 5,010 | 0 | 28,237 | 0 | 5,535 |
| Preserve + local repair | 4,002 | 0 | 32,895 | 0 | 17 |
| Additional 20 bends, native | 13,100 | 0 | — | — | — |
| Guard with or without repair | 5,961 | 0 | 43,267 | 1,110 | 0 |
| Preserve | 4,150 | 12 | 41,801 | 31 | — |
| Preserve + reset only | 5,345 | 0 | 36,030 | 0 | 5,905 |
| Preserve + local repair | 4,138 | 0 | 41,804 | 0 | 12 |

A cell counts once if any incident triangle fails under either diagonal. A new triangle compares the union of failures over the entire requested depth range against the same union on the native coordinates. The different question of whether either tip newly fails left 110 such cells under guard and 105 under repaired preserve on the 20 bends. All nine clean control windows across the two panels retained their proposals. The [original](evidence/results/rounded_gate_original.csv) and [additional](evidence/results/rounded_gate_additional.csv) tables include every method and case.

## Does the correction preserve the useful signal?

On the original twelve bends, guard’s two edits changed no measured CT values. The seventeen preserve edits changed two of 2,150,400 integer samples. Neither changed any analytical mask byte or the count of qualifying 16² and 32² blocks, and all primary paired error reductions rounded to the same hundredth of a percent as before the repair. [Changes in query locations](evidence/results/rounded_motion_original.csv).

On the additional twenty bends, preserve’s twelve edits moved 122 rounded query sites by at most 0.00132 voxel. No decoded uint8 samples or analytical status bytes changed. Its count of profiles meeting the spacing and endpoint screens rose from 118,698 to 118,717 out of 128,000. All 242 qualifying 16² blocks and 48 qualifying 32² blocks were retained in aggregate. [Actual coordinate movements](evidence/results/rounded_motion_additional.csv).

For the [fixed CT-box task](evidence/boxes/README.md), recover each 24³ box from saved stack intensities and their coordinates, then count predictions within five 8-bit levels. Missing predictions count as misses. The denominator is all 276,480 targets across the 20 bends.

| Method | Inverse-square weighted hits | Nearest-sample hits | Screened profiles |
|---|---:|---:|---:|
| Bicubic | 196,615 | 183,046 | 107,368 |
| Linear | 199,885 | 184,260 | 120,261 |
| Capped Gaussian σ10 | 200,750 | 186,128 | 117,483 |
| Gaussian σ10 + simultaneous analytical rollback | 198,672 | 184,564 | 114,350 |
| Guard, with or without trajectory repair | 200,470 | 185,876 | 118,491 |
| Preserve | 199,797 | 185,553 | 118,698 |
| Preserve + reset only | 199,530 | 185,348 | 117,957 |
| Preserve + local repair | 199,797 | 185,553 | 118,717 |

The result is preservation of signal under a more demanding geometric test. Plain capped Gaussian smoothing still led recovery while introducing 865 new rounded full-path triangle failures. Linear retained the most screened profiles while moving centers. Direct reset of preserve changed 131,107 integer samples and lost 267 weighted hits. The local repair matched the earlier counts on this task. The threshold and chosen bend boxes do not establish improved reading.

## CPU cost and scale

Measurements on PHerc. 841 use the fixed 80² ROI above and a 512² geometry-only window centered on it, at X 384 Y 1544. The larger window had 212,288 supported profiles, including masked areas and boundaries in its canvas. Single-thread measurements on a shared Windows host time the direction solver and postprocessor separately. Gate cost includes checking the input directions, computing the original analytical obligations and rechecking the repaired field. CT I/O, rendering, compilation, reporting and the independent integer audit are outside the timer.

| Region | Mode | Solver wall, ms | Added wall, ms | Solver CPU, ms | Added CPU, ms | Exhaustive gate wall, ms |
|---|---|---:|---:|---:|---:|---:|
| 80² | Guard | 75.61 | 15.92 | 74.65 | 16.37 | 38.38 |
| 80² | Preserve | 334.05 | 18.78 | 328.12 | 17.86 | 47.19 |
| 512² | Guard | 1,819.74 | 320.16 | 1,765.62 | 312.50 | 668.65 |
| 512² | Preserve | 7,372.47 | 390.34 | 7,145.83 | 369.79 | 771.39 |

Wall values are medians after one untimed warm-up. CPU is average process time. For 80² there were nine solves and 21 local repairs. For 512² there were three solves and three repairs. The exhaustive checks used ten and one timed runs, respectively, so the last column is only indicative. Timing will vary with contention, compiler, geometry and the frequency of repairs. [80² timings](evidence/results/rounded_cost_80.json) and [512² timings](evidence/results/rounded_cost_512.json).

On the 512² region, guard needed no edits. Preserve started with 59 newly failing rounded triangles in 50 cells, with 134 lost positive positions. The repaired profile field had zero such failures or losses, 13,313 affected cells in all versus 13,371 before, and 56 changed rays. A direct reset would have changed 29,224 rays and left 17,538 affected cells. The largest actual coordinate movement was 0.00688 voxel. The JSON timing record’s `max_tip_edit` is the ideal displacement before coordinate rounding. [Actual site motion](evidence/results/rounded_motion_large.csv) is computed from the two float32 query arrays. The large-region test does not evaluate CT reconstruction.

## Which numerical quantities are checked?

1. Traverse both triangulations of every changed pixel cell. Skip unsupported triangles. Each stored coordinate is formed with a float32 multiply and a separate float32 addition. Interpolate the resulting positions linearly between each adjacent pair of layers. The original and corrected paths use the same convention.
2. A fast screening test compares the smallest analytical determinant to an upper estimate of the perturbation from coordinate rounding. For a query at point P along a unit direction up to 13.5 voxels, use an address error of 2⁻²⁴ × (‖P‖ + 28) in Euclidean norm. The edge and unit-step direction errors are at most twice this. Expand the determinant bound with both edge norms and the direction error and add a numerical cushion. Only triangles whose minimum exceeds this bound skip exact enumeration. The Python API offers `exhaustive=True` to bypass screening.
3. For unresolved triangles convert each coordinate axis to integers using a power-of-two scale. Check exact conversion and arithmetic ranges. At each of the three corners, the determinant on a step has the form c(1−s)² + (c+d−a)s(1−s) + ds². Nonpositive endpoints fail. With positive endpoints, an interior contact occurs when a−c−d is positive and its square is at least 4cd. Split the middle step at zero for the signed reach. Unsupported scales or integer ranges fail explicitly. No approximate fallback is used.
4. On an offending triangle, try small tangent perturbations and a step toward the original direction. Check every incident triangle before accepting. A move must clear the target and cannot increase any other outstanding obligation. All candidate motions remain inside the rotation cap. If a violation persists, restore its changed vertices to their original directions and revisit incident triangles. Each fallback restores at least one more changed ray. This can propagate through a tightly connected bend. The outcome need not minimize motion.
5. The independent [integer checker](evidence/rounded/README.md) evaluates each full path using a separate quadratic predicate. Fast and exhaustive outputs agreed on the two measured panels and the timing examples. This is empirical verification on the stated data. Very different coordinate scales, compilers, fused arithmetic or altered layer spacing need separate validation.

## Applying the same repair to simpler proposals

We gave three capped σ10 Gaussian direction fields the same opportunity to repair actual rounded failures. This was a further comparison on the opened 20 bends. Simultaneous and sequential rollback first enforce the original guard model. A third variant uses the continuous reach constraint and zero approach sweeps, followed by the preserve version of the trajectory check. Both the centers and 28-layer input budgets are matched.

| Proposal after trajectory repair | Affected rounded cells | New full-span rounded triangles | Lost native positive positions | Weighted CT-box hits |
|---|---:|---:|---:|---:|
| Gaussian + simultaneous rollback | 8,057 | 0 | 27,168 | 198,672 |
| Gaussian + sequential rollback | 7,620 | 0 | 22,380 | 198,848 |
| Guard | 5,961 | 0 | 1,110 | 200,470 |
| Gaussian + continuous rollback | 10,995 | 0 | 0 | 197,953 |
| Preserve | 4,138 | 0 | 0 | 199,797 |

Each of the first two Gaussian arms had one additional rounded triangle repaired, with no change to CT-box hits. The continuous Gaussian arm needed no extra edits. The [matched data](evidence/results/rounded_gate_gaussian.csv) include the unrepaired alternatives. The evidence favors guard when the objective is signal retention under the full-span constraint, and preserve when retaining every previously positive rounded depth position is also required. Neither comparison covers all tuning choices or all locations.

## Reproduce the follow-up

Use the original test cache prepared under [REPRODUCE.md](REPRODUCE.md) and the separate, already populated [five-mesh replay directory](evidence/holdout/README.md). The latter contains the verified lock files and inputs. Run the two build commands above first. The following checks use local inputs and fresh destinations. Keep assertions enabled.

~~~sh
python -m pytest -q tests/test_rounded_gate.py
python -m evidence.rounded_gate_study ../ray-cache ../original-repair --original
python -m evidence.rounded_gate_study ../rayguard-evaluation ../additional-repair
python -m evidence.rounded_matched ../rayguard-evaluation ../matched-repair
python -m evidence.rounded_gate_cost ../ray-cache ../repair-cost
python -m evidence.rounded_gate_motion ../ray-cache ../motion-original.csv --panel original
python -m evidence.rounded_gate_motion ../rayguard-evaluation ../motion-additional.csv --panel additional
python -m evidence.rounded_gate_motion ../ray-cache ../motion-512.csv --panel large
~~~

Every unique set of positions is sampled at most once per window in the signal replay. Identical proposed fields reuse their measured stack scores. The scripts read the saved TIFFs and masks, test their shape and reproduce the original physical targets. The comparison and timing tools compile the independent checker under the requested output directory. The numerical check, measured intensity scores and operator filters remain separate. The supplemental CSVs contain no source intensities or rendered imagery. The original [data terms and credit](DATA.md) apply.
