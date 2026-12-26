# Preserve the original depth intervals

Use this opt-in correction to retain the original bicubic intervals in the analytical ray model. The original `guard` solver protects triangles that pass throughout the entire request. On a triangle that already folds, it can move the first problem closer to the center. **Preserve** adds a check on each side of each pixel. A ray that stays locally positive through depth +6 keeps that much reach even if it still folds at +10.

```sh
python -m rayguard mesh.tifxyz scan.zarr/0 new-output --roi 1440 3240 80 80 --mode preserve
```

To try the pictured region with public noncommercial CT data, run the [setup commands](README.md#try-it-on-papyrus), then use the following commands. The verifier reads the saved layers, flags, depth order and both interval maps back from disk.

```sh
python -m evidence.demo ../ray-cache ../interval-demo --sample 0306B --roi 1440 3240 80 80
python -m evidence.check_demo ../interval-demo
```

![Depth cross-sections on a development crop of PHerc. 306B, showing local warnings, recovered depth samples in green and newly lost positions in red.](evidence/figures/intervals.png)

This is a **development** example selected to show a regression. On the PHerc. 306B bend with the largest number of losses in the initial development set, guard gains 5,483 positive positions and loses 2,842. Preserve gains 5,112 and loses zero. The row shown has the most losses under guard. The warning strips apply to that row, while the counts cover all 80 × 80 pixels. Many failures remain. [Source and figure credit](DATA.md)

## Which mode to use

| Need | Use |
|---|---|
| Preserve existing bicubic pixel registration and avoid new full-range failures | `--mode guard`, the default |
| Also protect the original signed intervals on partially affected rays | `--mode preserve` |
| Fit a large ROI on a machine with limited RAM | Add `--stream --tile-step 640` to either mode |
| Extract reference stacks with no correction | `--mode bicubic` or `--mode linear` |

**Always solve the depth range you will actually use.** Reusing a direction field beyond that range can undo a local repair. In an exploratory check on the 12 development bends, testing the same preserve rays just 0.25 voxel farther out increased affected cells from 9,368 to 10,707. One voxel beyond the request the count was 14,893, worse than guard's 13,983. [Full development counts](evidence/results/development_v2.csv)

The geometric guarantee applies to the declared half-depth T, both choices of cell diagonal and the [piecewise affine pixel model](METHOD.md#test-the-actual-pixel-lattice). It covers neither global overlap nor every individual triangle's previous partial interval. A ray can still meet another sheet. A rotated ray can also leave the CT field of view. Check `outside_samples` and the support bit of `status.tif`. A clipped CT test lost in-volume support at previously positive positions without any loss of geometric reach. The renderer does not infer missing tissue.

## What changed on new papyrus

An independent agent locked five additional meshes, the geometry-only selection and all CT chunks before scoring the frozen solver. The new study includes 20 bends and five clean controls. Every method supplied 3,584,000 in-bounds sample sites on the bends and 4,480,000 including controls. The numbers below apply to bends, separately from the controls. The fixed-target decoder reconstructs CT values from stack intensities and their locations.

| Method | Affected cells | Depth positions gained / lost vs bicubic | Mean CT error ↓ |
|---|---:|---:|---:|
| Bicubic | 13,100 | 0 / 0 | 4.0741 |
| Linear with interpolated normals | 5,542 | 59,899 / 19,660 | 4.1220 |
| Gaussian σ10 with simultaneous triangle rollback | 8,058 | 28,388 / 27,195 | 4.0180 |
| Original guard | 5,960 | 43,258 / 1,112 | **3.9724** |
| **Preserve** | **4,131** | 41,809 / **0** | 3.9912 |
| Gaussian σ10 with continuous rollback, exploratory | 10,995 | 6,781 / 0 | 4.0386 |

Within the requested range of the analytical model, preserve left 30.7% fewer affected cells than guard and introduced no newly failing triangles relative to bicubic. Independent signed-interval checks found no contractions within the request. Guard and preserve matched bicubic on the five controls. Mean paired CT error decreased 1.98% relative to bicubic on the 20 bends. It **increased 0.52% relative to guard** and increased 3.38% on the seven windows with scored targets near guard's remaining failures. The original correction remains the default. The table compares fixed-target MAE among these six arms. In a [separate physical box task](evidence/boxes/GAUSSIAN.md), capped Gaussian smoothing without rollback won the aggregate count. [Holdout protocol, separate new-scan results, all regressions and replay](evidence/holdout/README.md)

A separate development study matched per-layer budgets of locally positive samples near severe residual bends. On eight eligible crops, preserve reduced reconstruction error by 4.30% on the side where the original rays failed but increased it by 6.55% on the opposite side. The deduplicated two-sided result was 3.03% worse. These observations do not identify which ply is preferable. [Matched-budget study](evidence/fidelity/README.md) · [Per-crop results](evidence/results/fidelity_dev.csv)

## Check the actual exported samples

[Full profiles](evidence/holdout/profiles/README.md) increased from 112,687 under bicubic to 122,536 under preserve over the new 128,000 bend pixels. Guard had 121,184. In exact model terms preserve adds 1,680 and loses 328 relative to guard. The preservation reference is bicubic. At sites newly positive under preserve, 2,584 of the 9,849 restored profiles still touched a close neighbor in the geometry comparison.

Finite sampling adds another limitation. In twelve development bends, **41** cells classified as clear in the continuous triangle model had a nonpositive one-sided determinant at a rounded endpoint. Guard had none in those particular examples. On the same development bends preserve also had **6.1% more** sites than guard within 0.25 voxel of a non-neighboring ray. See [rounded endpoint results](ENDPOINTS.md), [the full-slab test](SLAB_COLLISIONS.md) and [complete-vector export](PROFILES.md).

On the second holdout, a separate [signed integer check of the actual rounded samples](evidence/rounded/HOLDOUT.md) found 4,150 affected cells instead of 4,131 with preserve. Twelve newly failing triangles spanned 11 previously clear cells, and 31 previously positive sample positions lost that property relative to rounded bicubic. Guard had one more affected cell than predicted by the model there, but no new full-span failure vs rounded bicubic. Do not extrapolate this behavior to other crops.

The [native output replay](evidence/holdout/OPERATOR.md) matched all 17,920,000 decoded test intensities across four methods. Agreement with the sampler does not make the local model a proof of sample separation.

## How the solver enforces the constraint

For pixel i and sign s, the original limit L(i,s) is the shortest distance from the center to the first singularity of an incident triangular prism. Compare limits within [0,T]. A root exactly at T is a failure. For each triangle, maintaining the maximum of the three original vertex obligations on each side is sufficient. Then every incident prism reaches at least the obligation of each vertex, so taking the minimum over its incident prisms cannot shorten that vertex's interval. A separate check protects every triangle originally positive throughout the request.

1. Start at the guard solution. For a triangle, locate the minimum signed Jacobian across its three corners and its entire proposed interval. At a minimizing corner with direction N and signed depth t, write X and Y for the two displaced edges. The derivatives with respect to edge direction differences are `t (Y × N)` and `t (N × X)`. The minimizing direction also contributes `X × Y`. Project the resulting gradients into the tangents of the direction spheres, respect locked edges and constrain the angle to the original normal.
2. Try the full interval near recoverable bends. On severe bends, use the bicubic obligation and a fraction of guard's additional reach as an intermediate target. Alternate spatial sweep order. Reconcile original positive intervals explicitly, fading the proposal near violations. This is a heuristic proposal with no optimality claim.
3. Revert remaining violations to original rays until feasible. Try to recover some of the rejected motion with checked partial steps, considering all incident triangles. Then perform eight passes of local directional search. Each proposed move is tested against up to twelve incident triangles. Favor larger signed intervals and clearing a failed side. Never accept a new full-range failure or an interval shorter than the original local requirement. The implementation can reject a feasible proposal conservatively.
4. Recompute the complete output on float32 directions with float64 geometry checks. Fail closed on a new triangle, a contracted in-range signed interval or excessive tilt. For [streamed output](STREAMING.md), each verification block reads a one-pixel halo, and only its interior owns the resulting interval counts. Borders always have the native direction. Locking tiles can reduce how much the solver repairs.

The [numerical kernel](rayguard/kernel.cpp) rechecks nearly double roots at the stationary point using displaced edges. A relative inward allowance of about 1.14 × 10⁻¹³ helps catch roots at closed endpoints. Extremely near misses can still be flagged conservatively. An almost antiparallel smoothed mean has an ill-conditioned tangent, so it is skipped for initialization. [Contact tests](tests/test_contacts.py) · [Interval tests](tests/test_preserve.py) · [Join regression](tests/test_preserve_halo.py)

## Reproduce the extension

```sh
python -m evidence.preserve_check ../ray-cache ../preserve-development.csv
python -m evidence.fidelity.replay ../ray-cache ../fidelity-run
python -m evidence.fidelity.compact ../fidelity-run ../fidelity-dev.csv
python -m evidence.interval_figure ../ray-cache ../intervals.png
```

The fidelity and streaming replays use the pinned local development cache. Populate it with the development steps in [REPRODUCE.md](REPRODUCE.md). The new [holdout](evidence/holdout/README.md) uses its own source pins and workspace. These studies measure geometry and reconstruction of nearby CT signal. They provide no evidence of new reading or ink recovery.
