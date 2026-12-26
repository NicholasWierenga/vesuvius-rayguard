# Fixed hard-ray CT test, version 1

Frozen 2026-12-26 UTC before opening CT intensities for this study or seeing a
new solver. This is an additional exploratory development study. It leaves the
published RayGuard protocol and all of its scores unchanged. This panel uses
only the existing PHerc. 343, 306B and 211 development patches. For each mesh
use all four 80 × 80 bends and the existing control in cache/<id>.json.
No inference about new data or a blind split follows from these measurements.

## Fixed target populations

1. Build the native bicubic and released RayGuard (v1) geometry with the public
   defaults. Use all 28 half-integer signed offsets from −13.5 to +13.5 voxels.
   A **hard signed ray** must be in the central 40 × 40 pixels and its first
   singular depth must be ≤9 voxels in the same direction for both native and
   v1. Use both signs if both qualify. Record counts of all native affected,
   v1 residual and hard rays without any threshold adjustment. The final
   population is fixed by geometry before inspecting intensities.
2. For each hard signed ray, take every integer XYZ CT voxel whose projection
   onto the signed original unit ray has axial distance in [9,13.5] and
   perpendicular distance ≤1.75 voxels. Take a set union, so a voxel counts
   only once regardless of how many rays crossed it. Save every target in
   local ZYX array order. An outer layer tube includes surrounding voxels as
   well as the most directly sampled ones. This test intentionally asks for
   signal near the original failing path. That favors native registration
   and may penalize a large shift even if the new tissue is informative.
   Nearest-surface projection alone can exclude the inward side past a fold.
3. Construct a second set on the opposite signed segments of exactly the same
   hard rays. Score separately and report overlap. An outward loss can expose
   redistribution of coverage. Do not search for a better scoring population.
   A patch without hard sites is explicitly ineligible for these endpoints.
   Keep the eligibility counts, including all controls. A control with no
   targets is not a zero-error win.
4. Keep the complete raw target lists and signed ray indices privately with
   fixed per-layer budgets, shape and acquisition coordinates, plus reproducible
   hashes in aggregate reports. Do not distribute CT values or original images.

## Equal budgets and a fixed decoder

Each arm supplies 179,200 measured CT samples (80 × 80 × 28), the exact same
physical offset range, all in bounds. Use the public global float32 trilinear
sampler and quantized 8-bit exports. Retest the prism limits independently for
each direction field. A usable site has abs(offset) strictly less than the
first singular depth on that side. Invalid geometry cannot contribute.

* **Primary matched budget.** Zero orientation-failing sites available to the
  decoder. At each layer use exactly floor(0.95 × minimum count of positive
  samples across the fixed baseline arms listed below). The small reserve
  accommodates later arms. Counts use the full crop, including guard pixels.
  Apply the same three prechosen pseudo-random rankings to all methods,
  selecting each layer's highest-priority usable sites. Average the three
  results within each patch. Use NumPy PCG64 seeds 17, 83, 241, drawing one
  [28,80,80] array of uniform priorities per seed and retaining the smallest
  values, ties broken in row-major order. The test does not assess a
  deployable random thinning policy. It isolates useful signal at equal
  depth-by-depth counts and zero known local failures. A future solver short
  of that capacity is reported infeasible. Do not lower a budget after freeze.
* **No thinning.** Repeat with every orientation-positive sample. This is the
  direct usable-data diagnostic, allowing counts to vary. Also repeat with all
  originally rendered samples, including failures explicitly. The latter is a
  signal comparison with equal raw counts and no safety filter. No failed site
  is silently marked usable. Give every target one prediction in all modes.
* **Fixed baseline arms.** Use the released bicubic, linear, capped vertex,
  capped Gaussian σ5 and σ10, and v1 guard arms plus the existing Gaussian
  σ10 sequential rollback from evidence.ablate. Include the displaced linear
  center baseline for comparison. Count any new failing triangles, tilt,
  center displacement and lost depth statuses independently. Do not rank an
  arm with changed centers, >10° tilt or new full-interval failures as a
  feasible fixed-geometry solution. A solver can be feasible for the count
  benchmark while violating these separate geometry requirements.
* Reconstruct each fixed target with eight nearest sites using inverse squared
  Euclidean distance weights. Use exact coincident measurements directly.
  Use physical sample positions from the global float32 sampler. Main outcome
  is raw CT mean absolute reconstruction error on the failing-side tube at
  matched budget. Also report nearest-only MAE, nearest distance, fraction
  within one voxel, and signed first-difference MAE over every face-adjacent
  target pair in the tube. The last measure checks local contrast recovery,
  including high-frequency variation and noise. Report the high-contrast
  subset with truth difference ≥ the 75th percentile of nonzero absolute
  differences, inclusive of ties. No clipping or abstention on hard voxels.

## Reporting

Average patchwise percentage error reductions relative to v1 within each
mesh, then weight contributing meshes equally. Report coverage, win counts,
worst losses, seed sensitivity and per-patch counts. Keep opposite-side scores
and unthinned comparisons separate. Tiny or absent eligible groups on a mesh
limit interpretation. This test measures access to a fixed local CT signal,
cannot assign a sample to a particular ply, and does not certify global
injectivity, material boundaries, or readability. The prior study's broad
fixed-target CT score remains necessary to check losses elsewhere.
