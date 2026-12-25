# Fixed-target CT reconstruction protocol (v1)

Locked before receiving any CT crops, meshes or output stacks, 2026-12-25 UTC.
This is an independent measurement of the local volume represented by a stack with
known sample positions. It does not identify fibers, layers, ink or readable text.

## Inputs

`ct_validation.evaluate(ct_zyx, reference_xyz, offsets, methods, core=None)`
accepts an isotropic local CT array indexed [z,y,x], a single fixed native
bicubic center grid [h,w,3] in local XYZ voxel coordinates (integer = voxel
center), strictly increasing symmetric unit-step offsets, a mapping
`{id: (centers_xyz, unit_directions_xyz[, stack_dhw])}` and an optional
fixed boolean [h,w] reference mask. Keep a guard band around the core.
For example, score the central 40 by 40 centers of an 80 by 80 patch.
Default mask excludes a two-pixel rim. Use the same guard across methods.
The CT crop must include at least one extra voxel around all target voxels.

Require every method to supply the same finite H × W × D sample budget in the CT
field of view. No site can be cropped, masked or dropped. Check length of each
direction, sample positions and center displacement. Signed offsets are fixed
in voxel units. Re-evaluate the intensity at every site independently by trilinear
interpolation of the true CT. If an exported stack is present, compare its raw
intensities against this independent calculation and score the exported stack.
Include all methods in the same intensity units and with the same quantization.
Do not score a claimed renderer gain from a stack that fails the sampling check.
The caller should additionally audit tilt against the actual native directions.

## Target and primary score

1. Pick all integer CT voxel centers whose nearest fixed reference grid point lies
   inside the core and is at most max(abs(offsets)) voxels away. Exclude exact
   core/guard distance ties. This is a constant-radius tube around discrete
   centers, not a material label or an estimate of whether a voxel is papyrus.
   Selection depends only on the shared reference geometry and requested extent,
   never on any rendered image, method success, warning map or collision.
2. Decode each target from its 8 nearest rendered samples in 3D, using normalized
   inverse-square Euclidean distance weights. At coincident sites use an exact
   intensity. Use every sample, including guard rays, and never drop targets
   even when the nearest sample is far away. No fitting, parameter learning,
   smoothing of input CT, masks, outlier clipping or intensity normalization.
3. Primary score is mean absolute error in source CT units on the full fixed
   target set, lower is better. Compare paired changes on each patch. Within
   each mesh, average per-patch relative changes against the native method
   with equal patch weights, and report patch win counts, ties and worst
   regressions. Separate preselected bent patches and controls. For an exactly
   zero baseline MAE, report absolute changes separately. Never pool billions of
   correlated voxels as independent replicates. For cross-mesh summaries give
   meshes equal weight and retain the per-mesh results. A gain here measures
   recovery by this fixed geometric decoder only.

## Diagnostics against misleading effects

* Report root mean square error, mean signed bias and mean absolute error
  weighted by six-neighbor CT variation (sum of absolute differences), which
  gives high-contrast transitions more weight. Zero total variation makes the
  latter score undefined. Also report nearest-only MAE to test sensitivity to
  decoder smoothing.
* Count unique target bins actually visited by rounding each sample to its
  nearest integer voxel center (half ties round up). Multiple observations of
  one bin count just once. Report repeated bin hits too. Voxel phase affects
  this count, so include mean and p95 continuous nearest-sample distance and
  fraction farther than one voxel. Count only fixed target bins for coverage.
* Report the same scores on inner, middle and outer thirds by unsigned distance
  to the nearest reference center. These are physical-distance strata, not
  depth-index strata, and need not contain equal numbers of targets.
* Check unchanged centers separately. A displaced native linear mesh is a
  useful alternative with different registration, never a fixed-center win.
  The benchmark cannot certify absence of folds or global overlaps. Real
  CT gains require separate geometry and tilt tests, fixed-center smoothing
  baselines, and checks for new risks or crossing adjacent material.
* Keep anonymous result summaries before method IDs are revealed. Do not tune
  the protocol, objective or patch sample on blind results. Any later exploratory
  observations should be labeled separately. Keep CT inputs private and report
  only aggregate metrics. No source images or identifying content are needed.
