# Registered CT-box recovery, prospective v3 protocol

Specification frozen 26 December 2026 UTC before scoring this task on either
development data or the new panel. Prior experiments compared registered
physical boxes anchored on warning-dense pixels. This task fixes the anchor
at the geometric middle of every selected raster regardless of local
curvature, warnings, CT intensity, solver identity or sampling outcome.
The prior study remains separate. The direction solvers do not fit CT values.

## Inputs, fixed targets and eligibility

The sealed replay calls
`score.evaluate(ct_zyx, origin_zyx, native_xyz, offsets, arms)`.
The source CT is an isotropic uint8 crop in ZYX order, with a global integer
origin in the same order. The native bicubic centers and every method's
positions are in global voxel XYZ order. Surface pixels are indexed by
row and column. Each opaque arm maps to (centers, directions, stack, status).
Centers and directions are finite float32 H by W by 3. Stack and status
are the actual uint8 D by H by W measurements and sidecars. The requested
offsets are float32 −13.5 to +13.5 inclusive in unit steps. All methods
must supply the complete 28 H W samples at these same depths, with unit
directions. Status 3 indicates a supported, locally positive sample and 1
a supported warning. Reject incomplete data; do not silently drop a site,
arm or patch. Check bounds in the global float32 address convention.

For every preselected patch, use native_xyz[H//2, W//2], round its three
components to the nearest integers with ties to even, subtract 12 from each
and use that point as the first voxel center of a 24 by 24 by 24 cube.
All 13,824 integer targets must be present in the source CT. Use the whole
stack including guard pixels for decoding. The cube is fixed even when a
method moves the center. This is meaningful for maintaining registration.
It can favor methods retaining the original location. No method obtains a
separate target box. Do not use intensities to choose boxes or samples.
Assess all eligible windows specified in the panel manifest without any
post hoc exclusions. Keep bends and controls separate.

## Primary task

An operator needs a local inspection box in the original scan coordinates
from an exported stack, without the source volume. Follow the released
backprojector. A target can use only status 3 samples within a closed
Euclidean radius of one voxel. Weight intensities by inverse squared distance,
using a single exact measurement at zero distance. Break nearest ties with
the smallest row-major (layer,row,column) index. Compute sample addresses
in global float32, distance and sums in float64 and final estimates in
float32. Mark absent predictions as missing. Only scoring accesses the
source intensities. Count targets successfully reconstructed to within
five 8-bit levels of the measured scan, inclusively, divided by **all 13,824
targets**. Every missing estimate is unsuccessful. Five levels is a prior
comparison convention, not a validated reading threshold.

Report the paired difference in success rate in percentage points against
native bicubic, linear, Gaussian σ10 with a 9.95° cap at unchanged centers,
that Gaussian with simultaneous and sequential rollback, and the prior
Guard solver. Apply the same procedure to every proposed method made
available in the frozen panel. Keep the paired counts and rank anonymous
methods before opening the key. Use equal weights within each mesh, then
equal weights across contributing meshes. Report wins, ties, losses, largest
loss and per-mesh changes. Report counts as well as rates. Individual CT
voxels and nearby windows are correlated. Do not use independent-voxel
significance tests or extrapolate to an entire scroll population.

## Secondary checks predeclared here

* Repeat with nearest-only copying from the same eligible sites. Report
  two- and ten-level tolerances alongside five. Report covered count and
  mean nearest distance on covered voxels. Compute MAE on the intersection
  of covered targets across all arms for the same mask and decoder. This
  last metric is diagnostic and depends on the comparator set.
* Test local contrasts on face-adjacent target pairs whose measured signed
  difference has absolute magnitude at least ten CT levels. Count the
  fraction with both estimates available and absolute **signed difference
  error** at most five levels. Missing endpoints fail, never remove a pair.
  A patch with no eligible pair has no contrast rate. This measures fidelity
  to local intensity variation including scan noise and adjacent material.
* Repeat with all supplied measurements, including explicit orientation
  warnings. This is the same raw sample budget and an unsafe sensitivity
  analysis only. Never call this output safe.
* Repeat after matching the exact number of usable samples separately at
  every depth. The budget is the minimum positive count across all frozen
  arms at that depth. Use shared deterministic layer priorities generated
  by NumPy PCG64 seeds 17, 83, 241. For each seed draw a [28,H,W] uniform
  array and select the smallest priorities among each arm's positive sites
  at each depth. Resolve equal priorities by row-major order. Use all shared
  eligible sites when tied for the minimum. Average per-patch results over
  these three common rankings and retain all three runs separately. This
  comparison is conditional on the frozen set of arms. It cannot identify
  which method added signal if a sample-starved arm controls the quota.
* Record counts of requested, warning, usable and matched samples at each
  depth. Log wall time separately from deterministic score output. Run on
  one CPU thread. Keep extrapolation, image filling, model training and
  ink or layer identification outside this task.

## Development and presentation

Use only the prior twelve bends and three controls of PHerc. 343, 211 and
306B for development. Their existing 80 by 80 exports use the same center
rule, with different context from the new 128 by 128 panel. Check synthetic
ties, holes, exact matches, tolerance boundaries and the production TIFF
backprojector. Freeze source before the sealed replay. Do not tune using
fresh outcomes. Publish only non-reconstructive summaries with attribution,
all adverse comparisons and limitations. No reading claims.

