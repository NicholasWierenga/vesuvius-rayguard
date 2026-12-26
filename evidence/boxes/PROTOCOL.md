# Backproject a locked physical CT box from an operator stack

Frozen 2026-12-26 UTC before this downstream analysis. The 25 acquisition
windows had already been opened by the earlier study. This is a follow-up
on the published selection, not a new blind validation or a reading test.

* Use all 20 bends and five controls from operator_replay. No filtering on
  effect size or solver. For each bend choose the 9 × 9 neighborhood with
  the most locally nonpositive native bicubic depth samples summed over
  both signs. Eligible window centers are rows and columns 20 through 59
  of the 80 × 80 export. Ties go to the center nearest row 40, column 40
  by squared distance, then lower row, then lower column. Use row and
  column 40 for controls. Count warnings from saved bicubic geometry alone.
* Round that native XYZ center to nearest integer (even on ties), subtract
  12 along each axis, and recover the 24 × 24 × 24 cube starting at this
  first voxel center. Require the whole box to be present in the acquisition.
  The aim is a local volumetric inspection at a curved part of the surface.
  The original center favors registered methods over a displaced linear grid.
* Use the real bicubic, linear, guard and preserve TIFF exports. Also render
  the capped Gaussian sigma 10 direction field at the same bicubic centers
  with simultaneous rollback to remove new triangle failures, using the
  current geometry checker. Keep all 28 layers, same signs and quantization.
  No comparison arm accesses source CT during backprojection.
* For every method backproject actual TIFFs and sidecars under the CLI's
  closed one-voxel radius and status 3 only. Primary readout is bounded
  inverse-distance-squared interpolation (IDW). Repeat with the nearest
  measured value. Both mask omissions; no extrapolation or missing-value
  filling. Report successful voxels within five 8-bit CT levels of the
  measured acquisition, divided by **all 13,824 box voxels**. Every missing
  prediction is unsuccessful. Five levels is a prechosen tolerance, not a
  validated reading threshold. Show two and ten levels as sensitivity checks.
* Report all-target coverage and mean absolute error on the common support
  intersection of all five methods in each box. Also report absolute error
  in signed differences across face-adjacent common voxels whose original
  CT contrast is at least ten levels. Reconstruct target values first.
  Use the source intensities only for scoring, never to set the boxes,
  select a method or fill unsupported voxels.
* Report paired counts, percentage-point changes and wins/ties/losses on
  bends separately from controls, against bicubic and Gaussian rollback.
  Weight windows equally (each mesh has four bends and one control).
  Keep all mesh and window identities and worst regressions. Target samples
  are correlated, not independent observations. The positive-status filter
  is local. A supported estimate may still mix plies or blur an edge.
