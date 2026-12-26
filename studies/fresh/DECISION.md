# RayGuard v3 pre-opening decisions

The candidate is the six-sweep Gaussian-initialized projected solver in
rayguard.spaced, followed by its built-in conflict handling and no other
repair. A mechanically matched alternative is rayguard.gaussian_revert.
The two supervisor-provided rounded repairs apply only to Guard and Preserve.
The original geometry, 28 offsets at ±13.5, 16 geometry and 14 intensity
windows, arms, CT scorer and timing plan were fixed independently. All
solver choices were made on previously used development data. The harmonic
field alternative is retired.

The primary end-use task remains recovery within five CT levels from
positive supported exported samples on all 24³ physical targets as in
fidelity/PROTOCOL.md, including missing outcomes as unsuccessful. Report
equal-mesh means, totals and adverse cases separately for bends and clean
controls. Also report the matched quota, changed centers, orientation/gap
regressions, supported complete-profile losses and native timings. Runtime
tiers are descriptive comparisons, never a filter for removing a rival.

A secondary, operational task uses only whole profiles that can actually
be retained in the standard profiles.npz format. Use the same 24³
targets, thresholds and predictor. Suppress a profile if any status is not
3, a same-layer horizontal or vertical neighbor lies below 0.25 voxel, or
an incident rounded endpoint triangle fails at either end. These are
v2 packer rules, fixed before this experiment. Report total eligible
and gains/losses vs native. Use all survivors and also use a matched
number of complete profiles, the minimum across all arms per window.
Select by a shared permutation of whole columns in raster order, using
PCG64 seeds 17, 83 and 241 independently, then average over the seeds.
Do not reassign depths. The exact implementation is lead/packscore.py.

A broad superiority claim requires no new full analytical failure, no new
rounded full-span failure, no complete-profile regression or measured
support loss and a practical recovery advantage on the main task vs
linear and the best simple global smoothers, including matched budgets
and CPU cost. Different centers do not disqualify linear from comparison.
A modest secondary-only gain, worse primary result, adverse mesh or
timing tradeoff will be disclosed. If simpler controls remain competitive,
recommend holding a prize or general adoption claim. An exact sampling
acceleration can be evaluated separately from the correction claim.
Sparse Zarr fill is not measured CT. Two windows with fill touching taps
are retained in geometry and excluded from intensity scoring only.
