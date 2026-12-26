# Paired Reader v3 comparison for RayGuard

The module consumes registered Reader score fields and Boolean populations. It never reads CT, runs a model, changes geometry or searches for a favorable mask. The study owner must supply the frozen renderer outputs. The single-panel function returns JSON-compatible data. The optional bundled form retains bootstrap draws in memory for a fixed PHerc1447 equal-panel summary.

~~~python
from stats.paired import panel_summary, panel_bundle, aggregate

# ink is inklabels > 127. reviewed is the complete mask > 0.
report = panel_summary(ink, reviewed, scores, seeds, seed=4)

# To combine PHerc1447 use panel_bundle instead of calling panel_summary again.
bundles = {}
for index, (name, ink, reviewed, scores, seeds) in enumerate(roster):
    bundles[name] = panel_bundle(ink, reviewed, scores, seeds, seed=4 + index)
individual_reports = {name: bundle[0] for name, bundle in bundles.items()}
macro = aggregate(bundles)
~~~

Use one score per reviewed UV pixel in its original panel position. Scores are a mapping keyed by bicubic, guard, linear, gauss10 and rollback. Each value is a float32 H × W unrounded four-mirror mean, a float32 4 × H × W array of inverse-flipped views, or a path to one such NPY file. For large panels use paths. Strips of 128 rows are read, averaged as needed and aggregated without loading all score arrays. No pickle loading. A nonfinite mean at a reviewed pixel is an error. The caller supplies the label mask without intersecting it with support, post-correction success, informative CT, or prediction differences. Every reviewed pixel, including a zero-fill region, enters the all population.

Additional fixed Boolean H × W masks are supplied by the geometry stage. Each intersects the same reviewed population. They can overlap and are never pooled.

- **affected** covers vertices incident to failing triangles in unguarded bicubic geometry.
- **inner** uses the unguarded geometry interval corresponding to the reader's actual layers.
- **halo24** uses the fixed 24-pixel Chebyshev dilation of the failed cells.
- **visible** is an exploratory subset where at least one of the 17 sampled bytes changed under guard. This subset is selected by the intervention and has a different interpretation. It does not establish a prospective targeting result.

No part of the scorer changes the supplied masks. The all, affected, inner and halo24 comparisons do not require changed intensity or successful correction. A Reader score may change even far from the local repair because neighboring inputs and normalization can change.

## Endpoints

All ordered comparisons are left minus right. Report each of guard, linear, gauss10 and rollback against bicubic, plus guard against each of linear, gauss10 and rollback. Linear can move the center locations. Separate it from the fixed-center alternatives. An improvement over bicubic alone cannot resolve the effect versus the other controls.

- The metric_order array is AUROC, AP and FPR80. Multiply the float32 score by 255, clip to byte range and truncate. AUROC grants half credit for ties. AP uses average precision at each distinct threshold, weighted by the increase in recall. FPR80 is the false-positive fraction at the highest inclusive threshold achieving at least 80% recall. Smaller FPR80 is favorable. This threshold uses evaluation labels and gives an operating-point diagnostic only.
- raw_order contains signed, absolute, label_aligned, signed_positive and signed_negative. For a raw score difference d, these are mean d, mean |d|, mean (2y−1)d for binary label y, and mean d in each class separately. Positive label_aligned means a higher mean score assigned to the annotated class. This is a directional diagnostic for uncalibrated Reader scores. It is neither a text reading nor a calibration estimate. changed_raw and changed_byte count reviewed pixels with exact raw or byte differences.
- Ranking measures require both classes. Missing rankings and undefined raw means are null. A one-class or empty subset still reports its counts. Arithmetic means of panel rates and metrics use equal panel weights. All count fields are sums. A missing endpoint on any included panel makes that macro endpoint unavailable. Never pool the PHerc0841 study into a PHerc1447 average.

## Spatial support and uncertainty

Use occupied UV blocks of 256 × 256 pixels, partial edges included. Repeat with 512 × 512 as sensitivity. Blocks start at the panel's local upper-left corner. Within each population and size, enumerate occupied blocks in row-major order and draw as many as occupied, with replacement, 2,000 times. Reset the NumPy generator with the prespecified panel seed 4 + index. The same integer multiplicities apply to every aligned score map and comparison in that population. Recompute complete ranking measures, raw means and class-conditional means on the resampled population. Exclude any class-deficient draw for every method in that population together and report the valid count. Do not replace omitted draws.

The number of similarly populated blocks is approximated by (sum n)² / sum n² for reviewed counts n. Calculate it again separately for each class. This measures spatial concentration only. It does not recover a sample size of independent observations.

A descriptive paired percentile interval requires all of the following conditions.

1. At least ten occupied blocks overall, with at least five blocks containing each class.
2. At least five effective blocks overall and three per class.
3. At least 1,900 usable replicates.
4. For ranking intervals, at least five blocks with a byte difference for this pair. For raw intervals, at least five with a raw change. The original population and point estimate stay fixed.

These thresholds are safeguards against overinterpreting isolated changes. They do not guarantee coverage or adequate statistical power. Even when broken down into spatial blocks, nearby pixels and whole panels can share errors. For macro intervals, every panel must meet its individual support rules and at least 1,900 replicate indices must be jointly usable. Average paired differences at the same draw index across the independently seeded panels before computing limits. A report of precision or significance across panels, subgroups or comparisons would exceed this diagnostic. All intervals are marginal 2.5th to 97.5th percentiles without a family adjustment.

## Output

Each populations entry contains reviewed, positive and negative counts, scores by method, comparisons by ordered name and grids keyed by 256 and 512 as strings. For example, comparisons["guard minus bicubic"]["delta"] follows metric_order. Its raw mapping includes five unquantized changes and two counts. Each panel grid contains support diagnostics, valid_draws and comparisons. Each grid comparison gives ci95, raw_ci95, changed_raw_blocks, changed_byte_blocks and reasons. Interval arrays contain a lower vector followed by an upper vector in the declared order. Missing intervals are null. A reason about insufficient byte changes can coexist with an available raw interval. The aggregate grid lists any insufficient panels separately. Only the report half of a bundle is intended for serialization.

## Offline tests

Run python -B stats/test_paired.py with NumPy and one numerical thread. Tests cover mirror stacks and means, masked edge pixels including zero-valued scores, explicit tied ranks, degenerate subsets, invalid predictions, concentrated support, changes entirely within one byte, sparse differences, brute-force paired pixel replication, and fixed-roster aggregation. No real study predictions or labels were needed to develop these routines. The design follows the original local Reader protocol and the geometry definition in RayGuard revision 87d7fd9214cfc2f396fa0edd2a9102c53b5ae137. Source credits and license terms remain with those projects.
