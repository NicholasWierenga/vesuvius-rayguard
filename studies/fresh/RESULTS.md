# Fresh bend comparison on one CPU thread

**Decision.** Keep Spaced experimental. It retained all 147,702 previously
accepted complete profiles and added 6,001 on the ten bends with verified
CT. Capped Gaussian σ10 recovered 113 more target voxels on the primary
task in about half the time. The change is most useful when existing
registered profiles must survive and the user is willing to spend more
time on geometry. Linear was competitive or better at several tasks
and moved centers by as much as 3.80 voxels on this panel.

## How the comparison was run

AI agents developed the implementation and performed independent
computational checks. The controls, source selection, geometry, CT
eligibility, treatment code and evaluation rules were fixed in stages
before scoring. The scorer and two independent audits worked with hidden
method names. The method key was opened after recording the score hashes.
This is a small internal experiment with correlated samples and no external
human validation.

The four held-out TIFXYZ meshes were PHerc. 139 windings 057 and 023,
PHerc. 1447 winding 062 and PHerc. 9B. A predeclared reserve replaced
PHerc. 814, which lacked sufficient bend proposals. This panel covers
previously unused segments and windows, and does not hold out whole
scrolls. A seeded, shifted 32-pixel grid selected 128 × 128 windows with
complete geometry. A bend needed a bicubic warning in the central 24 × 24
region. Each mesh contributed one random choice from each severity
tertile and one clean control. This deliberately favors bends and cannot
measure how often they occur. Seven missing Zarr payloads touched
required CT addresses on two PHerc. 9B windows. The affected windows
remain in geometry counts only. No replacement or synthetic CT fill was
used. PHerc. 9B therefore has one bend in the CT comparison and carries
one quarter of the equal-mesh average.

Every method uses 28 offsets spaced one voxel apart from −13.5 to +13.5.
The registration target is the 24³ cube starting 12 voxels before the
rounded bicubic center of pixel [64,64] on each axis. The decoder uses
supported positive samples within one voxel and inverse squared distance
weights. It counts a target if the estimate differs from measured CT by
at most five 8-bit levels. Missing estimates fail. This threshold is an
engineering convention. It does not measure legibility, segmentation or
ink detection. The matched version ranks sites by a common random order
on each layer and uses the minimum available count across all 14 methods.
It averages three fixed seeds. The ten bends supply 138,240 targets and
4,472,218 matched input samples per arm per seed. Four clean controls
supply another 55,296 targets.

## End-use results

Counts pool targets. Rates first average windows within a mesh and then
give each mesh equal weight. A pooled count and a balanced rate can rank
two methods differently. Times are medians of window medians for three
shuffled warm runs on one thread. They include rasterization, correction,
status, common sampling and quantization. They exclude file I/O, downloads,
one-time loading, independent audits and decoding.

| Method | Within five | Balanced | Matched | Gained / lost packed profiles | Wall ms |
|---|---:|---:|---:|---:|---:|
| Bicubic | 102,753 | 74.073% | 74.021% | 0 / 0 | 24.5 |
| Linear | 102,578 | 74.114% | 74.038% | 10,245 / 1,722 | 21.5 |
| Capped Gaussian σ10 | 103,326 | 74.583% | 74.520% | 6,147 / 495 | 28.8 |
| Capped Gaussian σ15 | 103,244 | 74.513% | 74.448% | 5,607 / 82 | 29.4 |
| Gaussian σ10 with spacing rollback | 102,879 | 74.157% | 74.110% | 3,219 / 0 | 246.6 |
| Guard | 103,317 | 74.580% | 74.517% | 6,285 / 287 | 73.0 |
| Preserve | 103,348 | 74.618% | 74.554% | 6,169 / 334 | 143.4 |
| Preserve with rounded repair | 103,348 | 74.618% | 74.554% | 6,179 / 314 | 151.6 |
| Spaced | 103,213 | 74.430% | 74.381% | 6,001 / 0 | 59.2 |

Spaced beat bicubic on nine of ten bends, with a worst loss of 19 targets.
Against plain σ10 it won three, tied one and lost six. Its worst loss was
70 targets. Preserve beat σ10 by 22 targets in total and lost five head-to-head
comparisons. Under nearest-only decoding, σ10 beat Preserve by 147.
All four clean controls tied between bicubic, Guard, Preserve and Spaced,
with 41,796 successes. Spaced met the 100 ms exploratory budget on all
ten bends and the 50 ms budget on one. Plain σ10 and linear met both on
all ten. The slow spacing rollback baseline uses repeated full raster
passes. Its timing is implementation-specific.

## What changes if downstream code requires complete profiles?

Use only profiles accepted by the packer. Each needs 28 positive statuses,
no same-layer horizontal or vertical gap below 0.25 voxel, and clear rounded
tips. Use the same physical targets and decoder. The matched variant now
samples the minimum available number of **whole profiles** across methods.
A shared permutation uses PCG64 seeds 17, 83 and 241, with each retained
profile supplying every layer.

| Method | Within five | Balanced | Matched whole profiles |
|---|---:|---:|---:|
| Bicubic | 87,122 | 60.637% | 60.574% |
| Gaussian σ10 with spacing rollback | 92,621 | 63.964% | 63.630% |
| Guard | 94,465 | 65.123% | 64.420% |
| Spaced | 95,575 | 67.031% | 66.346% |
| Capped Gaussian σ15 | 95,656 | 67.192% | 66.530% |
| Linear | 98,323 | 71.549% | 70.497% |

Spaced added 8,453 successes over bicubic, winning nine bends and losing
three targets on the other. It added 2,954 over the same-constraint
Gaussian rollback, winning six, tying one and losing three. With matched
profile counts that difference was +2.716 percentage points, with five
wins and five losses. Linear and σ15 remained stronger overall despite
losing some previously accepted profiles. A different mask can account
for some or all of a downstream difference. Counts alone do not prove a
more faithful reconstruction of a physical sheet.

## Actual rounded geometry

An independent integer-sign audit evaluated the full piecewise linear path
between successive float32 addresses on both triangulations of every cell.
The 12 bends include the two geometry-only windows. Spaced reduced affected
cells from 11,719 to 7,946 and short horizontal or vertical pairs from 51,642
to 28,413. No previously clear analytical or rounded full-span triangle
failed, and no checked gap fell below the smaller of its original value and
0.25 voxel on this panel. It retained 178,613 original complete, separated
profiles and added 7,547 under the full rounded audit. The actual packer
added 7,546 because its criteria differ. Spaced still lost 3,403 individual
rounded positive positions and gained 16,349. The PHerc. 139 winding 057
high bend lost 1,005 and gained 342. Two nominally clear cells had rounded
path failures. The endpoint screen does not certify every interval.

The separate rounded repair removed Guard's one and Preserve's 20 new
full-span triangle failures. For Preserve it reduced lost rounded depth
positions from 39 to zero. It left 15,063 gap-floor violations and 314 lost
separated profiles. Neither repaired arm changed the primary CT count.
The frozen repair and its original dependencies are included as research sources.

## Reproducibility and limits

[CT results](reference/ct.csv) and
[geometry results](reference/geometry.csv) cover all 14 methods
and both groups. Raw counts, nearest, contrast, matched budgets, timing,
center movement, gap violations and rounded losses remain separate. A
post-freeze export veto compares the packer's NumPy gap arithmetic after
the solver. It caught a constructed one-unit-in-the-last-place discrepancy
near the origin. It passed the unchanged 16 frozen fields on 3,891,804
changed edge-layer comparisons. Its standalone median cost was 9.46 ms
on the ten CT bends. This guard was added after the timed comparison and
is excluded from the times above. No solver was retuned after opening.

The [replay instructions](README.md) cover all source dependencies and
separate data access. See the [source comparison](provenance/README.md)
for implementation differences, [CT verification](validation/README.md)
for results when each mesh is omitted in turn and the [independent path
audit](audit/README.md) for intermediate-layer defects. The narrow
advantage of Preserve over σ10 ranged from 0.003 to 0.081 percentage
points when a single mesh was omitted. This sensitivity check does not
yield a statistical confidence interval.

Source credit belongs to Giorgio Angelotti et al., *Vesuvius Challenge –
CT Scans of Herculaneum Papyri*, Vesuvius Challenge. The 2025 ESRF
sources in this panel use [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
This experiment interpolated CT and measured local geometry and registered
box reconstruction. The tables include no source intensities or images.
