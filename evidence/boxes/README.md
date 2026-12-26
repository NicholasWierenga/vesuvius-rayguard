# Recover a physical CT box from an exported stack

Can an operator inspect a bend in scan coordinates after the CT volume has
been taken offline? We used [backprojection](../BACKPROJECT.md) to recover
a 24 × 24 × 24 voxel region using the exported layer TIFFs, geometry and
status pages. The original CT supplies a reference value at every voxel.
Missing estimates count as failures.

**Guard recovered 3,855 additional voxels within five 8-bit CT levels of
the source across 20 bends**, an increase from 71.11% to 72.51% of the
276,480 requested positions. It improved 19 windows and lost one voxel on
PHerc. 500 P2's 90th-percentile window. Relative to capped Gaussian
smoothing with simultaneous rollback, Guard gained 1,798 voxels or 0.65
percentage points, improving 13 windows and losing seven. It lost 208
voxels on the maximum bend of PHerc. 139.

[**A simpler baseline won the aggregate count.**](GAUSSIAN.md) A later review added capped Gaussian σ10 without rollback. It reached 200,750 targets, beating guard by 280 and winning 11 of 20 comparisons. It introduced a new failing analytical triangle in 288 cells. Sequential Gaussian rollback reached 198,848, 1,622 fewer than guard. Guard gained over simultaneous rollback in 13 windows, with 1,257 of the 1,798 extra recovered voxels coming from PHerc. 1447 alone. The source of the estimates was the exported TIFF data with geometry and status sidecars.

This was an exploratory follow-up on [previously opened windows](../holdout/README.md).
The [protocol](PROTOCOL.md) fixed the task before scoring it. The underlying
windows remain those of the earlier study. The proposed five-level tolerance
is a comparison scale and has no established link to reading quality.

![Guard versus bicubic and Gaussian rollback on every physical box. Guard improves 19 of 20 bends over bicubic, and 13 of 20 over Gaussian rollback.](paired_recovery.png)

[Accessible values and caption](paired_recovery.md) · [Plain and sequential Gaussian controls](GAUSSIAN.md)

## What the operator gets

The [25 fixed boxes](tables/boxes.json) use the original global XYZ frame.
For each bend, choose the central 40 × 40 pixel site with the most native
bicubic warning samples in its 9 × 9 neighborhood. Center the box at its
rounded surface position, using 12 voxels below and 11 above along each
axis. Controls use the central pixel. Each method gets the same box, which
can favor methods retaining the original registered center.

The operator can regenerate any individual crop by passing the six numbers
in its `box` entry to [the command](../BACKPROJECT.md) with `--method idw`.
Only status 3 measurements within one voxel of each target contribute.
The nearest-only check copies an actual layer value. The IDW comparison
weights available intensities by inverse squared distance. This can
smooth boundaries or mix adjacent material. Neither rule identifies a ply.
Distance and source-index TIFFs permit inspection of individual estimates.

## Bend results

Each count uses every requested position in the same 20 boxes. Coverage
counts positions with an eligible nearby measurement. The last column
uses the 261,336 positions covered by all five methods, taking the mean
of the 20 per-window absolute errors. Lower error is better.

| Method | Covered | Within 5, IDW | Within 5, nearest | Common MAE, IDW |
|---|---:|---:|---:|---:|
| Bicubic | 269,596 | 196,615 | 183,046 | 3.807 |
| Linear | 266,432 | 199,885 | 184,260 | **3.553** |
| Gaussian σ10 plus rollback | 269,744 | 198,672 | 184,564 | 3.710 |
| Guard | **271,065** | **200,470** | **185,876** | 3.643 |
| Preserve | 270,584 | 199,797 | 185,553 | 3.655 |

The first four production modes use actual [saved exports](../holdout/OPERATOR.md).
The fifth arm, Gaussian σ10, averages directions at unchanged bicubic centers,
caps rotation at 9.95° and repeats [simultaneous rollback](../ablate.py) of
all three rays in a newly failing triangle until none remains. It goes
through the same stack writer, CT addressing, quantization and backprojector.

* Linear had lower error on common support. Guard beat linear on the primary
  count in 11 windows and lost nine. Its net advantage was only 585 voxels.
* Guard's IDW gains over bicubic were 1,080, 363, 509, 515 and 1,388
  voxels on 9B, 139, 343P, 500P2 and 1447, respectively. The corresponding
  differences versus Gaussian rollback were +471, −132, +193, +9 and
  +1,257. The latter gain is concentrated in PHerc. 1447.
* At tolerances of two and ten levels Guard gained 2,679 and 3,754 voxels
  over bicubic. At five levels nearest-only recovery gained 2,830 voxels
  versus bicubic and 1,312 versus Gaussian rollback.
* Preserve gained 3,182 voxels over bicubic at five levels with IDW,
  winning 19 of 20 windows. It gained 1,125 over Gaussian rollback,
  winning 11 of 20. It trails Guard on this task.
* The five controls are separate. Guard and Preserve tied bicubic in every
  control on both primary and nearest counts. Linear recovered 655 more
  control voxels than bicubic by the IDW criterion. These deliberately
  selected boxes and correlated voxels do not support scroll-wide inference.

[Per-window scores](tables/results.csv) include the common-support signed
difference error for adjacent voxels whose true intensities differ by at
least ten levels. [Summary rows](tables/summary.csv) include paired wins,
ties, losses and worst cases. Percentage-point gains use all box voxels.

## Offline replay

Use the [holdout cache](../holdout/README.md) and [operator export setup](../holdout/OPERATOR.md)
including the native comparator for the first command. Keep the exports.
From the checkout root, use new output directories.

```sh
python -m evidence.holdout.operator_replay ../rayguard-evaluation/inputs ../operator-check --keep-exports
python -m evidence.boxes.physical_boxes ../rayguard-evaluation/inputs ../operator-check ../box-check
python -m evidence.boxes.summarize_boxes ../box-check
python -m evidence.boxes.verify ../operator-check ../box-check
```

The replay reads pinned local chunks. The verification checks all 100
pixel/status digests, independently repeats the anchor selection using
the stored status pages, and compares the two score tables. Keep generated
CT files local and respect the [source terms and attribution](../../DATA.md).
Giorgio Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum
Papyri*, Vesuvius Challenge, CC BY-NC 4.0. This directory contains code,
box coordinates and measurements only.
