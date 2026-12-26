# Paired changes in CT recovery

![Against native bicubic, Guard gained on 19 of 20 bends, lost one voxel on the other and tied all five controls. Against Gaussian smoothing with rollback it gained on 13 bends and one control, losing on seven bends and four controls.](paired_recovery.png)

**Each row compares the same 13,824 CT voxels.** A successful estimate falls
within five 8-bit levels of the scan. Missing estimates count as failures.
The horizontal scales show percentage-point differences. The signed numbers
are net counts of successful estimates. Circles indicate gains, downward
triangles indicate losses, and open diamonds indicate ties.

Across the 20 bends, Guard gained 3,855 successful estimates over bicubic
(+1.39 percentage points) and 1,798 over Gaussian σ10 with simultaneous
rollback (+0.65 points). The largest loss was 208 voxels against Gaussian
rollback on the maximum bend of 0139. The four 1447 windows account for
1,257 of the 1,798 net gain over Gaussian rollback. These are local
[physical-box results](README.md) for bounded inverse-distance averaging,
with no claim about reading quality.

## Text version

Each entry lists **Guard minus bicubic** followed by **Guard minus Gaussian
rollback**, in voxels. Ranks follow the original bend selections.

| Input | 50th | 75th | 90th | Maximum | Control |
|---|---:|---:|---:|---:|---:|
| 0009B | +59 / +37 | +339 / −2 | +243 / +2 | +439 / +434 | 0 / −48 |
| 0139 | +13 / +5 | +234 / +34 | +100 / +37 | +16 / −208 | 0 / −27 |
| 0343P | +68 / −1 | +131 / −6 | +149 / +208 | +161 / −8 | 0 / +75 |
| 0500P2 | +93 / −9 | +225 / −9 | −1 / +2 | +198 / +25 | 0 / −34 |
| 1447 | +217 / +222 | +315 / +380 | +517 / +457 | +339 / +198 | 0 / −11 |

Run `python -m evidence.boxes.plot` with Matplotlib from the checkout
root. The [script](plot.py) reads the [existing scores](tables/results.csv)
and checks the [paired totals](tables/summary.csv). It does not read CT
images. See the [data source and credit](../../DATA.md).
