# Real CT and whole-mesh results

**Scope.** The result is a different sampling of the same registered surface. This study tests local orientation and recovery of CT intensities from stacks with known sample coordinates. No ink labels, predictions or readings were used. There are no material-identity labels here. Positive orientation cannot demonstrate that an outer sample stayed on the intended sheet.

## Whole held-out meshes

We evaluated all pixel cells, including ones touching incomplete vertex stencils. The four grids had **74,211,200 supported pixels** and 74,170,551 testable cells with at least one complete triangle. The affected share fell from 0.641% to 0.398% of those cells, a 0.243 percentage point difference. The unit below is an affected pixel cell, counted once if any of its four possible triangular prisms fails at any depth from −13.5 through +13.5. Both choices of diagonal are covered. RayGuard uses a 640-cell tile stride with locked shared edges. Gaussian σ10 uses the full 40-pixel filter halo across joins. See [the geometry test](METHOD.md) and [whole-grid CSV](evidence/results/whole.csv).

| PHerc. | Valid pixels | Bicubic | Linear | Gaussian σ10 | RayGuard | Fewer vs bicubic |
|---|---:|---:|---:|---:|---:|---:|
| 1447 | 29,758,000 | 178,377 | 69,771 | 90,633 | 88,211 | 50.5% |
| 841 | 14,603,600 | 290,343 | 191,281 | 209,382 | 206,191 | 29.0% |
| 9B | 27,536,400 | 6,565 | 0 | 220 | 712 | 89.2% |
| 800 | 2,313,200 | 0 | 0 | 0 | 0 | unchanged |
| **Total** | **74,211,200** | **475,285** | **261,052** | **300,235** | **295,114** | **37.9%** |

**Linear wins on total affected cells** but moves the center by up to 13.04 voxels and puts 1,793,217 directions more than 10° from bicubic. It introduces failures in 84,567 previously clear cells. Gaussian σ10 introduces 6,542 such cells. RayGuard leaves the center fixed, changes 3,008,819 directions, stays within 9.951° and introduces zero new failing triangles under the requested analytical model. Most pixels did not have this problem to begin with. PHerc. 800 is a clean control for this test. The claim concerns the selected depth range.

## Real held-out stacks

[Source IDs and splits](sources.json) were fixed using metadata before tuning. Development used PHerc. 343, 211 and 306B. Test meshes were 1447 w060, 841 segment 20260220214732, 9B segment 20250919140325 and 800 segment 20251028213516. Scrolls 841 and 800 also appeared in an earlier feasibility pilot on **other segments**. We did not use that pilot as independent evidence. All four test meshes were kept out of parameter selection. There was no training.

After freezing the solver, [selection](evidence/select.py) used only bicubic geometry. Eligible 80 × 80 crops on a 40-pixel lattice required full support. We ranked the central 40 × 40 region by affected cells. On each of the first three meshes we took the maximum, then the nearest 90th, 75th and 50th percentiles of the remaining positive counts, with a minimum 120-pixel separation in at least one axis. Each mesh also supplied the nearest fully clear patch to the canvas center among remaining candidates. PHerc. 800 supplied just the control. These are stress tests, deliberately enriched in high curvature. See [all crop coordinates](evidence/patches.json).

We solved each of the 16 crops independently, with no internal tile boundaries. Each arm supplied exactly 179,200 uint8 samples per crop, including every warning site. Centered 28 layers, unit step, trilinear sampling and quantization were identical. Both Gaussian arms smoothed directions only. The vertex arm uses the linear direction field on bicubic centers. All fixed-center alternatives used the same 9.95° nominal cap.

The [independent evaluator protocol](evidence/PROTOCOL.md) was written before CT access. The scoring agent received arrays with randomized method IDs. It ranked and compared all six arms before being given any mapping. Coordinates made some differences inferable. This was AI-to-AI blinding, with no outside human evaluation. The labels were A Gaussian σ10, B bicubic, C linear, D capped vertex, E Gaussian σ5, F RayGuard. A named replay exactly reproduced all 96 patch/method outputs. A separate QA agent repeated the 96 MAEs from a clean source copy.

### What information survives the render?

For each crop the decoder tries to reconstruct the same integer CT voxels within 13.5 voxels of a bicubic center whose nearest reference site belongs to the core. It uses the eight nearest exported sample positions weighted by inverse squared distance. The surrounding rays provide context. No target, ray or layer is removed because of its outcome. The 12 bends yielded 466,829 target instances. Four clean controls yielded another 172,965. MAE is in 8-bit CT levels. Relative gains average paired per-patch percentages, giving each of three bend meshes equal weight. A negative gain indicates higher error. Affected cells and new failure sites cover the complete crop.

| Method | MAE ↓ | Paired gain vs bicubic | Target bins reached | Affected cells ↓ | Cells with any new failing triangle ↓ |
|---|---:|---:|---:|---:|---:|
| Bicubic | 3.6335 | — | 77.56% | 10,554 | 0 |
| Linear | 3.7575 | −4.14% | **80.38%** | 6,342 | 1,851 |
| Capped vertex directions | 3.5360 | +2.70% | 80.03% | 6,858 | 298 |
| Gaussian σ5 | 3.5411 | +2.48% | 78.99% | 7,072 | 582 |
| Gaussian σ10 | **3.5151** | **+3.11%** | 80.28% | 6,451 | 205 |
| **RayGuard** | 3.5598 | +2.20% | 79.69% | **5,752** | **0** |

RayGuard's MAE was lower on 12/12 bends vs bicubic, 11/12 vs linear, and **2/12 vs Gaussian σ10**. Its paired gain over bicubic was 3.05% on PHerc. 1447, 1.72% on 841 and 1.84% on 9B. Individual gains ranged from 0.86% to 4.25%. Gains in the inner, middle and outer physical thirds were 0.46%, 2.04% and 3.81%. Variation-weighted MAE fell from 4.759 to 4.658. Nearest-only MAE fell from 4.653 to 4.557. The reduction therefore survives a decoder without eight-neighbor averaging. The four clean control stacks were byte-identical to bicubic. The small, correlated sample does not justify population-wide inference.

The CT result depends on knowing the sample coordinates. A conventional model consuming just TIFF layers might respond differently. If unrestricted reconstruction MAE is the only goal, simple Gaussian direction smoothing led this comparison. The extra local constraints buy fewer remaining orientation failures, particularly when introducing a new fold is unacceptable.

### Are the projection sweeps useful?

A post-hoc test suggested by independent QA gave the simpler approaches the same permission to reject changes. Simultaneous rollback restores every ray of every new failing triangle in a round, repeating until none remain. Sequential rollback processes local failures as encountered. The faded version uses the localized initialization from the main method. This follow-up used already opened patches and is exploratory.

| Method with zero new failing triangles | Mean MAE | Paired gain | Remaining affected cells |
|---|---:|---:|---:|
| Gaussian σ10 + simultaneous rollback | 3.5596 | 1.68% | 7,393 |
| Gaussian σ10 + localized fade + simultaneous rollback | 3.5603 | 1.79% | 7,217 |
| Gaussian σ10 + sequential rollback | 3.5521 | 1.99% | 7,042 |
| Vertex + sequential rollback | 3.5942 | 1.01% | 7,370 |
| RayGuard | 3.5598 | 2.20% | 5,752 |

The mean MAEs of RayGuard and Gaussian with simultaneous rollback are virtually tied. RayGuard wins the MAE comparison on only four of twelve patches against that alternative. The paired percentage uses the bicubic error on each patch as denominator, which changes the weighting. The stronger result is the reduction from 7,393 affected cells to 5,752. [Ablation records](evidence/results/ablate.json)

## Where the correction fails

![PHerc. 1447. Both the bicubic and corrected sampling fields retain outer-layer bunching near the tight turn.](evidence/figures/1447-0.png)

**PHerc. 1447, maximum bend.** One diagnostic counts horizontal or vertical neighbors in the same layer closer than 0.25 voxel in 3D with intensities within two CT levels. Across all bends this count fell from 34,104 to 21,102. On this crop it **rose from 13,341 to 15,461** even as affected cells fell from 1,794 to 853. Positive orientation alone does not ensure useful spacing. Linear also had lower MAE here.

![PHerc. 841. A contour still turns back sharply and some samples on already affected rays lose positive status.](evidence/figures/0841-1.png)

**PHerc. 841, 90th-percentile bend.** This crop alone gained 4,213 positive depth positions and lost 1,519. Across all twelve bends, 31,150 positions gained and **2,552 lost** positive status. No previously fully positive ray became affected. On already affected rays the first singularity can move inward. [Per-depth and seam stress tests](evidence/results/seams.json)

The first maximum-intensity index shifted by more than three layers on **9,069 of 76,800 bend rays**. A peak can move because of noise, competing peaks, sampling phase or a different layer. This is a warning proxy, not a measurement of layer switches. The XY views show the registered centers and endpoint samples near one physical plane. They cannot prove sheet identity.

All figures show CT cross-sections with matched contrast across methods. For each crop the illustrated row maximizes bicubic warning samples. The XY plane passes through its middle column, rounded to the nearest slice. Dots are sites in a one-voxel slab. The scale bar spans ten voxels. See [data credit and changes](DATA.md).

## Numerical revision and replay

The corrected kernel was rebuilt for all four meshes. Every row-band count reproduced. In [the whole-grid table](evidence/results/whole.csv) the PHerc. 1447 sum of guard rotations changed from 6,561,254.645 to 6,561,254.426 degrees. All other entries matched. The 31 development and test crop reports reproduced exactly, including CT values in the pinned CPU comparisons and the six decoder arms. This confirms the figures for these data. It does not establish equivalence on arbitrary meshes.

[The rounded-sample verification](evidence/rounded/README.md) gives the two PHerc. 841 exceptions. The geometric checks are local tests of the nominal ray map. They do not certify every finite-precision address or the physical sheet sampled.

## Numerical checks

The endpoint and rotation regressions in [the numerical tests](tests/test_contacts.py) and [the operator tests](tests/test_operator.py) reproduce eight failures in the original 9cfd93d build. The rebuilt implementation passed all eleven checks on Windows and Ubuntu. The [separate rounded endpoint example](tests/test_0841_precision.py) documents what this model cannot certify.

The [native CPU harness](evidence/native/README.md) compiled pinned upstream vc_reader code with an in-memory CT adapter and serial work dispatch. It did not start VC3D, exercise its CLI executable, read its disk chunks or run CUDA.

- In the development boundary comparison the supported sets agreed. For 789,904 supported evaluations per mode including incomplete stencils, position and direction differences were zero in this build.
- On all held-out CT patches raw and rounded intensities matched the CPU harness on 2,867,200 queries per method for bicubic, linear and RayGuard. For RayGuard the harness sampled **prepared points and directions**. It validates sampling, not the optimizer. Differences across compilers or machines remain possible.
- Scoring used the actual 8-bit exports. Comparing these with float64 interpolation at ideal crop-local coordinates gives a mean discrepancy near 0.25 and a maximum of 0.544 levels across methods. For the corrected stack, accounting for native global float32 addressing reduces the maximum from 0.5376 to 0.500013. This check leaves the frozen decoder and primary numbers unchanged.
- An independent QA agent reconstructed the quadratic from three signed-volume samples and checked the bounded minimum. It found no bit disagreements in 499,280 cell/method comparisons. The public [test suite](tests/test_prisms.py) includes a separate randomized polynomial check and a phantom with an encoded X ramp, a cylinder with known singular radius, reversed normals, holes and joins.

[Per-crop CSV](evidence/results/patches.csv) · [Summary](evidence/results/summary.csv) · [Native comparisons](evidence/results/native.csv) · [Reproduce](REPRODUCE.md)
