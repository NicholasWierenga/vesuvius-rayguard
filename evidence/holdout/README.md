# Second holdout • local orientation and CT fidelity

The strict solver removed **68.5% of affected cells** in 20 deliberately selected bends. It preserved the bicubic centers exactly. Every depth position that passed the original local geometry test still passed. It improved fixed-target CT reconstruction error over bicubic in all 20 bends. **The original RayGuard v1 achieved slightly lower mean reconstruction error.** Choose the strict correction when keeping the original usable intervals matters.

## What changed on the 20 bends

Each row uses 3,584,000 in-bounds intensity samples on the same 20 windows. Affected counts cover all 124,820 cells in those windows. The core column covers the 32,000 cells anchored in their central 40×40 pixels. Each of the two possible diagonals contributes two oriented triangles. One failure makes a cell affected. Depth positions refer to the 28 requested samples on each ray, compared with bicubic.

| Direction and center method | Affected cells | Core cells | Newly failing triangles | Positions gained | Positions lost | CT MAE | Paired MAE improvement vs bicubic |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic | 13,100 | 5,460 | 0 | 0 | 0 | 4.0741 | — |
| Linear with interpolated vertex normals | 5,542 | 2,545 | 5,600 | 59,899 | 19,660 | 4.1220 | −1.62% |
| Capped Gaussian σ10 with simultaneous triangle rollback | 8,058 | 3,517 | 0 | 28,388 | 27,195 | 4.0180 | +1.21% |
| Original RayGuard v1 | 5,960 | 2,678 | 0 | 43,258 | 1,112 | **3.9724** | **+2.47%** |
| Strict solver | **4,131** | **2,005** | 0 | 41,809 | 0 | 3.9912 | +1.98% |
| Exploratory Gaussian σ10 with continuous rollback | 10,995 | 4,633 | 0 | 6,781 | 0 | 4.0386 | +0.83% |

The strict solver restored the entire requested span for 9,849 rays. Another 5,464 still had at least one local failure. Its maximum measured tilt was 9.950002°. All five separate clean controls retained bit-identical directions and sample values. Linear moved centers by up to 5.32 voxels. It produced fewer close adjacent sampling pairs than the strict solver (16,005 vs 24,685 within 0.25 voxel), while bicubic produced 53,292. Close pairs, positive determinants and CT reconstruction measure different effects.

The strict solver left 30.7% fewer affected cells than v1. Its paired reconstruction MAE was **0.52% worse than v1** (seven wins, two exact ties, eleven losses, worst regression 5.19% at 0139 maximum severity). Tiny changes count as wins or losses. On the 49,316 targets nearest the 2,972 core rays that still had v1 failures, it beat bicubic by 8.21% but trailed v1 by 3.38%. Only seven windows across three meshes had those targets. The worst regression there was 11.04% vs v1 on the 1447 75th-percentile window. Mean CT reconstruction cannot identify sheet membership, readability or ink. These are geometry-selected bends, so the counts do not estimate whole-scroll prevalence or overall reading quality.

## Unused scans and additional meshes

The [source manifest](lock/sources.json) and [geometry selection](lock/selection.json) exclude all original development and test segments and all segments in the preceding seven-mesh pilot. Each new CT chunk differs by at least three chunk indices on some axis from every published v1 chunk of that volume. That leaves at least 256 voxels of clearance. No two new windows share a chunk. Physical independence cannot be inferred from a different segment or scan ID.

| Split | Bends | Bicubic cells | Strict cells | Strict vs bicubic MAE | Strict vs v1 MAE | Strict vs simultaneous Gaussian MAE |
|---|---:|---:|---:|---:|---:|---:|
| Three previously unused scans | 12 | 6,256 | 2,138 | +1.65% | −0.43% | −0.41% |
| Two additional meshes on earlier scans | 8 | 6,844 | 1,993 | +2.48% | −0.66% | +2.43% |

Positive percentages mean lower error. Across all 20 bends, strict beat the simultaneous Gaussian by 0.72% (11/20 wins, worst regression 7.24%). On the three previously unused scans, that simpler method had the lower paired error. Against the exploratory Gaussian with continuous rollback, strict improved by 1.16% overall (12/20 wins, worst regression 0.80%).

## Extra checks on the same windows

[Production export and native parity](OPERATOR.md) · [Full profiles and compressed spacing](profiles/README.md) · [Signed rounded sample paths](../rounded/HOLDOUT.md) · [Recovery in physical CT boxes](../boxes/README.md) · [Full-size structural examples](../large/README.md)

## Protocol and checks

A separate AI agent selected the sources from metadata, then ran v1 bicubic geometry before opening any CT chunks. The [original protocol](lock/protocol.md) and source manifest were locked at 00:04 UTC on 26 December 2026. The selected windows and chunk addresses were locked at 00:07 UTC. The [object hashes](lock/objects.json) were recorded before the [candidate freeze](lock/solver.json) at 00:14 UTC. The agent kept identifiers, coordinates and all evaluation outcomes from the solver developers until freeze. The candidate and all alternatives were then evaluated together. This is a held-out workflow within the same AI-assisted project. It has no external human validation.

Each 80×80 crop is fully supported in both bicubic and linear modes. The selector uses only bicubic risk on a 40×40 core and an ordered set of severity quantiles (maximum, 90th, 75th, 50th) on a 40-pixel lattice. Selections require at least 120 pixels of separation on one canvas axis. Each mesh contributes one additional entirely clear control. All 25 windows passed all input and sample checks, with no budget exclusions. Solves use the unmodified full windows with unlocked borders. There is no tiling in this test.

For each window, the unchanged [v1 decoder](https://github.com/NicholasWierenga/vesuvius-rayguard/blob/9cfd93d/evidence/ct_validation.py) uses eight nearest samples weighted by inverse squared distance. Its targets are integer CT voxels within 13.5 voxels of the reference bicubic core and strictly nearer the core than the guard. All 782,068 bend targets and 221,410 control targets are shared by every method. Samples are rounded uint8 trilinear intensities along 28 unit-spaced offsets from −13.5 to +13.5. Comparisons first average paired relative improvements per patch within a mesh and then weight meshes equally. A ratio of two aggregate MAEs differs from that measure. The strict solver also reduced variation-weighted MAE by 2.24% and nearest-only MAE by 2.18% vs bicubic, both on 20/20 bends.

Two analyses were added after the source lock, before scoring. Both are exploratory.

- The continuous Gaussian ablation applies the same σ10 capped proposal as the simultaneous baseline, using the strict solver’s interval rollback with no extra refinement sweeps. The primary Gaussian baseline instead resets vertices on newly failing triangles in simultaneous rounds, as in v1’s ablation.
- Framed as separate positive and negative limits, 15,070 signed intervals lengthened under strict correction and none shortened. Under v1, 578 shortened on 577 rays by up to 10.48 voxels. The simultaneous Gaussian shortened 5,995 signed intervals. Changes are measured only through the requested half-depth. Endpoint contact still counts as a failure.

The [independent numerical audit](tools/audit.py) evaluates direct determinants at both endpoints and the center. It minimizes the fitted quadratic over the continuous depth range and bisects the first zero for each sign. Across all six methods, it disagreed with no triangle classifications or sampled-depth statuses. The strict solver’s largest clipped interval difference was below 5.4×10⁻¹⁴ voxel. This tests the local triangular approximation. It cannot certify global separation.

The same audit evaluated trilinear intensities independently in float64 at the actual global float32 addresses. All 4,480,000 samples per method were in bounds. The maximum raw discrepancy across all methods was below 0.000051 in uint8 units. Rounding put 28 strict samples just over 0.5 from the independent value (maximum 0.500013), with none above 0.5001. Across all methods 156 of 26,880,000 samples exceeded 0.5 and none exceeded 0.5001. No sample was masked out or duplicated to fill a missing depth.

## Reproduce from a local checkout

Use a full checkout with commit 9cfd93d in its history. From the v2 repository root, use Python 3.12 and g++ with the dependencies in the root requirements file. The commands below make a separate local copy of v1 and keep the partial CT cache outside both checkouts. Run the installer inside your environment.

```sh
python -m pip install -r requirements.txt
git clone --local --no-hardlinks . ../rayguard-v1
git -C ../rayguard-v1 switch --detach 9cfd93d
python evidence/holdout/replay_study.py ../rayguard-v1 . ../rayguard-evaluation --download
```

The script verifies hashes, compiles the two CPU libraries in the external workspace and runs synthetic checks. The explicit download flag enables anonymous access to 159 public objects (285,142,176 bytes, including 134 raw CT chunks). Existing entries and completed downloads are checked against the frozen object set. The input cache is a partial volume. Do not use it as a complete CT reconstruction.

For an offline second pass with the original selection regenerated from the five full grids, reuse the same workspace, including its workspace marker and private fetch index, as well as the input files. This step also compares every rejected proposal with the original selection.

```sh
python evidence/holdout/replay_study.py ../rayguard-v1 . ../rayguard-evaluation --select
```

The extra selection step can take several minutes on a single core. Every run creates new numbered result and table folders. File hashes in [reference.json](reference.json) compare complete output records and CSVs after line-ending normalization. Other compilers and library versions may differ numerically. The [line-ending manifest](line_endings.json) restores the original line endings and, if needed, one trailing blank line. Each reconstructed byte sequence must match the original SHA-256. Source content must match the frozen version.

- [Summary](tables/summary.csv) and [paired changes](tables/paired.csv) retain the method, split, severity group and per-mesh comparisons. The candidate column refers to the strict solver. The Gaussian baseline is simultaneous rollback. The exploratory Gaussian has continuous rollback.
- [Patch scores](tables/patches.csv) and [depth counts](tables/depth_status.csv) expose regressions, control behavior and sample-support diagnostics. Empty residual columns indicate that v1 cleared all core rays.
- [Interval summary](tables/exploratory_interval_summary.csv) and [interval details](tables/exploratory_interval_patches.csv) provide the signed-side changes and independent numerical discrepancies.

## Inputs and credit

All source pairs use matching masked, level-zero, ESRF Grenoble CT scans from 2025 and transformed public TIFXYZ coordinates. Links open the [AWS Open Data](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/) metadata accessed anonymously on 26 December 2026 UTC.

| PHerc. | Segment | Level-zero volume | Scan ID |
|---|---|---|---|
| 139 | [20260115000000](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/segments/20260115000000-w044_2026011522/mesh/20260115000000-on-20250728140407-9.362um.tifxyz/meta.json) | [20250728140407](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0/.zarray) | 20250720065842 |
| 500 P2 | [20250919184434](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0500P2/segments/20250919184434-0500P2-wrap07_0919/mesh/20250919184434-on-20250820143440-9.362um.tifxyz/meta.json) | [20250820143440](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr/0/.zarray) | 20250720125517 |
| 343 P | [20250904233748](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/segments/20250904233748-0_b2/mesh/20250904233748-on-20250521134555-8.64um.tifxyz/meta.json) | [20250521134555](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr/0/.zarray) | 20250510090703 |
| 1447 | [20260928183143](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/segments/20260928183143-w058/mesh/20260928183143-on-20250521151220-8.64um.tifxyz/meta.json) | [20250521151220](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0/.zarray) | 20250509011039 |
| 9B | [20250919123506](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/segments/20250919123506-auto_grown_20250919053506178_inp_hr/mesh/20250919123506-on-20250521125136-8.64um.tifxyz/meta.json) | [20250521125136](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr/0/.zarray) | 20250509053741 |

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. Vesuvius Challenge. See the [organizer citation guidance](https://scrollprize.org/data#how-to-cite) and [bucket license](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt).

Source data and derived CT material are under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), separate from the original software license. Changes consisted of grid interpolation, direction correction, local trilinear reslicing and numerical aggregation. This directory contains source references, programs and numerical reports only. It contains no source voxels, extracted stacks, reconstructed images or readings.
