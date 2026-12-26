# Rechecking the default correction

The initial [9cfd93d release](https://github.com/NicholasWierenga/vesuvius-rayguard/tree/9cfd93d) passed its supplied tests but failed 8 of 11 later edge tests. The default correction now rechecks near-double roots from the displaced edges, treats ambiguous contacts conservatively and avoids an unstable near-antiparallel initial direction. Rebuild the C++ library before testing an update. The [contact](tests/test_contacts.py) and [rotation](tests/test_operator.py) suites passed all 11 cases on the corrected build. This fixes the supplied counterexamples without promising exact arithmetic on all possible inputs.

## What changed in the measurements

Across twelve bend crops from PHerc. 1447, 841 and 9B, the corrected default reproduced 5,752 analytically affected cells versus 10,554 native, with zero new failing triangle sites. All 96 original method and crop MAEs matched their stored values on this build, including the four controls. The mean paired reduction on the 12 bends was 2.20%. Smoothing directions with a Gaussian of σ10 had a stronger 3.11% gain but introduced new analytical failures. These are high-curvature test regions. See [all replay rows](evidence/results/default_replay.csv), [the original study](RESULTS.md) and [independent block export](BLOCKS.md).

The analytical test follows continuous straight rays through the declared slab. The sampler rounds global coordinates to float32. A finite difference between two rounded layers can have a different sign even when the analytical result is positive. A status of 3 records in-volume support and the **analytical** local check. It cannot certify the orientation of rounded layer steps. See the [separate exact test of all 27 layer intervals](evidence/rounded/README.md).

In PHerc. 841 at ROI X 600, Y 1760, width 80, height 80, two cells were clear under the analytical test both before and after correction but newly nonpositive under the low-end rounded layer check. Their upper-left corners are **X 635 Y 1776** and **X 638 Y 1777**. The four vertices of both cells still had status 3 at the outer layer. The profile packer marks the affected vertices with a separate endpoint warning bit. For independent rectangular inputs the block exporter applies this check by default. These two endpoint checks do not certify the intervening rounded layers, distant contacts, sheet identity or readability.

## Reproduce

Use the [standard setup](REPRODUCE.md) and run from the project root. The first two data commands below populate a separate cache with the four original test meshes, their level-zero array metadata and the measured CT neighborhoods. They may download public objects under the [source terms](DATA.md). Skip them if the pinned test data is already cached.

~~~sh
python -m rayguard.build
python -m pytest -q tests/test_contacts.py tests/test_operator.py
python -m evidence.select ../ray-cache test
python -m evidence.benchmark ../ray-cache test
python -m evidence.default_replay ../ray-cache ../rechecked.csv
python -m evidence.demo ../ray-cache ../trial841 --sample 0841 --roi 600 1760 80 80
python -m rayguard.profiles ../trial841/guard ../profiles841.npz
~~~

The replay requires the pinned cache and will not fetch missing inputs. It checks the actual default output files against the decoder input, then separately computes endpoint warnings and verifies the profile packer's bit map. Per-method comparisons use a 10⁻⁹ MAE tolerance. Other processors and compilers can round differently. The two endpoint exceptions are a measurement on this build. Inspect the output on your installation. Use new output paths on each run.

## Complete regions on the original four meshes

Count each valid pixel once, with a one-pixel overlap at a stride of 640 cells. At a shared vertex, take the smaller eligible span on each signed side across all incident tiles. Every ray endpoint was within the associated level-zero array extents. These counts use geometry and the published array dimensions only. They do not test the presence of CT chunks, rounded-coordinate gaps or endpoint finite differences. Each row below is a separate fixed grid anchored at canvas (0,0). The denominator excludes any block lacking complete mesh support and partial edge remainders.

| Unit | Fully supported | Native bicubic | Guard | Linear | Gaussian σ10 |
|---|---:|---:|---:|---:|---:|
| Whole 28-layer profiles | 74,211,200 | 73,668,888 | 73,867,158 | 73,931,248 | 73,870,212 |
| 16 × 16 blocks | 287,951 | 281,691 | 284,059 | 285,674 | 284,274 |
| 32 × 32 blocks | 71,345 | 68,744 | 69,803 | 70,457 | 69,832 |
| 64 × 64 blocks | 17,530 | 16,376 | 16,837 | 17,135 | 16,832 |
| 128 × 128 blocks | 4,221 | 3,693 | 3,897 | 4,033 | 3,903 |

The corrected default added 198,270 complete profiles without losing an originally complete one. Linear lost 80,465 such profiles and moved centers. Gaussian σ10 lost 6,594. On partially affected rays, the corrected default gained 1,122,465 individual positive depth positions and lost **405,791**. The original release lost 405,792. The one-position difference was on PHerc. 1447 and did not change any full-profile, block or affected-cell total. These grids overlap and must be reported separately. A larger count of full blocks cannot establish better CT fidelity.

~~~sh
python evidence/whole_profiles.py --root . --cache ../ray-cache --out ../mesh-recheck
~~~

Run the script by path. The supplied root selects a locally built checkout. To repeat the initial comparison with the original release instead, supply a built 9cfd93d checkout as the root and choose a fresh output directory. Add `--smoke` to limit verification to four small seam cases. The full study reads the same test mesh and volume metadata cache and can take several minutes. In the [corrected CSV](evidence/results/whole_profiles_corrected.csv) and [original CSV](evidence/results/whole_profiles_v1.csv), the side-1 rows carry the fold counts and the individual signed-depth statistics. The shorter-sides field counts signed sides with fewer eligible discrete layers. Larger-side rows count blocks only. The later block grids on small real CT crops are a separate test.
