# Preserve on complete profiles and blocks

This is a secondary study of the optional [preserve solver](PRESERVE.md). The [original corrected default](RECHECK.md) and the [primary second holdout](evidence/holdout/README.md) are separate comparisons. All measurements use the same 28 offsets at unit spacing, from −13.5 to +13.5 voxels. None measures ink detection or sheet identity.

## Scale on the original meshes

We ran the frozen preserve correction on the same four full meshes as the initial study, at a 640-cell stride. Neighbors share locked border vertices. An incident triangle on either side can shorten a vertex’s interval. For each sign, keep the smallest permitted span among all incident tiles. Every supported ray’s CT query endpoints fit inside the declared volume extents. This sweep reads the meshes and scan dimensions only. It neither checks stored CT chunks nor excludes close or rounded-endpoint samples.

| PHerc. | Valid pixels | Native affected cells | Guard | Preserve | Complete profiles gained by preserve |
|---|---:|---:|---:|---:|---:|
| 1447 | 29,758,000 | 178,377 | 88,211 | 62,312 | 121,523 |
| 841 | 14,603,600 | 290,343 | 206,191 | 160,001 | 125,972 |
| 9B | 27,536,400 | 6,565 | 712 | 196 | 7,867 |
| 800 | 2,313,200 | 0 | 0 | 0 | 0 |
| **Total** | **74,211,200** | **475,285** | **295,114** | **222,509** | **255,362** |

The analytical affected-cell count fell by **53.2% vs native** and **24.6% vs guard**. Linear had 261,052 and Gaussian σ10 had 300,235 affected cells. Preserve gained 1,104,037 individual positive depth positions and lost none relative to native. This is 0.053% of all 28-layer positions. Most of the mesh was already clear. Native had 73,668,888 complete profiles, preserve had 73,924,250 and linear had 73,931,248. The latter shifted centers and lost 80,465 native profiles. Preserve protected the native analytical intervals within the requested depth. Extending a saved field beyond that depth, clipping the available CT or using rounded coordinates changes what is being tested.

On a fixed origin-aligned grid, 16² blocks containing only complete profiles rose from 281,691 to 284,566 out of 287,951 fully supported blocks. At 128² they rose from 3,693 to 3,932 out of 4,221. Each grid is a separate sensitivity check. [Complete whole-grid counts](evidence/results/whole_profiles_preserve.csv) and [original alternatives](evidence/results/whole_profiles_v1.csv).

## Application on five additional meshes

This is an exploratory use of the second study’s 20 bends and five clean controls, after its scores were opened. The initial block layouts were specified on the earlier panel. We then tested the additional profile screen without changing the solver or crop selection. Each 80² ROI supplies an interior 64² grid, divided into either sixteen 16² or four 32² independent blocks. A single failing vertex rejects the whole block.

| Method | 16², status 3 only | 16², additional checks | 32², status 3 only | 32², additional checks |
|---|---:|---:|---:|---:|
| Native bicubic | 180 | 145 | 24 | 17 |
| Linear | 288 | 280 | 69 | 67 |
| Capped Gaussian σ10 | 249 | 235 | 54 | 49 |
| Gaussian σ10 + simultaneous rollback | 229 | 202 | 47 | 44 |
| Gaussian σ10 + continuous rollback | 219 | 186 | 41 | 35 |
| Guard | 264 | 242 | 60 | 48 |
| Preserve | 271 | 242 | 62 | 48 |
| All possible bend blocks | 320 | 320 | 80 | 80 |

**If each method first retains the qualifying native blocks**, the 16² totals become 145 native, 280 linear, 235 capped Gaussian, 216 simultaneous rollback, 202 continuous rollback, and 242 each for guard and preserve. The 32² continuous rollback result increases from 35 to 36. All other screened 32² counts stay the same. The reported unions are calculated at fixed canvas indices by [this offline script](evidence/native_first.py). Linear changes center positions, so an index match alone does not guarantee that it preserves registration.

The additional checks use the [profile packer](rayguard/profiles.py), including a 0.25-voxel minimum horizontal or vertical same-layer gap and the signed one-sided differences at both rounded endpoints. The [block exporter](BLOCKS.md) applies these by default. Preserve and guard match on the number of checked blocks. At 16² each qualifies two blocks the other misses. Both retain every native qualifying block on these inputs. Linear has the highest count but moves centers. The five clean control stacks were unchanged under both corrections. One 16² and one 32² control position was rejected for local crowding in the original and corrected fields alike.

On the 97 additional 16² blocks qualifying under preserve’s full screen, the same fixed physical-voxel reconstruction test described in [the block study](BLOCKS.md) found lower error vs bicubic on 77. The paired mean gain was 2.02%, with a worst loss of 2.58%. On exactly this selected subset, guard’s unfiltered samples also gave 2.02% and capped Gaussian σ10 gave 2.25%. Using only analytical status for selection would add 91 blocks over a different native baseline, with 77 wins, 2.50% paired improvement and a worst loss of 10.82%. Eligibility conditions influence the result. These block-only calculations cannot replace the original whole-crop test, in which preserve’s error was 0.52% higher than guard’s.

The [exact rounded-path replay](evidence/rounded/HOLDOUT.md) matters for interpretation. On this same panel the analytical preserve field lost zero original positive depth positions. Interpolating the actual rounded addresses between all 27 consecutive layers instead found **31 lost positions and 12 newly failing triangles in 11 cells**. Guard lost 1,110 positions and introduced no new rounded full-span triangle on this panel. Even guard had two new rounded failures on the earlier [PHerc. 841 case](evidence/rounded/README.md). The block exporter's endpoint and spacing screens do not test the entire piecewise path.

## Reproduce

Build the integrated version and populate the original benchmark cache as in [the default replay](RECHECK.md). The second command below uses the completed working directory from [the second replay](evidence/holdout/README.md), with its pinned inputs and lock files. Both commands are offline. Each needs a new destination.

~~~sh
python evidence/whole_profiles.py --root . --strict --cache ../ray-cache --out ../whole-preserve
python -m evidence.block_study ../second-study ../additional-blocks.csv
~~~

For the study, the built-in methods are rendered to temporary TIFFs and checked against their exported geometry, masks and packed profiles. Gaussian alternatives are evaluated in memory. Compare with [all individual block rows](evidence/results/blocks_additional.csv). The CSV records status-only qualification as `passed`, the additional endpoint and spacing checks as `spaced`, and the corresponding bicubic flags as `native` and `native_spaced`. Per-block MAE uses every raw sample, including warnings. The 32² grid evaluates eligibility only. Full-precision values can vary across compilers.
