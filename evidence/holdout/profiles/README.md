# Full profiles and close neighbors

This follow-up uses the [same locked inputs](../lock/selection.json), 20 bends, five clean controls and six methods as the [CT comparison](../README.md). It was added **after** the holdout was opened. No solver, crop or sampling parameter changed. The counts in the first five numerical columns can be derived directly from the original published tables. The last column and pairwise overlaps require a separate geometry-only replay.

A full profile has all 28 requested positions in bounds and inside every incident triangle’s positive interval connected to the center. Unit-spaced offsets run from −13.5 through +13.5. Because both endpoints are included, a full profile passes the local test continuously between them. Partial profiles can still have many valid positions. No input sample was dropped.

## What users get in the bend windows

Each method covers 128,000 profiles. Restored and lost count changes vs bicubic at the same pixel. Near pairs count adjacent horizontal or vertical queries in the same depth layer separated by less than 0.25 voxel, among 7,078,400 pairs. A pair is counted once per depth. A profile can touch many such pairs. The last column counts full profiles with no such neighbor at any requested depth.

| Method | Full | Retained from bicubic | Restored | Lost | Near pairs | Full with no near pair |
|---|---:|---:|---:|---:|---:|---:|
| Bicubic | 112,687 | 112,687 | 0 | 0 | 53,292 | 107,368 |
| Linear | 122,032 | 111,515 | 10,517 | 1,172 | **16,005** | **120,264** |
| Gaussian σ10 with simultaneous rollback | 117,840 | 112,687 | 5,153 | 0 | 30,704 | 114,353 |
| Guard (original v1) | 121,184 | 112,687 | 8,497 | 0 | 29,310 | 118,494 |
| Preserve (strict) | **122,536** | 112,687 | 9,849 | 0 | 24,685 | 118,720 |
| Gaussian σ10 with continuous rollback | 115,277 | 112,687 | 2,590 | 0 | 38,163 | 112,700 |

Preserve kept every full bicubic profile and restored 64.3% of 15,313 incomplete profiles. Its full-profile share rose from 88.04% to 95.73%. Relative to guard it made 1,680 more profiles full and lost 328, for a net gain of 1,352. The preservation guarantee is relative to the input bicubic rays. It does not guarantee retention of every improvement a different correction found.

### When a positive profile still has compressed spacing

- Of 9,849 full profiles restored by preserve vs bicubic, 2,584 still touched a near pair. Preserve cleared 41,275 near pairs and introduced 12,668. At 321 pixels previously full and free of near pairs, a near pair appeared despite full positive geometry.
- Preserve produced 4,625 fewer near pairs than guard, yet more distinct profiles touched at least one (8,108 vs 7,498). The number of full profiles touching none improved slightly, by 226 vs guard (749 gained and 523 lost). Linear had the most full profiles free of near pairs. It moved the reference centers and lost 1,172 originally full profiles.
- As an exploratory scale-relative check, compare each same-layer pair to one quarter of its own center-to-center spacing. Bicubic had 27,921 such compressed pairs, guard 8,108 and preserve 8,125. Absolute and relative thresholds measure different effects when the center grid is uneven. Neither threshold is a claim about resolution or tissue identity.
- The five controls supplied another 32,000 full profiles per method. Bicubic, guard and preserve each retained the same 10 near pairs on 20 profiles. All three had identical controls. The other three methods had no near pairs in those windows.

## Sampling and scoring regions

The geometric profile counts cover the full 80×80 windows, with only internal horizontal and vertical edges counted. No cross-window joins are evaluated. The CT decoder uses all 6,400 rays per window and scores a fixed physical tube attached to the central 40×40 rays. A **20-pixel guard on every edge** contributes samples to the reconstruction but cannot define scored targets. The tube includes integer CT voxels within 13.5 voxels of the central rays’ bicubic centers and strictly closer to those centers than to any guard center. This gives 782,068 common bend targets plus 221,410 control targets, or **1,003,478 target voxels** across the 25 windows. All six methods use the same targets. There are 4,480,000 in-bounds CT samples per method, including guards and controls. The separate residual diagnostic covers only 49,316 bend targets nearest core rays still incomplete under guard.

The geometry replay uses float32 centers and directions with float64 depth offsets to reproduce the original close-neighbor measurement. These are geometric query distances before CT interpolation and rounding. The profile count is a local property. It cannot exclude distant overlaps, close spacing or a change of physical sheet.

## Reproduce

From the repository root, the first command reads [the original patch scores](../tables/patches.csv) with the standard library only. It checks the published hash and writes the full-profile counts plus their per-window breakdown. Choose a new destination.

```sh
python evidence/holdout/profiles/profile_counts.py evidence/holdout ../rayguard-profiles
```

After the [main replay](../README.md) prepares its separate workspace, the next command reuses those compiled modules and mesh files. It requires no network or CT pixel access. It checks that every method on every window reproduces the reported number of full profiles, transitions vs bicubic and near pairs before writing overlaps.

```sh
python evidence/holdout/profiles/profile_geometry.py evidence/holdout ../rayguard-evaluation ../rayguard-profiles
```

[Aggregate counts](tables/full_profiles.csv) and [window counts](tables/full_profiles_by_patch.csv) compare against bicubic. [Aggregate overlaps](tables/overlap.csv) and [window overlaps](tables/overlap_by_patch.csv) report both bicubic and guard as reference methods. All source credits and data terms are in the [main holdout report](../README.md).
