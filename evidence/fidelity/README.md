# Matched CT fidelity on severe residual bends

The [frozen development protocol](PROTOCOL.md) asks how well an operator can
recover nearby source CT values from a stack with known physical sample
coordinates. Native bicubic geometry and the original RayGuard solver define
all target voxels, before any proposed solver is evaluated. Every method gets
the same number of usable samples at each layer. Each accepted sample must
pass the local orientation check. The scorer predicts every fixed target,
including points far from all usable samples.

This is a **development comparison** on existing stress patches. Several
candidate solvers were checked on these data. The symmetric union was added
after examining the two signed results. The original held-out study and
its decoder remain separate. No unseen scroll is evaluated by this command.

## Reproduce

Use the [repository setup](../../REPRODUCE.md) to install dependencies, build
the native prism library and populate the public development cache. The
replay needs only the pinned geometry and CT chunks for the existing PHerc.
343, 306B and 211 benchmark bends. See [sources and attribution](../../DATA.md).
Run these commands from the repository root with a fresh output directory.

```sh
python -m pytest -q tests/test_fidelity.py
python -m evidence.fidelity.replay ../ray-cache ../fidelity-run
```

The replay checks hashes and reads the available cache. A missing or
unverified object stops the run. For standalone exploration, supply
`--directions DIRECTORY` with twelve `<mesh>-<patch>.npy` files, for example
`0343-0.npy`. Each is an 80 × 80 × 3 finite floating array of unit XYZ
directions at the original bicubic centers, in the existing patch orientation.
Patches are indexed from zero within each mesh in
[patches.json](../patches.json). Without that option the replay calls
`rayguard.preserve.correct` with depth 13.5 and unlocked borders.

* `fixed/manifest.json` lists the geometry-defined counts, quotas and hashes
  for all 15 patches. Local `fixed/*.npz` files contain the geometry-derived
  signed-ray and voxel lists. Preserve their source attribution and terms.
* `summary.csv` has one row per arm, mask mode, target set and mesh, as well
  as the equal-mesh aggregate. Gains are percentage reductions versus the
  original `guard` arm. Higher is better. The column `within_one_pp` is the
  absolute increase in coverage within one voxel, in percentage points.
  A solver unable to fill a quota receives no matched aggregate for that
  group. `patch.csv` contains individual scores and `geometry.csv` records
  eligibility, positive positions, new failures and angular displacement.
* `records/` contains complete raw reports per patch and per-seed scores.
  `broad.csv` uses the unchanged existing decoder over all twelve development
  bends, with every raw sample available. The two comparisons without random
  thinning are `positive` (all orientation-positive samples) and
  `unrestricted` (all rendered samples, including warnings).
* The reusable [scorer](scorer.py) needs just NumPy and SciPy. Pass
  crop-local integer ZYX targets to `Targets`, finite crop-local XYZ sample
  addresses and measured stacks to `score`, and a previously frozen
  per-layer quota. Use the actual float32 addressing of the renderer when
  scoring exported data. The decoder uses all guard pixels at the crop edge.

## Development findings

Only eight of twelve bend patches contributed hard signed rays. None of
the three controls qualified. The resulting 3,208 signed rays cover 3,053
distinct pixels. The 28,293 failing-side and 41,714 opposite-side target
instances overlap by 12,098 voxels on two PHerc. 306B patches. The exploratory
union counts each voxel once per patch, leaving 57,909 target instances.
Across eligible crops the fixed matched sample budget is 1,211,518 sites
per method per seed, out of 1,433,600 measured sites. The three rankings
are sensitivity checks on the same scans.

The table gives paired percent reductions in mean absolute error relative
to the original RayGuard solver. Average over patches within a mesh first,
then take the mean across meshes. Negative values indicate higher error.
The rows for all positive and unrestricted sampling allow a comparison
without random thinning.

| Sampling and method | Failing side | Opposite side |
|---|---:|---:|
| Matched, native bicubic | +11.57% | −8.13% |
| Matched, native linear | −2.64% | −41.55% |
| Matched, capped vertex directions | +5.79% | +1.43% |
| Matched, capped Gaussian σ5 | +2.67% | −0.14% |
| Matched, capped Gaussian σ10 | −1.87% | +0.54% |
| Matched, Gaussian σ10 with sequential rollback | +7.14% | −13.76% |
| Matched, preserve | +4.30% | −6.55% |
| All positive, preserve | +4.43% | −7.14% |
| Unrestricted, preserve | +4.91% | −7.24% |

The preserve solver improved matched failing-side MAE on all eight patches.
Their per-mesh gains were 1.24% on 343, 8.58% on 306B and 3.08% on 211.
The gain ranged from 3.77% to 4.71% across the three sample rankings.
Nearest-only MAE improved 2.73%. Error in neighboring CT differences fell
3.38%, and 4.00% on the high-contrast subset. Of 16,040 severe depth
positions where both native and original RayGuard failed the test, 1,166
became locally positive. No originally positive depth position was lost on
these eight patches. Other arms can change registration or create new
failures. For example, capped vertex directions introduced 1,846 new failing
triangles here.

**The benefit depends on where the operator needs signal.** Opposite-side
MAE increased on six of eight patches, by as much as 14.70%. High-contrast
difference error increased 9.69% on that side. The exploratory matched
union had 3.03% higher error overall and improved on three of eight patches.
The broad twelve-bend comparison found MAE 4.0983 for preserve and 4.0451
for original RayGuard. Preserve had 1.26% higher paired error versus
original RayGuard and 1.79% lower paired error versus native bicubic.

The failing-side tube intentionally follows the uncorrected physical path.
Its strong native result illustrates this preference. The two sides can
overlap near turns. Some selected populations are tiny, especially one
PHerc. 211 bend with seven signed rays. The one eligible 343 patch receives
the weight of a full mesh. Recovery via this decoder measures retained local
CT signal, including noise and potentially neighboring plies. It cannot
confirm the identity or continuity of a specific sheet. The geometric
status belongs to the actual stack. Matched random thinning is only a
comparison of sample budgets and does not change the exported stack.
