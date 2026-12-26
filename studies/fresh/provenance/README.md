# What the 14-arm study ran

This was an in-memory comparison of direction fields under a common sampler. **The timings describe the study service.** They do not measure a released CLI, file export, profile packing or vc_reader.

## Source correspondence

The [source check](check_sources.py) verifies 54 locked code files. The [recorded comparison](source-check.json) also checks a separate implementation tree, the rounded overlay and two local Git revisions. The comparison tree was a working copy with pending changes on top of `87d7fd9` at 2026-12-26 01:22 UTC. Its contents must be distinguished from that commit.

| Arm | Implementation called by the frozen service |
|---|---|
| Bicubic, linear | `Grid.rays` in the active package. Linear uses its own centers and interpolated vertex normals. The other 13 arms keep bicubic centers. |
| Gaussian 3, 5, 10, 15 | Reflected SciPy smoothing of directions, normalization and 9.95° cap. The two additional σ10 controls reset analytical conflicts with simultaneous or sequential rollback. |
| Guard | Active corrected Guard. Its Python solver and the analytical checker and relaxation logic match `87d7fd9`. The earlier `9cfd93d` predates the contact and antiparallel fixes. |
| Preserve | The comparison tree’s Preserve implementation. Neither historical commit includes Preserve or the rounded gate. |
| Guard rounded, Preserve rounded | First run the corresponding proposal above, then the separately frozen trajectory repair described below. |
| Gaussian revert, Spaced | Two registered experimental additions. Both use actual signed offsets, inclusive global XYZ bounds and a 0.25-voxel gap floor. Revert applies conflict rollback to a capped global proposal. Spaced uses a localized proposal, projection and repair. These are distinct from the trajectory gate. |

The active kernel adds two spacing includes to the comparison tree’s kernel. The frozen gate compiles against its own pinned analytical source. The Python process imports the active Guard module first. The gate wrapper therefore uses that loaded module for analytical checks.

## Rounded repair

The frozen `gate.cpp` and overlay `rounded_gate.cpp` match after newline normalization. The study calls `gate.run` with repair and the conservative shortcut enabled, borders unlocked, and strict preservation only for Preserve. This corresponds to the overlay's default repair options on the same valid proposals at 28 offsets from −13.5 to +13.5. The Python wrappers differ. The overlay additionally validates offsets and proposal angle and returns early on an unchanged field. The frozen wrapper still enters the C++ routine. Identical timing or diagnostics cannot be inferred.

Both modes protect triangles previously clear over the entire rounded span. Preserve also protects the native positive reach of each ray on each side at sampled layers. A previously failing triangle can develop a new endpoint failure. Neither option enforces neighbor spacing. The gate's `fast=True` selects a determinant shortcut. Every CT arm separately calls `rayguard.fast.sample` and nearest-even quantization. Status codes reflect analytical reach and CT support. The post-service profile audit checks rounded tips and spacing separately.

## Clock and verification scope

Three shuffled timed passes follow one warm-up per 128 × 128 window. Wall time includes rasterization, correction, analytical status, resident sampling and rounding. The report takes medians per window and then across CT-eligible windows. The 50 and 100 ms tiers test each window's median. Grid loading, chunk reads, downstream decoding, NumPy parity checks and profile audits are outside the timer. Geometry-only windows have no CT measurements.

```sh
python check_sources.py STUDY
python check_sources.py STUDY --tree TREE --pack PACK --history
```

Use the original study source layout with `lock/`, `active/`, `tools/`, `rounded_solver/`, `full-qa/` and `fidelity/`. For a normalized checkout add `--line-endings PATH` with the replay manifest. TREE is a local comparison checkout including rounded repair. PACK contains the overlay archive and inventory. Omit `--history` outside a full Git checkout. The check reads code and registration metadata without importing solvers, accessing CT or rerunning the study. It checks source correspondence, not compiled binaries or output equality.
