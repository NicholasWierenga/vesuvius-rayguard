# Saved-stack verification on the locked holdout

[Pack and verify complete profiles](../../PROFILES.md) after this check using the retained operator exports.

This additional check reads the 25 windows in [the original lock](lock/selection.json) and uses the production `rayguard.render.render` exporter in its four modes. It reloads the saved TIFFs, status masks, geometry and metadata. It reuses the recorded windows, volume bounds and chunk addresses. It does not select new areas, change the decoder or recompute the reconstruction scores.

## Reproduce offline

Build RayGuard and the [native CPU comparison library](../native/README.md) and set `RAYS_NATIVE_DIR`. Use the `inputs/` directory populated by the [holdout replay](README.md). From the v2 checkout, choose a new output directory outside the checkout.

```sh
python -m rayguard.build
python -m evidence.holdout.operator_replay ../rayguard-evaluation/inputs ../operator-check --keep-exports
```

The script verifies the locks, frozen solver sources, mesh inputs, CT chunks and reference tables. All source files must already be present. It writes `operator.csv` and `operator.json`. Temporary exports are removed as each window finishes. The example adds `--keep-exports` to retain the four stacks per window for private inspection. These outputs carry the source scans' [data terms and credit](../../DATA.md). The tool does not download anything.

## Recorded check

Windows x64, Python 3.12.16, MinGW-w64 g++ 16.1.0, CPU only. All 20 bend windows and five controls were included. Each row accounts for 25 stacks with 28 layers of 80 × 80 pixels.

| Export mode | Native input | Decoded samples | Integer mismatches | Largest absolute float32 difference |
|---|---|---:|---:|---:|
| Bicubic | Original grid | 4,480,000 | 0 | 0 |
| Linear | Original grid | 4,480,000 | 0 | 0 |
| Guard | Exported rays | 4,480,000 | 0 | 0 |
| Preserve | Exported rays | 4,480,000 | 0 | 0 |

The native grid and Python paths agreed exactly on baseline centers and directions. For Guard and Preserve, the native comparison uses the saved centers and corrected directions. It checks sampling along those rays. The native library does not independently generate the corrections. The float32 comparison recomputes unrounded samples from the saved geometry. Integer mismatches compare native values directly to the decoded TIFFs. Other compilers and systems may round differently.

The geometry and status checks also matched the recorded cell counts, count of changed intensity values, new triangle sites and per-layer gains and losses in [patches.csv](tables/patches.csv) and [depth_status.csv](tables/depth_status.csv). This establishes consistency between the studied windows and on-disk production exports. No inference about readability or layer identity follows from agreement with the CPU sampler.

[Per-window comparison](tables/operator.csv) · [Summary](tables/operator.json)

The five meshes and cropped CT data are credited in the [holdout documentation](README.md). Giorgio Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, Vesuvius Challenge, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
