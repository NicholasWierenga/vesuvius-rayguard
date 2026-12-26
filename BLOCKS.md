# Independent depth blocks

Use the block exporter when a downstream step takes complete, rectangular depth stacks and must keep every originally qualifying block unchanged. A separate [profile packer](rayguard/profiles.py) works at single-pixel resolution. The renderer keeps its complete original output in either workflow.

## Try a matched pair

Follow the [build instructions](README.md), then run the PHerc. 9B demo in a new directory. Source CT and meshes are subject to the [scan and image credits](DATA.md).

~~~sh
python -m evidence.demo ../ray-cache ../ray-demo
python -m rayguard.blocks ../ray-demo/bicubic ../ray-demo/guard ../blocks --side 16 --margin 8
~~~

For a different pair, render the same source scan and same exact ROI using bicubic and the corrected mode. Match the layer count, step, flip, and volume registration. This exporter reads two whole ROI renders into memory. Start with a small region. Inputs must be trusted and paired. Matching metadata, coordinates, offsets and unchanged-ray intensities catch common mistakes and cannot prove identity of the scan.

When both exports record `center_samples_sha256`, the block exporter also compares their sampled CT values at the original centers. That catches a mismatched source even when every ray has moved and two volumes share a filename. It covers only sampled centers. Older exports omit this field. The output records whether the check ran.

The centered grid reserves at least the specified margin on each edge. In an 80 × 80 demo the 16 × 16 blocks cover the central 64 × 64 in a 4 × 4 grid. The tool checks the full ROI before choosing any work items, so a neighboring ray outside the selected block still counts.

1. Require every measured location in a block to have status 3. Check that no two in-bounds, same-layer horizontal or vertical neighbors are closer than 0.25 voxel anywhere on those rays. Check endpoint orientation using the finite difference of the two outermost rounded coordinate layers on each side. These checks follow the profile packer. The gap is a geometric screen chosen for inspection, with no claim that 0.25 is optimal for ink.
2. Save every qualifying native block in **native**. When the original fails, save the corrected block in **extra** only if it passes every check. Record unresolved positions as **defer** and leave their raw values in both source renders.
3. Use each block separately. **Never stitch the independent blocks.** Mixing direction fields at a join can create new failures. For a continuous ROI use one supported renderer invocation with shared-edge tiling if needed.

The local screen cannot establish tissue identity, avoid distant crossings, detect a missing source chunk or guarantee useful contrast. Recompute rays for a new depth range. Use `--min-spacing 0` to keep the rounded endpoint check and disable spacing. The diagnostic `--status-only` option skips both extra screens to show how those choices affect eligibility.

## Read the result

Open `manifest.json` for each absolute canvas position, route, warning counts, source information and hashes of the decoded integer layers. Each retained TIFF is a single depth × height × width array. Its companion NPZ contains centers, directions, signed offsets, both input masks, exclusion maps and absolute ROI. Sample position at index k is the XYZ center plus the signed offset times the selected direction. A multipage TIFF is newly encoded, while the measured integer values remain unchanged.

~~~python
import json
from pathlib import Path
import numpy as np
import tifffile

folder = Path("../blocks")
report = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
for row in report["blocks"]:
    if row["route"] == "defer":
        continue
    image = tifffile.imread(folder / row["file"])
    with np.load(folder / row["geometry"]) as g:
        first_xyz = g["xyz"] + g["offsets"][0] * g["direction"]
    print(row["x"], row["y"], image.shape, first_xyz[0, 0])
~~~

## Secondary test on the original crops

Use [the original cache preparation steps](RECHECK.md), then run the offline checks from the project root. Each replay requires a new CSV path.

~~~sh
python -m pytest -q tests/test_blocks.py
python -m evidence.block_study ../ray-cache ../blocks-original.csv --original
~~~

For each of the 12 deliberately curved 80 × 80 regions, we split the central 64 × 64 area into sixteen separate 16² blocks. A separate layout uses four 32² blocks. All layers in every block must pass. The first count checks only status 3. The second also uses the rounded endpoint test and 0.25-voxel spacing from the profile packer. The study compares each method independently on exactly the same positions.

| Method | 16², status only | 16², all checks | 32², status only | 32², all checks |
|---|---:|---:|---:|---:|
| Bicubic | 90 | 61 | 9 | 7 |
| Linear | 148 | 137 | 33 | 30 |
| Capped Gaussian σ10 | 136 | 123 | 28 | 21 |
| Gaussian σ10 + simultaneous rollback | 123 | 96 | 26 | 19 |
| Guard | 139 | 129 | 31 | 27 |
| All possible bend blocks | 192 | 192 | 48 | 48 |

**A fair comparison when keeping the native blocks.** Let every method keep a block if the original already qualifies, then try its own output only on the remainder. This changes simultaneous rollback from 96 to 100 of 192 blocks at side 16. Guard gives 129, plain capped smoothing 123 and linear 137. The other entries in the screened columns are unchanged. The arithmetic measures availability at the same canvas position. Linear uses different centers, so it cannot substitute directly into a registered stack. Run `python -m evidence.native_first` for both layouts on both panels.

The default exporter retained all 61 qualifying native 16² blocks and added 68 from the corrected renders. It deferred the remaining 63. All four clean control crops retained all their native blocks unchanged. Linear produced more qualifying blocks while changing the original centers. Capped Gaussian smoothing used the same center points and a 9.95° rotation limit but introduced new analytical failures. The simultaneous rollback variant resets all vertices incident to a new failure until no new failing triangle remains.

To check how much raw CT signal each small work item retains, we took all 7,168 measured values in each 16² block, including warnings, in every method. We used the [original decoder](evidence/ct_validation.py) with each block’s central 8 × 8 pixels defining the fixed targets and its remaining four-pixel border providing context. Each method predicts the same integer physical voxels using the known positions of its own eight nearest samples. The local targets of neighboring blocks may overlap. No target is removed for poor signal or orientation. We report the simple average of the per-block percentage error reductions relative to bicubic. The 32² layout checks eligibility only.

Among the **68 added 16² blocks**, guard had lower error than bicubic on 57. The paired mean improvement was **1.74%**, with a worst loss of 1.22%. On this same guard-selected subset, Gaussian σ10 gained 1.93% and 57 of its blocks would qualify. Gaussian with simultaneous rollback gained 1.19% with 37 qualifying. Linear had 4.93% higher paired error and 64 qualifying. The subset favors the selection rule being tested. Across all 192 blocks, including the still-flagged ones, guard’s paired gain was only 0.60%. One of the unresolved PHerc. 1447 blocks more than doubled its error.

The [complete CSV](evidence/results/blocks_original.csv) gives each method, absolute position and grid size. The `passed` and `native` columns record analytical status and CT support. The `spaced` and `native_spaced` columns also require minimum spacing and rounded endpoint checks. This is an exploratory reanalysis of previously opened data with a different decoder footprint. See [the primary comparisons](RESULTS.md) for the original whole-crop endpoint. These tests do not measure operator time, conventional TIFF-only model performance, reading or sheet identity.
