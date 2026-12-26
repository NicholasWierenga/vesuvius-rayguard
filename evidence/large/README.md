# En-face CT views and the underlying cross-sections

Open [the main PHerc. 1447 plate](figures/1447_75.png) at full size. In the outlined area, the bright ridge cutting into the dark gap from the left changes shape along the bend. In the native XY section below it, the bicubic endpoint trace doubles back near the red points. The corrected traces follow a wider path. Linear has the fewest local warnings here, with a change in center registration. These are structural CT views. The comparison makes no claim about which neighboring structure a ray should hit.

![A 512 by 512 pixel bend, enlarged detail, depth section and matching CT plane for bicubic, linear, Guard and Preserve](figures/1447_75.png)

The illustration responds to [the Villa discussion about spacing, visual artifacts and alternative renderers](https://github.com/ScrollPrize/villa/issues/1150#issuecomment-4981637410). These are deliberately chosen examples from previously evaluated regions. The [separate holdout study](../holdout/README.md) measures reconstruction error on fixed physical targets.

## Reading the plates

Each method renders the full 512×512 window in one pass with unlocked borders, 28 unit-spaced offsets from −13.5 to +13.5 and 7,340,032 in-bounds CT samples. The top view shows one outermost sample layer. Gray values come from trilinear interpolation of level-zero CT, rounded to uint8. The display uses the 1st and 99.5th percentiles of each window’s entire bicubic stack, applied identically to all four methods and all rows. Zooms use nearest-neighbor display. No projection across the stack or signal filtering was applied.

- **Top row.** Counts cover all 261,121 cells over the full continuous slab. One failing triangle on either diagonal flags a cell. Maximum center shift compares each field to the original bicubic centers. The white bar represents 64 surface pixels. Physical spacing varies over the unwrapped surface.
- **Local detail.** The 64×44 inset contains 2,816 positions on the single displayed layer. A flagged position lies outside the common positive interval of its incident triangles. The pair count checks all 5,524 horizontal and vertical in-plane edges for actual float32 query separation below 0.25 voxel. It includes flagged positions.
- **Depth section.** The green ticks point to the same surface row in all four insets and to the displayed offset in the depth strip. The entire stack remains available to this comparison, including flagged samples.
- **Native XY.** The unmodified CT plane under the colored points is identical across the four columns. X increases rightward and Y increases downward. Cyan denotes centers, gold denotes endpoints clear under the local model and red denotes flagged endpoints. A dot appears only when the point is within half a voxel of this XY plane and inside the displayed bounds. On the persistent and adverse plates the selected plane intersects the projected samples but misses the centers of the detail, so there are no cyan dots. The white bar represents ten CT voxels.

## Three different outcomes

| Example | Full 512×512 origin | Detail origin | Display offset | XY origin and Z | Full-slab flagged cells, bicubic / linear / Guard / Preserve |
|---|---|---|---:|---|---|
| [1447 main](figures/1447_75.png) | 1984, 500 | 2215, 692 | −13.5 | 3176, 2818, 11254 | 4,588 / 1,348 / 1,265 / 701 |
| [1447 persistent fold](figures/1447_max.png) | 4104, 2544 | 4337, 2754 | −13.5 | 5426, 3011, 13007 | 10,507 / 8,937 / 7,892 / 5,545 |
| [139 adverse case](figures/0139_max.png) | 7448, 3144 | 7762, 3356 | +13.5 | 2663, 2747, 5913 | 18,609 / 18,287 / 17,110 / 14,869 |

In the **main detail**, Guard lowers the count of flagged positions from 425 to 43, Preserve to 8 and linear to 0. Close pairs fall from 193 to 54, 60 and 0 respectively. The bicubic center grid has median adjacent spacing 1.086 voxels. At the displayed endpoint the median is 1.022 for bicubic, 0.980 for Guard and 0.980 for Preserve. Adjacent gaps above 1.5 voxels fall from 71 for bicubic to 14 for either correction. Linear moves centers by up to 3.10 voxels across the full window.

In the **persistent detail**, Preserve leaves 945 flagged positions and 357 close pairs. Bicubic has 1,363 flagged positions and 340 close pairs. Fewer failures can coexist with tighter local sampling. In the **adverse detail**, the Guard and linear results have no flagged positions or close pairs. Preserve leaves 87 flagged positions and 109 close pairs. Bicubic has 217 flagged positions and 39 close pairs.

These are post-hoc illustrations. We enlarged three regions from the [original geometry selection](../holdout/lock/selection.json), moving the crop when needed for complete support. In each enlarged region we inspected the two extreme layers and searched over 64×44 detail boxes within 40 pixels of the prior target. The main and persistent boxes illustrate large local reductions vs bicubic by Guard and Preserve respectively. The adverse box illustrates a large local increase vs Guard by Preserve. The depth strip uses the row with the most corresponding changed flags. The XY plane passes through the rounded Z of a middle changed bicubic endpoint in that row. The source keys and exact window locations are in [regions.json](regions.json).

## Numerical limits

The plots use **Guard from this corrected build**, with the updated edge handling. For these three windows its float32 directions matched the earlier [9cfd93d build](https://github.com/NicholasWierenga/vesuvius-rayguard/tree/9cfd93d) exactly. The replay matched every byte of the 12 original uint8 stacks and float32 direction arrays on the test machine. This agreement is specific to these windows. Both Guard and Preserve held all centers fixed and the largest measured angle from the bicubic direction was below 9.950004°. Neither introduced an analytical triangle failure on a previously clear triangle over the requested span. Guard did shorten some positive signed intervals already limited by folds. Preserve shortened none.

**Rounded endpoints are a separate test.** The one-sided finite difference between the outermost two actual float32 CT addresses can disagree with the continuous model. In the main example neither corrected method added a cell that had passed both rounded bicubic endpoint tests. In the persistent example Guard added 96 and Preserve added 133 such cells. In the adverse example the counts were 0 and 20 respectively. Of these new rounded failures, 25 Preserve cells in the persistent example and all 20 Preserve cells in the adverse example had also passed the continuous bicubic test. The 96 Guard cells in the persistent example were already flagged in the original continuous slab. Linear introduced 410 newly failing rounded endpoint cells across the full main window despite zero analytical flags in its single-layer detail. Treat the plotted flag counts as local model diagnostics. For stricter profile selection use the independent spacing and endpoint checks available in the repository.

The [main](figures/1447_75.json), [persistent](figures/1447_max.json) and [adverse](figures/0139_max.json) sidecars record both tests, endpoint and center spacing, sample counts and SHA-256 hashes of the complete direction arrays and uint8 stacks.

## Reproduce

From the repository root with Python 3.12 and g++ installed, use a virtual environment with the root requirements. To make only the main comparison, run the following commands.

```sh
python -m pip install -r requirements.txt
python -m rayguard.build
python -m evidence.large.render ../rayguard-large --case 1447_75 --download
```

For all three, reuse the same external workspace.

```sh
python -m evidence.large.render ../rayguard-large --download
```

The script checks every listed object against [the byte counts and SHA-256 hashes](objects.json). A fresh full run uses 165 anonymous public AWS objects totaling 327,649,332 bytes. Only the requested chunks and listed mesh objects are cached. The workspace contains a partial CT volume. Omit the download flag to validate and reuse an already complete cache. The output figures and JSON summaries appear in the workspace’s figures directory. The comparison prints whether each numerical sidecar reproduced exactly. Compilers and floating-point libraries can produce small numerical differences.

## Provenance

Public ESRF Grenoble scans, acquired in 2025 and accessed anonymously on 26 December 2026 UTC. Each released TIFXYZ grid is paired with its own masked level-zero CT reconstruction.

- PHerc. 1447, scan 20250509011039, 8.640 µm per voxel. [Mesh 20260928183143](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/segments/20260928183143-w058/mesh/20260928183143-on-20250521151220-8.64um.tifxyz/meta.json) and [volume 20250521151220](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0/.zarray).
- PHerc. 139, scan 20250720065842, 9.362 µm per voxel. [Mesh 20260115000000](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/segments/20260115000000-w044_2026011522/mesh/20260115000000-on-20250728140407-9.362um.tifxyz/meta.json) and [volume 20250728140407](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0/.zarray).

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. Vesuvius Challenge. [Citation guidance](https://scrollprize.org/data#how-to-cite).

The source data and the three derived plates remain under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), separate from the software license. See the [public bucket license](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt). Changes include cropping, interpolation, direction correction, resampling, display contrast and annotations.
