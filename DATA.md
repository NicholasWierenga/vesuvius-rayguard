# CT and mesh provenance

The original seven source pairs are public Vesuvius Challenge objects from the [AWS Open Data collection](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/). The objects were accessed anonymously on 25 December 2026 UTC. Each test pairs a released grid with its named level-zero CT reconstruction. The [machine-readable source list](sources.json) gives the exact keys. The [object manifest](evidence/objects.json) records SHA-256 digests for the 249 input objects in this run.

## Credit and license

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. Vesuvius Challenge. [Organizer citation guidance](https://scrollprize.org/data#how-to-cite).

The source data and derived CT illustrations in `evidence/figures` are under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the [bucket license](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt) and [project data page](https://scrollprize.org/data). Respect these terms for local renders and derived images. The MIT software license does not relicense data or derived illustrations. No endorsement by the data providers is implied.

| PHerc. | Segment metadata | CT level 0 | Split |
|---|---|---|---|
| 1447 | [20260928183144](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/segments/20260928183144-w060/mesh/20260928183144-on-20250521151220-8.64um.tifxyz/meta.json) | [20250521151220](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0/.zarray) | test |
| 0343 | [20261007213123](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343/segments/20261007213123-concat_w047-w048_R5B2_z9500-11000/mesh/20261007213123-on-20250521140437-8.64um.tifxyz/meta.json) | [20250521140437](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked.zarr/0/.zarray) | dev |
| 0211 | [20261028201525](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz/meta.json) | [20250821151803](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0/.zarray) | dev |
| 0306B | [20261028110559](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0306B/segments/20261028110559-w074own_touchup_V5Rc/mesh/20261028110559-on-20250521133212-8.64um.tifxyz/meta.json) | [20250521133212](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr/0/.zarray) | dev |
| 0841 | [20260220214732](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220214732-auto_grown_20260220144552896/mesh/20260220214732-on-20250821151531-9.366um.tifxyz/meta.json) | [20250821151531](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0/.zarray) | test |
| 0009B | [20250919140325](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/segments/20250919140325-auto_grown_20250919070325767_inp_hr/mesh/20250919140325-on-20250521125136-8.64um.tifxyz/meta.json) | [20250521125136](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr/0/.zarray) | test |
| 0800 | [20251028213516](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0800/segments/20251028213516-auto_grown_20251028213516907/mesh/20251028213516-on-20250521135224-8.64um.tifxyz/meta.json) | [20250521135224](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr/0/.zarray) | test |

## Additional study

The [second holdout source table](evidence/holdout/README.md) and [frozen manifest](evidence/holdout/lock/sources.json) list five additional 2025 ESRF segment/volume pairs and their scan links. Those inputs were accessed on 26 December 2026 UTC with the same credit and CC BY-NC 4.0 terms above. The second study distributes numerical evidence, object hashes and code.

### Larger structural illustrations

The [large comparison plates](evidence/large/README.md#provenance) show matched single CT layers on two 512 × 512 regions of PHerc. 1447 and one of PHerc. 139. The source table links the specific scans, grids and licenses. The surfaces were interpolated and the CT resampled and enlarged, with common contrast limits, declared detail crops, marker overlays, scale bars and native XY sections. The panels are under CC BY-NC 4.0. They contain no labeled ink or reading results.

## Changes and figure locations

We interpolated each grid onto its scale-one pixel canvas and sampled 28 depth layers at unit spacing. We computed geometry and CT statistics on the regions in [patches.json](evidence/patches.json). The illustrations pair a single row across depth with a cropped XY cross-section and overlays of the three sampled surfaces. We changed display contrast using matched percentile limits, enlarged pixels without smoothing and added color annotations and scale bars. The four figures listed below use CT cross-sections. No ink images, readings, meshes, complete CT chunks or raw surface stacks are included.

| Figure | PHerc. | Scale-one ROI x, y, width, height | Row in ROI | CT Z |
|---|---|---|---:|---:|
| [Interval changes](evidence/figures/intervals.png) | 306B | 1440, 3240, 80, 80 | 78 | depth profile only |
| [Corner](evidence/figures/0009B-0.png) | 9B | 640, 3800, 80, 80 | 33 | 5295 |
| [Strong bend](evidence/figures/1447-0.png) | 1447 | 2240, 2480, 80, 80 | 27 | 12782 |
| [Residual folds](evidence/figures/0841-1.png) | 841 | 600, 1760, 80, 80 | 31 | 13676 |

The 306B illustration uses CT windowing at the first and 99th percentiles, the same three-way depth section, and colored maps of the computed local warning, gain and loss positions. The row was chosen by maximum loss under guard. It does not display an XY slice.

The standard CPU comparison uses a separate external build of [ScrollPrize/villa](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader) and retrieves its [license](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/LICENSE). This repository contains original comparison adapters. It includes no upstream executable or upstream source checkout.
