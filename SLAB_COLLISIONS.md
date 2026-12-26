# How often do distant rays sample almost the same point?

On the 12 development bends, **preserve reduced the number of affected sites by 36.0% relative to bicubic** and by 32.2% relative to Gaussian smoothing with matched rollback. The original guard did better on this measure. Preserve had **6.1% more** affected sites than guard. This development check used previously opened geometry. Its methods, radius and comparisons were fixed before measuring these 3D distances. It supplies no independent test-set evidence.

[Predeclared diagnostic](evidence/SLAB_PROTOCOL.md) · [All per-crop counts](evidence/results/slab_collisions.csv)

## What counts

Each method samples exactly 2,150,400 sites across the bends, or 28 × 80 × 80 per crop. The search compares every layer to every other layer as well as within each layer. A **distant ray** differs by at least two rows or at least two columns. A site is affected if any sample on a distant ray lies strictly less than 0.25 CT voxel away in 3D. Each index (layer, row, column) counts at most once. A pair counts once regardless of which site is first. No samples were dropped based on warning status. Searches never cross crop boundaries.

| Method | Affected sites on distant rays | Share of sites | Distant pairs | All close sites | All close pairs | Cross-layer pairs |
|---|---:|---:|---:|---:|---:|---:|
| Bicubic | 112,673 | 5.24% | 90,219 | 149,232 | 148,846 | 19,906 |
| Guard | 67,940 | 3.16% | 49,062 | 103,591 | 91,451 | 20,031 |
| Gaussian σ10 + matched rollback | 106,319 | 4.94% | 80,954 | 143,657 | 135,195 | 19,719 |
| Preserve | 72,055 | 3.35% | 50,370 | 111,269 | 88,460 | 19,924 |

All close sites and pairs include neighboring rays. Cross-layer pairs are a subset of all close pairs and may also be distant. The additional CSV column `outside_3d_pairs` counts pairs separated by at least two in any index, including the depth index. This count was 90,219 for bicubic, 49,067 for guard, 80,954 for Gaussian with matched rollback and 50,398 for preserve.

Preserve produced fewer **all** pairs than guard but more distinct sites in such pairs. A dense cluster can produce many pairs from just a few sites. The primary measure counts affected sites on distant rays.

| Mesh | Sites per method | Bicubic | Guard | Gaussian + matched rollback | Preserve |
|---|---:|---:|---:|---:|---:|
| PHerc. 343 | 716,800 | 16,675 | 6,050 | 16,027 | 6,279 |
| PHerc. 211 | 716,800 | 29,034 | 13,462 | 23,881 | 13,535 |
| PHerc. 306B | 716,800 | 66,964 | 48,428 | 66,411 | 52,241 |

Preserve had fewer affected sites on all 12 bends versus both bicubic and Gaussian with matched rollback. It had fewer on 4, tied on 1 and had more on 7 versus guard. PHerc. 306B bend 0 accounts for 31,333 of the 72,055 preserve sites. The three separately analyzed clean controls had zero close pairs of any kind across 537,600 sites per method.

## Which sites change?

The following transitions use the same layer, row and column in the two fields. The physical position and the identity of a nearby partner can change. Cleared plus persistent equals the reference count. Persistent plus new equals the final count.

| Comparison on distant rays | Cleared | Persistent | New |
|---|---:|---:|---:|
| Bicubic to guard | 84,246 | 28,427 | 39,513 |
| Bicubic to Gaussian + matched rollback | 7,895 | 104,778 | 1,541 |
| Bicubic to preserve | 76,826 | 35,847 | 36,208 |
| Guard to preserve | 33,671 | 34,269 | 37,786 |

A local orientation repair does not rule out proximity to another ray. The next table counts affected distant-ray sites within each orientation transition, divided by all sample indices in that transition. Orientation is assessed at each signed sample distance from the two per-ray first-root limits. Every method starts from the same 146,585 warning sites and 2,003,815 locally positive sites.

| Method | Warning to positive | Still warning | Positive to warning | Still positive |
|---|---:|---:|---:|---:|
| Guard | 8,429 / 43,212 | 29,236 / 103,373 | 1,232 / 3,838 | 29,043 / 1,999,977 |
| Gaussian + matched rollback | 482 / 3,714 | 48,347 / 142,871 | — | 57,490 / 2,003,815 |
| Preserve | 6,828 / 41,847 | 32,129 / 104,738 | — | 33,098 / 2,003,815 |

A dash means the group is empty. Of the restored positive sites under preserve, 16.3% had a close query on a distant ray. These groups differ by method. A restored site's partner may be new. Neither the local test nor a finite search radius proves sheet identity, continuous injectivity or improved CT fidelity. No CT intensities entered this comparison.

## Reproduce

Use the existing development mesh cache and a built RayGuard library. Run from the repository root with the script placed under `evidence/`.

~~~sh
python -m evidence.slab_collisions CACHE slab_collisions.csv
~~~

The script reads the frozen development boxes from `evidence/patches.json`. Each full crop is solved independently with the same bicubic centers and half-integer depths from −13.5 through +13.5. The Gaussian comparison caps σ10 direction smoothing at 9.95° and applies `constrain(..., sweeps=0)`, which enforces the same native interval obligations without subsequent refinement. Guard uses the original guard method in this build. The search evaluates the renderer's global float32 query expression, then promotes those positions to float64. An exact KD-tree search supplies candidate pairs. A squared-distance check enforces a strict boundary. The synthetic test compares with an exhaustive enumeration and includes an exact-threshold exclusion. All site transitions and per-crop orientation partitions were checked against their denominators.

The CSV contains one row per crop and method. The first reference is bicubic and the second is guard. Bicubic's comparison against guard is left blank. Columns ending in `_distant` count the subset in the named orientation group with a near query on a distant ray. All results are aggregate counts from the same development geometries credited in the repository's data documentation.
