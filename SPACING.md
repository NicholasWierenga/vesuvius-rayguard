# How the grid spreads and compresses through depth

The [rendering discussion in Villa #1150](https://github.com/ScrollPrize/villa/issues/1150#issuecomment-4981637410) asks how much nominally neighboring pixels separate as the render moves off the fitted sheet. This follow-up measures the actual float32 sampling coordinates in [twenty held-out bends](evidence/holdout/README.md). We included every horizontal and vertical pair, including flagged samples. Each row covers 252,800 pairs across the 20 crops. An additional five clean controls are reported separately in the [CSV](evidence/holdout/tables/spacing.csv).

The table gives distances in isotropic CT voxels. Center distances are measured on the unchanged reference surface at zero. The actual 28-layer stack has its two middle images at −0.5 and +0.5. Linear has its own slightly different center geometry.

| Method | Offset | 5th percentile | Median | 95th percentile | Pairs <0.25 | Pairs >1.5 |
|---|---:|---:|---:|---:|---:|---:|
| Bicubic, guard and preserve | 0 | 0.701 | 1.000 | 1.119 | 0 | 2,384 |
| Linear | 0 | 0.688 | 0.997 | 1.099 | 0 | 1,421 |
| Bicubic | −13.5 | 0.507 | 1.016 | 1.547 | 3,640 | 14,893 |
| Linear | −13.5 | 0.616 | 1.010 | 1.309 | 1,506 | 2,490 |
| Guard | −13.5 | 0.532 | 1.015 | 1.401 | 1,452 | 7,738 |
| Preserve | −13.5 | 0.547 | 1.016 | 1.429 | 1,496 | 9,278 |
| Bicubic | +13.5 | 0.425 | 1.010 | 1.524 | 4,497 | 13,517 |
| Linear | +13.5 | 0.514 | 1.001 | 1.290 | 790 | 3,630 |
| Guard | +13.5 | 0.463 | 1.006 | 1.395 | 2,489 | 7,803 |
| Preserve | +13.5 | 0.460 | 1.006 | 1.421 | 2,572 | 9,408 |

The median stays near one voxel. The tails spread considerably. Across the two endpoints the default correction reduces the number of gaps larger than 1.5 voxels from 28,410 to 15,541 and the number below 0.25 from 8,137 to 3,941. Linear has substantially fewer wide gaps but moves centers. Preserve clears more local fold warnings than guard yet has more pairs in both tails at the endpoints. No spacing threshold here has been validated as a reading threshold.

`compressed_half` and `expanded_one_and_half` in the CSV also compare each nonzero edge to its **own** zero-depth distance. The [full-profile study](evidence/holdout/profiles/README.md) uses analytically evaluated positions. This table and the [profile packer](PROFILES.md) round coordinates like the native sampler. Small differences can change classifications near the cutoff.

For actual effects, compare [physical CT recovery](evidence/boxes/README.md), [signed layer-step checks](evidence/rounded/HOLDOUT.md), and [distant-ray coincidences on development bends](SLAB_COLLISIONS.md). These are separate tests. Neither a local reversal nor a near pair by itself proves visible duplication or a wrong layer.

## Replay

Retain the 25 [four-mode operator exports](evidence/holdout/OPERATOR.md) in a local directory. From the repository root run

```sh
python -m evidence.holdout.spacing ../operator-check ../spacing.csv
```

The measurement uses only saved geometry and offsets. The output contains counts and distribution summaries, with no CT voxels. [Data terms and credit](DATA.md)
