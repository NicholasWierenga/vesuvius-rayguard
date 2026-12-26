# What changed when the renderer moved the rays?

**Recommendation.** Use the depth-order and signed warning checks before attributing a Reader change to a geometry algorithm. This comparison does not support a general ink-quality advantage for RayGuard. It found a local PHerc1447 improvement over uncorrected bicubic, a slightly higher point estimate for the Gaussian control, and a regression on another scroll surface. These are measurements of agreement with existing annotations. No text was interpreted.

## Primary outcome on PHerc1447

The frozen comparison covered all 7,093,309 reviewed pixels on two original Nader grids, including 1,203 unsupported sites. It gave both windings equal weight. The all-pixel difference in AUROC was **+0.000449**. The paired spatial 95% interval was −0.000554 to +0.001519 at 256 pixels and −0.000979 to +0.001928 at 512 pixels. Individual changes were +0.000941 on w058 and −0.000042 on w060.

Before correction, 68,228 reviewed pixels touched a local orientation failure within the 28-plane extent. These included 20,805 positives. The prespecified local diagnostic gave **+0.014148 AUROC**, with intervals +0.003156 to +0.023831 and +0.002097 to +0.023713 at the two block sizes. Individual changes were +0.017689 and +0.010607. Average precision increased by 0.029342 on this subset, with a 256-pixel interval of +0.008128 to +0.041109.

| Rendering | All AUROC | All AP | All FPR80 | Incident AUROC | Incident AP | Incident FPR80 |
|---|---:|---:|---:|---:|---:|---:|
| Bicubic | .829620 | .690350 | .333820 | .794810 | .633039 | .408132 |
| Guard | .830069 | .691486 | .334058 | .808958 | .662381 | .326523 |
| Linear | .830281 | .691728 | .334734 | .798574 | .643283 | .388979 |
| Capped Gaussian σ10 | .830138 | .691535 | .313931 | .811008 | .665421 | .336019 |
| Same Gaussian with rollback | .829620 | .690929 | .334337 | .803154 | .657230 | .364616 |

For the local diagnostic, the guard AUROC difference from capped Gaussian was −0.002050 (−0.005063 to +0.002102). Against Gaussian with rollback it was +0.005804 (−0.002202 to +0.019880). The difference from linear was +0.010385 (−0.000959 to +0.022354). All three intervals span zero. Linear changes sample positions as well as directions. Capped Gaussian on its own introduced 56 new full-depth reviewed warnings. Rollback is the corresponding control without new full-depth warnings.

FPR80 uses the highest inclusive byte threshold reaching at least 80% recall, chosen separately on each labelled population. Lower is favorable. For incident sites the guard difference from bicubic was −0.081609 (−0.088864 to +0.013794). Ties affect this comparison. In the follow-up sensitivity check, linear interpolation at exactly 80% recall gave .373954 bicubic, .324320 guard, .371239 linear, .318928 Gaussian and .360929 rollback. This assumes randomized inclusion of the last tie group. It is descriptive and does not provide a deployment threshold or demonstrate calibration.

## What the warning mask means

Warnings refer to reviewed pixels incident to an analytically failing triangle, with each pixel counted once per population. The narrower interval uses the reverse-order slice [6,23), spanning −8.5 to +7.5 native voxels. A triangle can already have a full-depth warning, then acquire one closer to the center. The 28-plane guarantee does not transfer to this nested interval.

| Rendering | Warnings over 28 | New over 28 | Warnings in 17 | New in 17 |
|---|---:|---:|---:|---:|
| Bicubic | 68,228 | 0 | 12,567 | 0 |
| Guard | 11,495 | 0 | 6,153 | 3,147 |
| Linear | 10,008 | 891 | 1,138 | 117 |
| Capped Gaussian σ10 | 8,807 | 56 | 2,330 | 29 |
| Gaussian with rollback | 24,067 | 0 | 13,787 | 7,828 |

At Reader depth the guard cleared 9,561 reviewed warnings and retained 3,006. The original 17-plane incident region gave ΔAUROC +0.020602. The interval was suppressed because w058 had only 218 positives with an effective 2.54 positive blocks at 256 pixels. The full-depth result uses a larger population. A failure beyond the model's depth need not disrupt any sampled Reader plane.

Changing ray geometry changed at least one of the 17 physical input bytes at 1,306,814 reviewed locations. It touched 636 of 642 inference tiles, covering the whole reviewed region. Of 1,963,858 changed output bytes, 1,190,036 (60.6%) were at sites whose own 17 inputs were unchanged. Neighborhood convolutions, tile normalization and instance normalization can spread an effect. These counts cannot isolate the contribution of each mechanism. The local incident comparison measures the effect of the complete rendering intervention.

## Secondary surfaces and the corrected order

The lead requested a second physical check after the low initial external result. A specialist with no access to model scores used only CT correspondences at fixed positions. All 45 tiles across the five non-HF surfaces favored reversing the original 28 layers. Correlation with published native CT was .959–.989 reversed and .004–.144 as stored. The 31-layer 0009B reference used symmetric half-step interpolation. We preserved the original runs and fixed the correction rule in [POLARITY.md](POLARITY.md) before running the model on the corrected stacks. Scores did not choose the direction. The two primary windings had already been independently checked and reversed.

AUROC on all reviewed pixels follows. Each of the original five arms also appears in the reproducible tables. The two columns marked initial show the original order. The remaining five use published order.

| Surface | Reviewed | Initial bicubic | Initial guard | Bicubic | Guard | Linear | Gaussian | Rollback |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ag896 | 933,802 | 0.546383 | 0.545991 | 0.842882 | 0.842874 | 0.848115 | 0.845281 | 0.845249 |
| ag405 | 1,215,000 | 0.576787 | 0.577132 | 0.850427 | 0.850171 | 0.847379 | 0.849930 | 0.850655 |
| w00 | 1,520,879 | 0.520878 | 0.522554 | 0.925483 | 0.926001 | 0.925254 | 0.925543 | 0.925391 |
| 0009B | 786,840 | 0.590731 | 0.590731 | 0.960032 | 0.960032 | 0.959421 | 0.960043 | 0.960043 |
| 0500P2 | 2,830,770 | 0.579538 | 0.579550 | 0.914934 | 0.914935 | 0.914099 | 0.914725 | 0.914737 |

Published-order guard minus bicubic on the same reviewed pixels, with the 256-pixel intervals when supported.

| Surface | ΔAUROC | 95% interval | ΔAP | ΔFPR80 |
|---|---:|---|---:|---:|
| ag896 | -0.000008 | -0.000243 to +0.000228 | -0.000077 | -0.000730 |
| ag405 | -0.000256 | -0.001294 to +0.000294 | -0.000108 | -0.000139 |
| w00 | +0.000518 | -0.000031 to +0.001228 | +0.000747 | -0.000172 |
| 0009B | +0.000000 | Insufficient change blocks | +0.000000 | +0.000000 |
| 0500P2 | +0.000001 | -0.000004 to +0.000006 | -0.000003 | +0.000003 |

The three PHerc0841 meshes overlap one physical region. Interpret them separately. The exact RayGuard example ag896 had 997 reviewed incident pixels and zero positives. Its local AUROC is undefined. On ag405 the guard reduced incident AUROC from .704938 to .652004, a change of −.052934. Only six 256-pixel blocks contained the 4,512 incident pixels, and two held all 1,489 positives. On w00 the guard increased incident AUROC from .986736 to .990094 on 8,611 pixels. Linear reached .994998. Both local comparisons lacked adequate spatial support for intervals. Neither fragment had a reviewed original incident pixel. The two fragments have other segments in the Reader training set, so they are diagnostics only.

On 0009B every reviewed guard score was identical to bicubic. On 0500P2 there were 2,384 changed score bytes in the reviewed area even though no reviewed location had a direct 17-plane byte change. Every changed score was inside a tile with a changed input elsewhere.

## Verification and limits

The native input audit covered 5,616 distinct raw CT keys across four public volumes. Of these, 149 were authoritatively absent with Zarr fill value zero. They occur only in the fragments. No positive-weight sparse contribution reached a reviewed pixel in any arm at either depth, though context tiles could include sparse data. Every valid geometric ray had all 28 trilinear footprints in bounds. Both geometry support and the review masks were retained across controls.

An independent check against the unmodified v1 sampler on 4,378 physical ray locations including 852 originally incident sites found zero mismatches in 612,920 sampled bytes and 21,890 stored support flags across 35 renders. Synthetic tests included invalid and partially supported footprints. All signed warning transitions matched the standalone tool. An independent ranking implementation checked each panel, and a separate equal-winding reconstruction verified 88 primary values to within 1.12 × 10⁻¹⁶.

The RTX 5080 Laptop GPU ran 35 original and 25 corrected inferences, totaling 57,120 tile views. Summed per-run model-stage elapsed time was 1,104.5 seconds including two cold calls. Peak GPU memory reserved by PyTorch was 1,782 MiB. Peak process working set in the inference worker was 1,872 MiB. All 60 input and output receipts passed the final hash audit. The timed runs excluded acquisition and geometry preparation. The private runs used overlapping stages. The source distribution serializes those stages for easier inspection. A clean build, fresh annotation and mesh retrieval, complete cached CT ledger, physical probes, the standalone warning example and the numerical tests were checked separately. A second full cold download and GPU pass using the packaged wrapper was not performed.

All intervals use 2,000 paired spatial block resamples. They are conditional on the chosen pages and cannot establish between-scroll generalization. Grid positions cluster, labels can reflect model-assisted refinement, and physical associations can have residual error. Scores are truncated to bytes after averaging four mirror views. All secondary groups, controls and sensitivity checks are descriptive, with marginal intervals and no adjustment for multiple comparisons. No labels were used to train or tune a detector. No new text was sought or released.
