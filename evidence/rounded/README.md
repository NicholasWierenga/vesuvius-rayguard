# Checking orientation at the sampled CT coordinates

**The no-new-failure test applies to the analytical ray model.** Small changes in the actual float32 query addresses can reverse a nearly collapsed edge. This independent offline check uses the saved geometry and status mask. It neither changes the layers nor reclassifies the production mask.

## Reproducible counterexample

The PHerc. 841 demo at canvas ROI (600, 1760, 80, 80) contains 6,241 cells and 179,200 supported samples per method. The unmodified and corrected fields use the same bicubic centers. The two default guard implementations tested here produced byte-identical directions, including the fields in the saved render. One was the [original 9cfd93d implementation](https://github.com/NicholasWierenga/vesuvius-rayguard/tree/9cfd93d), the other the revised build. Their analytical triangle flags also matched. Updated numerical contact handling alone does not prevent address rounding.

| Measure | Bicubic | Guard |
|---|---:|---:|
| Affected cells, analytical full range | 1,904 | 1,325 |
| Affected cells, rounded tips only | 1,904 | 1,327 |
| Affected cells, rounded full range | 1,904 | 1,327 |
| Newly affected full-range triangles after rounding, relative to rounded bicubic | 0 | 2 |
| Newly affected full-range cells after rounding, relative to rounded bicubic | 0 | 2 |
| Recorded positive samples with a rounded warning | 4 | 8 |
| Recorded warnings with a positive rounded path | 3 | 0 |

Both newly affected cells were clear in bicubic and clear in the analytical corrected field. At signed depth −13.5 the following minimum vertex determinants become strictly negative using the actual first layer step. Coordinates are zero-based, relative to the ROI, and identify the cell's upper left corner. Triangle masks match `geometry.npz`. The table uses the unscaled signed volume derivative for a one-pixel step on each raster axis and a one-voxel step in depth. Units are CT voxels cubed per square raster pixel per voxel of depth.

| Local x | Local y | Mask | Analytical determinant | Rounded one-sided determinant |
|---:|---:|---:|---:|---:|
| 35 | 16 | 4 | +0.00005512 | −0.00009351 |
| 38 | 17 | 8 | +0.00021462 | −0.00017015 |

Across this crop guard gains 4,213 and loses 1,519 analytical positive sample positions relative to bicubic. For the rounded paths it gains 4,213 and loses 1,526. Analytical limits stay useful for the stored ray model. They cannot guarantee the orientation of the finite-precision layer steps. [Recorded counts](review841.csv)

## Run offline

Use the [normal build and demo instructions](../../REPRODUCE.md). The exact checker requires NumPy 2, Python 3.12 and a C++17 compiler with signed 128-bit integers such as x86-64 GCC. It builds a small separate library inside a **new** output directory. The checker uses no network. The input preparation can fetch publicly licensed source objects if the cache is incomplete.

First prepare the render once from the repository root.

~~~sh
python -m rayguard.build
python -m evidence.demo ../ray-cache ../trial841 --sample 0841 --roi 600 1760 80 80
~~~

Run the exact synthetic tests and check both saved methods.

~~~sh
python -m evidence.rounded.verify --demo ../trial841 --out ../rounded-841
~~~

For an additional comparison with 9cfd93d, first build that revision in a separate trusted local checkout by running `python -m rayguard.build` there. Return to this checkout and run the following command with a fresh destination.

~~~sh
python -m evidence.rounded.verify --demo ../trial841 --original ../rayguard-v1 --out ../rounded-compare
~~~

The optional `--original` imports the local reference package. Confirm its revision and rebuild it locally first. The verifier compares the supplied library and does not verify its commit. The checker compares the default guard directions and triangle flags from both builds with the saved field. It checks the 28 layer dimensions, support, geometry, analytical flags and status mask. It does not independently recompute CT intensity values. Without any input flags, `python -m evidence.rounded.verify --out ../rounded-synthetic` runs just the synthetic checks. The script requires Python assertions to be enabled.

## Signed test

1. Reconstruct every global query address exactly as the sampler does. Multiply the float32 unit direction by the float32 signed depth and then add the float32 center. This is coordinate rounding, separate from TIFF intensity quantization.
2. On each pair of adjacent layers, interpolate those two rounded positions linearly in depth. For each of the four oriented triangles per cell and each of its three vertex step vectors, evaluate the signed determinant at both ends of that step. The low and high outer tips use the inward adjacent layer with the derivative oriented along increasing signed depth. Each interior layer has two one-sided derivatives.
3. With local step parameter s in [0, 1], the signed determinant is `J(s) = (1−s)c + s d − a s(1−s)`. Here c and d are the endpoint determinants and a is the determinant of the changes in both edges and the vertex step. A nonpositive endpoint is a warning. If both endpoints are positive, an interior contact occurs exactly when `a > |d−c|` and `(d−c−a)² ≥ 4ac`. This includes a double root with no sign reversal.
4. For the rounded test, independently scale each coordinate axis by a positive power of two until every binary32 address is an exact integer. Translation and positive scaling preserve signs. Checked coordinate and product bounds keep the integer calculations within range. The checker stops on a bound violation. The analytical comparison separately uses float64 endpoint interpolation and the stationary point of the ideal quadratic.
5. A cell or triangle counts once in the full-span union. The per-sample test splits the center interval exactly at signed depth zero. A sample is positive only if all incident triangles are positive from that center through the sample, including both derivative choices at every intervening layer boundary. At the destination it uses the incoming step. This is an explicit interpolation convention between actual sampled addresses. It cannot establish global injectivity, resolve nonlocal sheet overlap or identify tissue.

The synthetic checks include signed contacts at either outer tip, an interior collapse missed by testing only the layers, a positive analytical edge rounded to zero and a separate Bernstein-form determinant check on a small integer lattice. The real-data replay also compares both tip bitmaps against `rayguard.endpoint.rounded_endpoint_flags`. There were no disagreements in this example.

## Data and scope

The source is PHerc. 841 segment 20260220214732, registered to the 20250821151531 scan. The [data credits and terms](../../DATA.md) apply. The study uses resampled geometry and publishes aggregate measurements. It contains no source voxels, rendered imagery or text readings. This is a numerical regression example selected because it failed. It is not a prevalence estimate.
