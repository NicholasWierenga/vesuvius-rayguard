# How the correction works

## Prior work and scope

The ray export and continuous-depth test have direct precedent in [Villa PR #1761 by aviad12g](https://github.com/ScrollPrize/villa/pull/1761). That proposal captures the renderer’s final coordinates, directions and offsets for inspection and evaluates the depth minimum for both cell diagonals. Its capture is designed to preserve the TIFF output. RayGuard independently implements the corresponding local triangular model on its own scale-one pixel lattice. It solves for the first singular depth on either side of zero, constrains the directions, then resamples the source CT. We did not run the PR’s diagnostic or compare its file format or thresholds. We claim no priority for the diagnostic geometry.

[Villa PR #2449 by evilaliv3](https://github.com/ScrollPrize/villa/pull/2449), merged on 29 November 2026, supplies interpolated vertex normals for linear patch sampling. Our native linear comparison includes that change. The separate capped vertex arm tests how much the direction field alone helps when retaining bicubic positions. Direction continuity across patch boundaries can remove a visible step while leaving convergence at larger depths. For example, on PHerc. 841 the linear field still had 191,281 affected cells under our full-range test.

The contribution evaluated here is bounded direction correction with fixed centers, rejection of newly failing triangles, shared-edge tiling, and the resulting CT stacks with original and corrected per-ray depth limits. The [held-out comparisons](RESULTS.md) include cases where the simpler options win.

The [preserve option](PRESERVE.md) adds monotone signed per-pixel intervals. The [streaming path](STREAMING.md) implements the same tile convention with disk-backed arrays. The limitations below concerning previously affected depths describe the original default guard mode.

## Reconstruct the nominal raster

The reference is [vc_render_tifxyz at Villa 54e1f07](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/src/vc_render_tifxyz.cpp) with scale one, level zero, no transform or reorientation. The [native CPU comparison](evidence/native/README.md) exercises the underlying vc_reader routines. The default comparison here requests 28 layers explicitly. The upstream CLI defaults to a single center sample.

`Grid.read` consumes `x.tif`, `y.tif`, `z.tif` and `meta.json` with scale [sx, sy]. XYZ in CT voxel units must already correspond to the requested volume. Coordinates that are negative or nonfinite are invalid. The optional first page of `mask.tif` must be a 2D image with integer-sized blocks per grid vertex. A zero anywhere in a block invalidates that vertex. A cell needs four valid vertices. The whole canvas has rounded dimensions W/sx by H/sy for W by H stored vertices.

The bicubic center uses tensor Hermite interpolation. First derivatives are centered, one-sided at holes and boundaries, or zero when neither neighbor exists. Mixed derivatives use four diagonal samples on a complete stencil and the available cross-differences of first derivatives elsewhere. The patch derivatives give each pixel its unit normal. The linear alternative interpolates positions and unit vertex normals bilinearly and normalizes again. Degenerate blends fall back to the patch normal. A degenerate final normal has no supported depth ray.

## Test the actual pixel lattice

Let P be a center and D a unit direction. The requested physical position at signed depth t is `F = P + t D`. A depth stack defines a sampled map. Connect triples of neighboring **pixels** into triangles, checking both diagonals of every square. Each triangle interpolates P and D affinely across its interior, without renormalizing between pixels. This is a local test of the stack's discrete geometry. It does not certify the smooth Hermite map between pixels.

For an oriented triangle (i, j, k) let `u = Pj − Pi`, `v = Pk − Pi`, `s = Dj − Di` and `r = Dk − Di`. At each vertex direction N in {Di, Dj, Dk} the signed volume derivative is

```text
J(t) = dot(cross(u + t s, v + t r), N)
     = a t² + b t + c
```

At a fixed t, J varies affinely across the triangle. Positivity at all three vertices suffices throughout that triangle. For each vertex with c > 0 find the first root in each direction from zero. For positive depth the distance is `2c / (sqrt(b²−4ac) − b)` where the square root exists and the denominator is positive. For negative depth use +b instead. Otherwise there is no root on that side. A zero at a tangency also counts. If c ≤ 0 both distances are zero. The first root can lie between two positive endpoint values, which a check of just the first and last layers would miss.

Take the shorter distance across all incident triangles separately on each side of each ray. A triangle fails if it has any nonpositive Jacobian at any depth in the closed request. A cell is counted once if any of its four possible triangles fails. All three vertices of a tested triangle must be supported. A pixel with no incident triangles is explicitly unresolved. The calculation uses float64 arithmetic on float32 geometry. For nearly double roots the implementation reevaluates the signed volume from displaced edges at the stationary point. Finite roots are biased inward by 512 double-precision epsilons in relative distance to catch rounding at closed endpoints. Very close positive misses may conservatively receive a warning. Near-antiparallel averages are skipped at initialization, where a noisy tangential direction can otherwise exceed the cap.

**Continuous model and actual sample coordinates differ.** The analytic test uses the float32 center and direction as real vectors, then computes in float64. The sampler rounds each final address to float32. On PHerc. 841 at `--roi 600 1760 80 80`, the corrected field has 1,325 affected cells compared with the original 1,904, with no newly failing triangles in the model. Two previously clear cells have a nonpositive determinant at the negative end when measured using the two outermost rounded layers. Their upper-left canvas pixels are (635, 1776) and (638, 1777). See the [reproducible test](tests/test_0841_precision.py) and [endpoint counts](evidence/results/endpoint_exceptions.csv).

## Correct without moving P

1. If the original field passes everywhere, return it unchanged. Otherwise initialize a direction field near bad cells from a normalized Gaussian average of the original directions (σ = 10 pixels). Move toward that field within a 9.95° cone, at full strength within 12 pixels and tapering to zero at 24. No intensities enter the optimization. The initializer can mix directions across small gaps. The cap and local checks remain necessary.
2. Within the expanded neighborhood, estimate the 2D derivative of D in each triangle's tangent frame. For a unit tangent q, the scalar `qᵀ (∂D) q` measures how quickly neighboring rays converge or diverge in that direction. Its extrema are the eigenvalues of the symmetric part. Limit the largest absolute eigenvalue toward `0.65 / T` for half-depth T. When `q = r u + h v`, the derivative uses weights `(−r−h, r, h)`. A least-squares update distributes the excess along q in proportion to these weights, with relaxation 1.35. Renormalize after projecting to the original cone. Alternate sweep directions for 16 passes.
3. Reconcile formerly sound triangles near the limit for up to 12 more passes. These linearized steps propose directions. The full quadratic test decides whether they are usable. If a previously passing triangle now fails, restore **all three** original rays. Repeat until no such triangle exists. Resets never introduce a new modification. At least one changed vertex is restored at each rejection, so the finite process terminates. A final check covers all output cells.

This rejects new full-interval failures by triangle, including triangles inside an already affected cell. **An already failing triangle can fail sooner or on the other side.** Some individual depth samples therefore lose positive status. No claim is made about global injectivity, inter-sheet overlap, the exact tissue sampled, or which depth carries the best signal. A 9.95° rotation can move a tip by 2.34 voxels at T = 13.5.

## Joining regions

An ROI is an independent solve. Its boundary has fewer incident triangles. **Do not concatenate independently solved, nonoverlapping ROIs.** In a QA stress test, dividing an 80 × 80 crop into two unguarded 40 × 80 halves and joining them created 990 newly failing triangles in 267 cells, of which 254 were previously entirely positive. Nine of twelve bend crops exhibited the issue. The largest change of a tip relative to a single solve was 4.646 voxels.

Use `--tile-step S`. Internally, `rayguard.tiles.tiled` makes tiles up to S+1 pixels wide and high at stride S. The outermost row and column on each side stay fixed to the native field. Adjacent tiles share exactly one such row or column. The renderer checks the assembled output again, including every transition, and derives the status mask and limits from this assembled field. The 40-pixel stride test produced zero new failing triangles, both for one join and at a four-tile junction. Tiling can leave more unresolved cases. A tiled solve need not equal a single solve. See [seam results](evidence/results/seams.json).

For manual processing beyond the ROI memory limit, use `--lock-border` on every tile with the same grid, step, layer count and orientation. Share one pixel at each edge, including corners. Assert identical shared centers, directions, offsets and intensities. Keep one copy of each shared pixel. Cell flags belong to the tile covering the cell, with the last padding row and column omitted. Recompute `check(..., intervals=True)` for both original and joined fields across each join with at least a one-pixel halo. Alternatively, take the minimum nonnegative limit for each side over incident tiles, ignoring −1 unless all are −1, and regenerate the status mask. Copying just one tile's mask can miss the limiting triangle from the other side.

## Array contract

`geometry.npz` contains plain arrays. Use `np.load(..., allow_pickle=False)`.

| Key | Shape | Meaning |
|---|---|---|
| `xyz` | H,W,3 | Float32 global center coordinates, XYZ order |
| `original`, `direction` | H,W,3 | Unit vectors before and after the solve. In uncorrected modes both are the requested mode's vectors. |
| `valid` | H,W | Geometric support. Invalid vectors and centers use zero placeholders. |
| `offsets` | D | Float32 signed distances in layer order. Signs reverse with `--flip-normals`. |
| `before`, `after` | H,W | uint8 cell flags at upper left. Bits 0–3 index the triangle's right-angle vertex, clockwise from upper left. Last row and column are padding. |
| `prior_limits`, `limits` | H,W,2 | Float64 distances toward negative and positive offsets, respectively. −1 means no incident triangle, 0 means a failure at the center, values greater than T mean clear through T. Only use within the request. |

The JSON records the source array’s origin and shape in ZYX order. Read the support bit of `status.tif` before interpreting a pixel. For a requested depth t the orientation bit is set for supported samples if `abs(t) < limits[..., int(t >= 0)]`. Positive offsets gained and lost in the JSON count geometric status changes over all signed sample distances, regardless of CT bounds. Trilinear interpolation uses global float32 coordinates, ZYX weights and round-to-nearest-even conversion. An independent [rounded endpoint check](ENDPOINTS.md) can still expose local compression or reversal in float32 sample coordinates. Use the [profile filter](PROFILES.md) when complete profiles must also pass that discrete endpoint test. We never repeat the last good value, rescale a ray or replace a warning sample with its neighbor.
