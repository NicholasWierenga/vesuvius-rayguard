# Stream a tiled guard render

Use a local 64-bit system and enough scratch space on the output drive. Supply the same registered TIFXYZ mesh, complete level-zero Zarr array and canvas coordinates as in the [standard extractor](README.md). The example requests an ROI larger than the default in-memory limit. Adjust the ROI to fit the mesh.

~~~sh
python -m rayguard surface.tifxyz scan.zarr/0 output --roi 0 0 2400 2000 --layers 28 --step 1 --tile-step 640 --stream
~~~

Use a new output directory. The CLI accepts `--mode guard` or `--mode preserve` and requires an explicit tile stride from 2 to 1024. The [numbered TIFF layers, status masks, geometry arrays and JSON fields](METHOD.md#array-contract) have the same meanings as in the in-memory tiled render. The same layer and physical depth limits apply. This option removes the in-memory pixel and sample caps.

## What is held in memory

The TIFXYZ grid and its derivative fields remain resident. RayGuard solves at most `(stride + 1)²` pixel positions at a time. It writes centers, original and corrected directions and validity to temporary files alongside the requested output. Neighbors share one locked row or column. The writer compares both copies of every shared field, including at corners.

A second pass reads the assembled rays in 160 × 160 pixel blocks with a one-pixel halo. Every triangle incident on a block pixel fits in that halo. The pass checks the full depth range on both triangulations and rejects any new failing triangle under the analytical model within that range. It computes both sets of depth limits using incident cells on both sides of every join. Only the central block contributes pixels, flags, summary counts and CT samples. Each requested sample is written once. The renderer releases each temporary file mapping after the current block copy. The selected stride, depth count, CT windows and Zarr chunk behavior all affect memory use.

The result is expected to match `--tile-step` with the **same** stride, region and solver. Changing stride or solving an untiled patch can change the correction near the borders. In guard mode a previous failure can occur at a different depth even if no new triangle fails over the full range. Preserve mode checks the original signed intervals on every owned pixel and rejects contractions within the request. Both still require in-volume CT support. Keep the status mask. See the [joining protocol](METHOD.md#joining-regions).

## Disk space and limits

For `N` pixels, `L` layers and `B` CT bytes per sample, temporary geometry needs about `71 N` bytes. The TIFFs need another `N L (B + 1)` bytes, including the status stack. Allow room for the final compressed geometry archive and headers too. For example, 2400 × 2000 pixels and 28 uint16 layers require approximately 744 MB before the archive. Reserving 1.2 GB gives room for the uncompressed geometry size again plus overhead. Free space is checked against the lower bound only. A full disk or a filesystem without large-file support can still interrupt a render.

A temporary directory stages the result until every check, sample and archive write has completed. Ordinary errors clean up this directory. A forced termination may leave `.rayguard-*` scratch files. Large output files require a compatible reader. Loading an entire NPZ member with NumPy allocates that array in memory even when the writer was streamed.

## Supplying directions from Python

The CLI uses the built-in modes. Python callers can pass a custom `solver` to `render_stream` in place of guard. The callback receives immutable copies of `p, n, valid, depth` with `lock_border=True` and must return `(directions, flags)`. Flags are ignored and recomputed. Supply `solver_id` to identify the version. The JSON records `mode="custom"`, the callable's qualified name and the supplied ID or null. This option is incompatible with preserve mode.

Every valid direction must be finite float32, match the native shape, have norm within 0.000002 of one and turn at most 10° relative to the original direction. Invalid pixels and the outer rows and columns must remain unchanged. The writer rejects a bad field before sampling. It checks the full-range geometry of the joined result independently. [Contract tests](tests/test_stream_contract.py)

## Evidence

On [ten cached development crops](evidence/results/stream/development.json) from PHerc. 343 and 211, all decoded array bytes and JSON values matched tiled in-memory rendering at stride 40. The test checked 1,792,000 uint8 CT samples, both sets of flags and limits, every status pixel and all geometry. It independently recomputed the checks on the joined fields. The two paths both reduced affected cells from 7,750 to 5,700 with zero new failing triangles. Both gained 13,958 positive depth positions and **lost 20,356** on already affected geometry. This comparison measures reproduction of the tiled solver. It offers no evidence of improved CT fidelity. The meshes and scans are described in [the data credits and licensing notes](DATA.md).

The [same ten 80² crops with preserve](evidence/results/stream/preserve-replay.json) had **5,842 affected cells, 5,903 positive positions gained and zero lost**. In-range CT support was complete. On these small real crops, peak working sets were 84.1 MiB in memory and 82.4 MiB streamed. These measurements give little reason to stream tiny crops. With one additional PHerc. 306B crop the two paths still agreed on every measured value, status, interval and metadata field. All 1,971,200 real samples were supported.

The synthetic benchmark uses a uint16 coordinate ramp and a narrow bend. Each mode runs in a fresh process. The table shows Windows peak process working set through rendering, including interpreter and input, measured before decoding the outputs for the hash.

| Requested region | Stride | In memory | Streamed | Check |
|---|---:|---:|---:|---|
| [1024² preserve, 28 layers](evidence/results/stream/preserve-1024.json) | 256 | 307.0 MiB | 75.3 MiB | Decoded SHA-256 and all summary values matched |
| [1024² guard, 28 layers at unit steps](evidence/results/stream/benchmark-1024.json) | 256 | 335.3 MiB | 149.5 MiB | Decoded SHA-256 and all summary values matched |
| [2050², two layers at ±13.5](evidence/results/stream/benchmark-2050.json) | 256 | Above the pixel cap | 102.2 MiB | 4,202,500 pixels, zero new failing triangles |

The paired synthetic cases used 75.5% less peak working set for preserve and 55.4% less for guard. The preserve pair took 20.64 seconds in memory and 19.84 seconds streamed. Timings are single measurements on a shared CPU. Actual memory and speed depend on the solver, source volume, hardware and filesystem. The Windows guard memory comparison predates the additional numerical and export checks. The 1024² preserve measurements include an explicit release of the recursive CT reader’s block buffers to avoid holding them until cyclic garbage collection. Small-crop parity figures preceded that lifetime adjustment. They do not establish a memory ceiling, a speedup or portability to other builds. Archive timestamps, member order and JSON key order can differ.

## Larger preserve runs

The [fixed-stride synthetic sweep](evidence/results/stream/large-preserve.json) used 28 unit-spaced layers and a 256-pixel stride in fresh Windows processes. The figures in this table use **decimal MB**. This is a generated ramp with a bend. No real CT or Zarr decoder is involved.

| Size | Writer | Render seconds | Render peak MB | Combined disk MB | Peak including later audit MB |
|---|---|---:|---:|---:|---:|
| 512² | In memory | 5.64 | 130.71 | 24.51 | 130.71 |
| 512² | Stream | 6.77 | 78.58 | 43.12 | 90.97 |
| 1536² | Stream | 46.61 | 80.96 | 378.02 | 281.12 |
| 2050² | Stream | 98.90 | 83.63 | 670.93 | 448.41 |

At 2050² the stream writer produced 117,670,000 samples. The audit rechecked the saved status of each position and 129,472 intensities near the bend and seams. Combined disk is the logical size of the staged files plus the geometry arrays before compression. Filesystem overhead, system file cache and swapping were not measured. No fixed upper bound on process memory follows from these measurements.

## Repeat the checks

Run from the built repository. The final two commands use the [development crop cache](REPRODUCE.md) for 343, 211 and 306B and never download missing inputs. The others use synthetic inputs.

~~~sh
python -m pytest -q tests/test_stream.py
python -m evidence.stream_benchmark ../ray-scratch --size 1024 --layers 28 --tile-step 256
python -m evidence.stream_benchmark ../ray-scratch --size 2050 --layers 2 --step 27 --tile-step 256 --stream-only
python -m evidence.stream_benchmark ../ray-scratch --size 1024 --layers 28 --tile-step 256 --mode preserve
python -m evidence.stream_scale ../ray-scratch
python -m evidence.stream_validate ../ray-cache ../ray-scratch --tile-step 40
python -m evidence.preserve_replay ../ray-cache ../ray-scratch
~~~
