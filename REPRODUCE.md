# Reproduce the checks

Commands assume a shell at the repository root, a Python 3.12 virtual environment and g++ on PATH. The reported build used Windows x64, Python 3.12.16, MinGW-w64 g++ 16.1 and the versions in [requirements.txt](requirements.txt). CPU only. Other compilers and platforms may round differently. The base extraction needs NumPy, SciPy, tifffile, the decoder for your TIFF compression and Zarr for the local volume CLI.

```sh
python -m pip install -r requirements.txt
python -m rayguard.build
python -m pytest -q
python -m evidence.demo ../ray-cache ../trial
python -m evidence.check_demo ../trial
```

The demo writes bicubic, linear, guard and preserve results for the 9B corner. The reference bicubic has 371 affected cells. The original linear and guard examples have zero. Use the verifier to check all four outputs. Each stack contains 179,200 in-bounds samples. For the difficult 841 region use another output directory.

```sh
python -m evidence.demo ../ray-cache ../trial841 --sample 0841 --roi 600 1760 80 80
```

Expect 1,904 → 1,325 affected cells, 4,213 positive positions gained and 1,519 lost in the guarded render.

## Linux and Windows checks

Rebuild the C++ library per operating system. Ubuntu 24.04.3 on WSL2 used Python 3.12.3 and g++ 13.3. On mounted Windows filesystems use `python -m pytest -p no:cacheprovider --capture=sys -q` if file-descriptor capture cannot truncate a temporary file. The [comparison records](evidence/results/v2-comparison.json) cover these development crops, with four methods each.

```sh
python -m evidence.demo ../ray-cache ../demo343 --sample 0343 --roi 4760 960 80 80
python -m evidence.demo ../ray-cache ../demo211 --sample 0211 --roi 3600 520 80 80
python -m evidence.demo ../ray-cache ../demo306 --sample 0306B --roi 2120 3360 80 80
python -m evidence.check_demo ../demo343 --native-cache ../ray-cache
```

For the last command first build the optional [native comparison](evidence/native/README.md). Repeat for each export. Use `--compare PATH` to compare another host's sample and status arrays. The two builds matched all 2,150,400 exported sample values, all statuses and every geometry array on these three crops. The native comparison matched decoded TIFF values for all four methods. Both corrected arms use their prepared points and directions. The tests ran on one physical host. This is a limited reproduction check.

## Rebuild the original evidence

Use the same cache path in every command. The public data run used about 454 MB of source objects. The scripts download whole meshes and intersecting CT chunks from the [public bucket](DATA.md) with limited retries. Existing files and new downloads for published benchmark objects are checked against [recorded hashes](evidence/objects.json). Other user-selected crops can require unlisted chunks. Keep the cache outside the checkout and separate from real Zarr arrays. It contains partial volumes. Use a complete local reconstruction for general rendering.

For the pinned native comparisons first follow the [native build instructions](evidence/native/README.md) and set `RAYS_NATIVE_DIR` in this shell. To run without the optional upstream harness omit `--native` from both benchmark commands and skip `evidence.parity`. The other commands do not need native Villa code.

```sh
python -m evidence.select ../ray-cache dev
python -m evidence.select ../ray-cache test
python -m evidence.benchmark ../ray-cache dev --native
python -m evidence.benchmark ../ray-cache test --native
python -m evidence.whole ../ray-cache 1447 0841 0009B 0800
python -m evidence.summarize ../ray-cache ../tables
python -m evidence.seams ../ray-cache
python -m evidence.ablate ../ray-cache
python -m evidence.figures ../ray-cache ../figures
python -m evidence.parity ../ray-cache
```

`select` regenerates all geometry-ranked crops. `benchmark` fetches CT on demand and evaluates every method against identical fixed targets. `whole` runs all-pixel geometry across the four reserved meshes at a stride of 640 cells. These scans take several minutes on one CPU core. `summarize` writes the CSVs in the destination. `seams` and `ablate` write JSON to the cache. Compare those outputs with [the recorded results](evidence/results). `figures` regenerates the cross-sections. `parity` checks development boundary support and independent CT interpolation at global float32 addresses. Running without `--native` omits native.csv from a fresh output directory.

To enable the optional cached export test set `RAYGUARD_CACHE` to the **absolute** path of the populated cache, then rerun `python -m pytest -q`. On PowerShell use `$env:RAYGUARD_CACHE = (Resolve-Path ../ray-cache).Path`. On a POSIX shell use `export RAYGUARD_CACHE="$(cd ../ray-cache && pwd)"`. This test reads every held-out TIFF stack back from disk, compares it with benchmark input, checks clean controls and checks a joined export. Without cached inputs the real-data test skips. The original v1 suite had 16 tests. The extended suite adds numerical, export, geometry, fidelity, callback and stream regressions.

## Numerical update

The [verification guide](VERIFY.md) includes the eleven original adversarial cases, a direct test of the two rounded endpoint exceptions in PHerc. 841, the independent source comparison and a complete replay of the physical-box task. Both corrected arms are externally resampled from their own exported geometry. The native CPU comparison does not compute the corrections.

## Additional studies

[Preserve](PRESERVE.md) describes the development and matched-budget comparisons. [The separate holdout](evidence/holdout/README.md) pins both source revisions and records a new five-mesh evaluation. [Streaming](STREAMING.md) describes the memory and real tile comparisons. Each study provides its own input requirements.

## Reading the tables

- `whole.csv` counts every supported pixel once. Each cell is assigned by its upper-left pixel. `new_cells` counts previously entirely positive cells that acquire a failure. `new_triangle_sites` counts cells with **any** newly failing triangle, including cells with another failure already present. Neither number counts individual triangles. `unchanged` counts unchanged directions.
- `patches.csv` lists each patch and method, matched target count `n`, geometry, signal and reconstruction results. `close` counts adjacent sites in the same layer closer than 0.25 voxel. `close_and_similar` also requires intensity difference ≤2. `peak_jump` counts first maximum index changes >3 vs bicubic. `summary.csv` takes unweighted means of patch scores and totals counts. The three meshes supplying bends have four each. Controls are separate.
- `native.csv` compares raw float32 and rounded intensities with the upstream CPU implementation. The guarded arm is a prepared-ray sampling comparison. Its zero center and direction fields in this table are by construction. Center retention itself is checked in `patches.csv`.
- `seams.json` records failures, lost and gained depth statuses, and maximum tip movement relative to a single solve. `ablate.json` compares post-hoc alternatives with rollback. [RESULTS.md](RESULTS.md) distinguishes these exploratory tests from the frozen protocol.

The development trials tried directional projection alone, target factors from 0.35 to 0.80, 12–160 sweeps, and smooth initial directions. The resulting parameters in [METHOD.md](METHOD.md) were frozen before opening the test meshes. Only filenames, volume matching and metadata were used for the split. The published replay runs the selected parameters. Weights and fitted models are not required.
