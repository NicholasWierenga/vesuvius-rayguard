# RayGuard and the 17 planes used by Reader v3

This source package tests whether correcting local orientation failures in a 28-plane CT render changes a frozen Reader's agreement with existing annotations. It also provides a standalone warning tool for the exact depth range delivered to the model. The software was developed and tested with OpenAI Codex and specialist AI agents. No model was trained or selected on these results. Keep the downloaded data, rendered arrays and prediction maps local.

Read [results and limitations](RESULTS.md), the [original protocol](PROTOCOL.md), the [depth-order correction](POLARITY.md) and [credits](NOTICE.md) together. The original external depth order was wrong. Both orders are reproduced for transparency. The two primary PHerc1447 windings already had the verified depth order. The 17-plane warning audit and tied-threshold sensitivity are follow-up diagnostics.

## Quick use without labels, weights or a GPU

Run from `studies/reader` in a full Git clone. The script checks the exact historical blobs at the pinned revision. A ZIP or single-commit checkout lacks this history. Run the optional GPU study in a separate environment.

Use Python 3.12, a C++17 compiler available as g++ (or set CXX to its path) and a local Git clone containing [RayGuard 87d7fd9](https://github.com/NicholasWierenga/vesuvius-rayguard/tree/87d7fd9214cfc2f396fa0edd2a9102c53b5ae137). In this package directory, run the following in a fresh environment. Each work path must be new and outside both source trees. The test copies the pinned Git blobs, verifies all seven SHA-256 digests and builds both native libraries in the work path. It does not load a preexisting DLL.

~~~sh
python -m pip install numpy==2.5.5 scipy==1.18.1 tifffile==2026.12.12 imagecodecs==2026.11.11
python -B run.py --rayguard ../.. --work ../../../local-test
~~~

For a real native TIFXYZ grid, run the copy in the work path with its source directory on PYTHONPATH. Here is a PowerShell example with an original Nader winding. The crop coordinates are global, in scale-one pixels. Use the original 0.25 grid for this example.

~~~powershell
Set-Location ../../../local-test
$env:PYTHONPATH = (Resolve-Path ./source).Path
python -B reader_flags.py ../data/w058/tifxyz ./warnings.npy --roi 192 2304 641 641 --order reverse
~~~

The tool uses v1 tiled bicubic correction at half-depth 13.5 with shared, locked edges every 640 cells. The crop sets the correction lattice and available neighbors. To diagnose a pre-existing render, use its **exact** geometry, crop, step and depth order. For a large raster, pass already assembled fields to the Python function below. This avoids reconstructing a second field on a different tile lattice. For an isolated query with a different crop, border decisions can change.

~~~python
from reader_flags import warnings_for_stack, GUARDED17, ORIGINAL17
bits = warnings_for_stack(points_xyz, original_d, guarded_d, valid, reverse=True)
new_warning = (bits & (GUARDED17 | ORIGINAL17)) == GUARDED17
~~~

XYZ arrays are float32 with shape H × W × 3. Both unit direction fields use the same positions and Boolean validity mask. Positive depth follows column derivative cross row derivative. Forward offsets are i−13.5. Reverse offsets are 13.5−i. The 17-plane slice is [6,23), spanning −7.5 to +8.5 forward and −8.5 to +7.5 reversed. All seven Reader-compatible stacks here use reversed RayGuard offsets. There are two different source conventions. The Nader archive stores 24 planes in the opposite order to Reader input. In ordinary forward RayGuard coordinates the published layer 06 is at −5.5. That position becomes index 19 in the reversed 28-plane input. The five official non-HF surface volumes already store the desired Reader direction. See [the reference conventions](https://github.com/inksweep/inkbench/blob/b391e2f94dc5564f9c7abe939f6f4030c15652ac/docs/benchmarks.md#predictions).

| Bit value | What to check |
|---:|---|
| 1 | Invalid ray |
| 2 | Valid ray without an incident triangle |
| 4, 8 | Original, then guarded orientation warning within 28 planes |
| 16, 32 | Original, then guarded orientation warning within Reader's 17 planes |

Flags describe incident triangles in continuous local geometry. They do not test distant intersections, correct-sheet identity, voxel support, finite-precision endpoint differences, or ink. The tool leaves all samples intact. Use it as a geometric inspection aid. The supplied paired study never filters a prediction based on these flags.

## Full paired experiment

The following commands use an NVIDIA GPU. The study ran on an RTX 5080 Laptop GPU with CUDA 12.8, PyTorch 2.9.1 and four mirrors at batch four. The reference environment used Windows, Python 3.12 and g++ 16.1. Keep about 50 GiB free for the new private work directory in addition to the environment and checkpoint. A fresh run requests approximately 11.5 GB of native CT plus metadata, annotations, meshes and about 66 MB of signed-order controls. No CT is uploaded. Only use data for which you have authorization and follow the terms in [NOTICE.md](NOTICE.md).

Download [Reader v3](https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth) separately. The script requires SHA-256 ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a and uses the restricted PyTorch weights-only loader. Run from this source directory in a fresh environment.

~~~sh
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -B run.py --rayguard ../.. --work ../../../private-study --weights ../../../reader-v3.pth --full --fetch
~~~

The runner restores and verifies all seven meshes and label sets, recomputes coverage and checks the complete CT ledger, compiles the corrected native code, checks signed order, and tests 35 original and 25 corrected full-panel runs with up to four tiles per batch. The restricted 17 planes come from each 28-layer stack. The five corrected cases reverse the full stack before slicing and have distinct receipts. Equal-winding PHerc1447 is computed only once. Source-controlled postprocessing can be rerun from the work directory. A failed run retains its working files for inspection.

- `tables/` has full-precision rates, contrasts, warning transitions and neighborhood changes. Blank rank entries indicate an undefined endpoint or inadequate interval support. `reader_order` identifies physically matched runs.
- `reports/primary.json` is the primary analysis. Per-grid reports contain disaggregated 2,000-draw block diagnostics, valid counts and reasons for suppressed intervals. `reports/recall.json` checks attained recall and interpolated sensitivity. `reports_polarity/` contains the corrected five secondary cases.
- `maps*/reports/` has batch schedules, input and output digests and resource measurements. `geom/*/geometry.json`, `audit/sparse*.json` and `numerics/*_conformance.json` contain geometry, sparse coverage and sampled-voxel checks.
- See [statistics](stats/README.md) for pairing and uncertainty. The full pipeline never displays text or interprets a glyph. Small float differences can occur with other CUDA libraries or architectures. Exact input-byte failures should be investigated before comparing results.
