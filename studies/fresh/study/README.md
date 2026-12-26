# Randomized 128×128 profile study

This source bundle reproduces the registered third RayGuard evaluation. It includes the frozen selector, both independently developed rounded corrections, the competing direction fields, the common CPU sampler, the independent 24³ CT decoder, and the comparison scripts. It needs no previous checkout, private Python package, account or GPU. Only the [public study inputs](DATA.md) are external.

## Run

From this directory, use Python 3.12 with the [pinned requirements](requirements.txt) and a C++17 g++ compiler that supports signed 128-bit integers. The recorded environment was Windows x64 with MinGW-w64. Use a separate workspace outside this directory. Reserve about 1 GB of disk for the first run and additional space for later runs. The driver limits numerical threads to one.

```sh
python -m pip install -r requirements.txt
python replay_study.py ../trial --download --decode
```

To run without network access, replace --download with --cache pointing to a complete study inputs directory. The cache must include the six public prefix listings used for the sparse-source checks. A cache produced by the first command can serve as the source.

```sh
python replay_study.py ../offline --cache ../trial/inputs --stage-only
python replay_study.py ../offline --decode
```

The first pass always regenerates the seeded selection. It checks the original SHA-256 before starting CT scoring. The --select flag repeats that search in an existing workspace. The --prepare-only flag restores and checks the original sources without compiling them. The --stage-only flag stops after the input and sparse-contact checks. A full run writes anonymous tables by default. The --decode flag requests named tables. It changes labels only.

## Inspect the result

- The first run writes run-1 and tables-1. Repeated runs use increasing numbers. The full anonymous numerical report is run-1/anonymous.json. The driver compares its canonical SHA-256 with [the recorded digest](reference.json). Timing is separate.
- The geometry, CT, timing, paired comparison and eligibility CSV files include both combined and individual-window views. The geometry rows distinguish all 16 selected windows from the 14 with measured CT support. See [the study protocol](lock/protocol.md) and [the independent CT protocol](frozen/fidelity/PROTOCOL.md) for endpoints and budgets.
- Source trees are reconstructed in active, baseline, full-qa, rounded_solver and fidelity. The generated selection is in lock/selection.json. Source grids, CT chunks and listing records go in inputs. Intermediate geometry, CT arrays, stacks and status masks are local products under run-1. Treat those as data subject to [the original license](DATA.md).
- The masked handoff is run-1/handoff.json. Each geometry fixture is in run-1/geometry and each measured CT fixture is in run-1/ct. The arm and window key is run-1/dictionary.json. Independent checking tools can consume those outputs without using method names.

This comparison concerns windows enriched for local geometry failures. It cannot estimate how often such failures occur on an entire scroll. A mesh contributes equal weight in the aggregate CT percentage even when it has fewer eligible windows. Results from different windings of the same scan are correlated. Do not use CPU timing hashes as cross-machine pass criteria. Floating-point and compiler differences may affect pointwise results.

## Source history

[The source register](SOURCES.md) identifies every source group and the recorded hashes. Only the driver, packaging metadata and instructions are new to this relocation. The replay uses the original source bytes, original seeds and original decision rules. Do not execute individual files from frozen directly. Some historically shared files exist only once until the driver reconstructs the separate source trees. The directory includes no compiled library, scan, coordinate array or precomputed list of selected crop locations.
