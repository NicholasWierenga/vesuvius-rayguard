# Independent reproduction

The numerical baseline is [87d7fd9](https://github.com/NicholasWierenga/vesuvius-rayguard/tree/87d7fd9214cfc2f396fa0edd2a9102c53b5ae137). The reference checkout for the original holdout must still be 9cfd93d. The default solver is `guard`. Use `--mode preserve` only when you want the additional per-ray *analytical* constraint. Validation is CPU-only. Both modes preserve the nominal bicubic centers. The finite-precision address check below is separate from the model check.

## Fast numerical gate

Use a clean checkout with Python 3.12, g++ and a new virtual environment. Use a full clone if you intend to compare the historical commit as well. Always rebuild after changing revisions. The test collection includes the exact-contact, mask and reversed-normal cases. All commands are run from the repository root.

```sh
python -m pip install -r requirements.txt
python -m rayguard.build
python -m rayguard.rounded_gate
python -m pytest -q tests/test_contacts.py tests/test_operator.py
python -m pytest -q
```

The first test command checks eleven numerical and operator cases. Eight failed on [9cfd93d](https://github.com/NicholasWierenga/vesuvius-rayguard/tree/9cfd93d), including a 10.100667° tilt on a reversed span. The revised Windows and Ubuntu WSL2 builds on the same host passed eleven. The remaining commands below involve public [noncommercial CT data](DATA.md). Keep image outputs and partial caches outside the checkout. Use new result directories.

## A real counterexample

Keep this first run ungated to reproduce the baseline exception. See [rounded trajectory repair](ROUNDED-REPAIR.md) for the optional comparison, its separate build and coverage limits.

```sh
python -m evidence.demo ../ray-cache ../trial841 --sample 0841 --roi 600 1760 80 80
python -m evidence.check_demo ../trial841
python -m evidence.rounded.verify --demo ../trial841 --out ../rounded841
python -m rayguard.profiles ../trial841/guard ../profiles841.npz
```

The demo verifier checks stored arrays and status consistency. The optional native library provides a separate sample calculation. The guard result should have 1,325 affected model cells versus 1,904 for bicubic. The rounded full-span count is 1,327. Two nearly collapsed triangles at the negative end reverse at the actual sampled positions. The [integer verifier](evidence/rounded/README.md) compiles an additional checker using GNU C++17 with 128-bit integers. The profile export excludes incomplete vectors, local gaps under 0.25 voxel and nonpositive rounded endpoints. It is an explicit subset, with exclusion flags. The base stack retains all requested layers.

## First study

See [REPRODUCE.md](REPRODUCE.md) for all 31 original crops, fully sampled geometry on four test meshes, non-learning controls, native library comparisons and packaged tables. The original whole-mesh test assesses local analytic failures, not every finite-precision sample. The source-image checks use the upstream CPU implementation with serial scheduling and an in-memory volume adapter.

## Five new meshes and a physical CT task

The new study uses [frozen meshes and 25 windows](evidence/holdout/README.md). Inputs total about 285 MB. Run from a checkout containing the reference commit. Replace the first two commands with the path to an existing clean reference tree if working from a source archive. Keep the entire replay workspace so its integrity index is available on repeat runs.

```sh
git clone --local --no-hardlinks . ../rayguard-v1
git -C ../rayguard-v1 switch --detach 9cfd93d
python evidence/holdout/replay_study.py ../rayguard-v1 . ../rayguard-evaluation --download
```

Check the replay log for **25 matching records and six matching tables**. Numerical differences are reported for inspection, including across compilers. Add `--select` for a new geometry-only selection pass using the same pinned criteria.

Build the [optional native CPU comparison](evidence/native/README.md) and set `RAYS_NATIVE_DIR`. Use the same shell to run the four-mode operator replay. It needs both the installed kernel in this project and the separately compiled upstream comparison library.

```sh
python -m evidence.holdout.operator_replay ../rayguard-evaluation/inputs ../operator-check --keep-exports
python -m evidence.holdout.spacing ../operator-check ../spacing.csv
python -m evidence.profile_export ../operator-check ../packed-profiles.csv
python -m evidence.rounded.verify --operator ../operator-check --preserve --out ../rounded-new
python -m evidence.boxes.physical_boxes ../rayguard-evaluation/inputs ../operator-check ../box-check
python -m evidence.boxes.summarize_boxes ../box-check
python -m evidence.boxes.verify ../operator-check ../box-check
python -m evidence.boxes.gaussian_controls ../rayguard-evaluation/inputs ../operator-check ../gaussian-check
```

- [Operator replay](evidence/holdout/OPERATOR.md) compares 100 saved stacks and 17,920,000 intensities. The native sampler consumes prepared rays for the two corrected arms.
- [Spacing](SPACING.md), [complete vectors](PROFILES.md) and [rounded layer steps](evidence/rounded/HOLDOUT.md) test different consequences of changing sampling direction. Some geometry gains disappear under stricter checks.
- [CT box recovery](evidence/boxes/README.md) tests an actual downstream operation. It scores all requested source voxels, counting an uncovered position as a miss. The tolerance was chosen for this follow-up after the original holdout had been opened. It does not establish readability.

For additional checks, see the [matched residual-bend comparison](evidence/fidelity/README.md), [streamed memory experiment](STREAMING.md) and [cross-platform verification](REPRODUCE.md#linux-and-windows-checks). No ink annotations, external models or GPU are required.
