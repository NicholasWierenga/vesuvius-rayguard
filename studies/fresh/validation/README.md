# Verify registered CT recovery after relocation

Run this command from the source-only study checkout after preparing a
replay workspace. Use the same Python environment as the study. The
verifier needs NumPy and SciPy. It makes no network requests.

```sh
python validation/verify.py WORK/fidelity WORK/run-1 NEW_OUTPUT
```

Replace `WORK` with the replay workspace and use the corresponding
`run-N` directory if there was more than one run. The first argument
contains the bundled frozen `score.py` and `aggregate.py`. The second
contains `handoff.json` and the anonymous `ct/W##.npz` files. The third
must be a new output directory. The verifier reads no prior results or
method dictionary. It does not modify the replay or its inputs.

## Checks and outputs

1. [The verifier](verify.py) checks the frozen source files after normalizing
   CRLF to LF. It then checks the anonymous panel description against
   [the original confirmation hashes](reference.json). W03 and W06 are
   geometry-only. Missing CT chunks intersected samples on those windows.
2. It recomputes each of the 14 complete CT windows from the supplied
   arrays. Each record must reproduce its original SHA-256, including
   positive-only, matched, and warning-inclusive results for every arm.
   JSON uses sorted keys, compact separators, finite numbers and one
   trailing LF. The canonical aggregate SHA-256 is
   `8bc4d1560ea1cc40c2ef2925005ed90df9c0420ef04e9e7c590293547645fabb`.
3. The verifier recounts eligible sites and matching quotas from each
   status array. It independently derives the signed changes, wins,
   losses, ties and nearest-only changes from window counts. For matched
   results it sums integer counts over three seeds before testing for
   ties. It compares these calculations with the frozen aggregate. The
   728 ordered comparisons cover 14 methods, 13 comparators, two sampling
   rules and two window groups. They share observations.
4. A successful run writes `verification.json` and `sensitivity.csv`.
   The CSV uses anonymous arm IDs. Positive `pp` means a higher recovery
   rate for the first arm. `delta` is the net change in successful voxel
   counts, averaged over seeds when matched. The percentage-point result
   gives each mesh equal weight after averaging its eligible windows.
   The count total weights every target equally. These can differ when
   meshes contribute unequal numbers of windows.

A digest mismatch stops this exact replay. Check input and source versions
as well as library and floating-point differences. This test reuses the
frozen decoder and independently checks its inputs and paired reductions.
Agreement establishes numerical repeatability for these fixtures. The
sidecar and native-renderer audits address the original observations.

## Leave-one-mesh-out sensitivity

For each column `omit_S*_pp`, remove that mesh and average the other three
mesh effects without changing targets, quotas or methods. The ranges
below span the four resulting estimates on ten bends. They are descriptive
sensitivity checks. They do not supply population confidence bounds.
S1 and S5 are different meshes on PHerc. 139. S2 is on 1447. S4 is on
9B and contributes one complete bend, compared with three for each other
mesh. Removing S4 therefore removes just one bend but a quarter of the
weight. There were also four separate control windows.

Each bend contributes a fixed 24³ cube. A successful voxel has a
positive-status estimate within five 8-bit CT levels of its measured
value. Missing estimates are unsuccessful. The matched check uses the
same number of positive samples from each method at each depth.

| First arm minus comparator | Full change, pp | Omit one mesh, pp | Matched, omit one mesh, pp |
|---|---:|---:|---:|
| Preserve A11 − bicubic A01 | +0.544 | +0.354 to +0.688 | +0.337 to +0.674 |
| Preserve A11 − Guard A03 | +0.038 | +0.012 to +0.059 | +0.011 to +0.057 |
| Preserve A11 − Gaussian σ10 A10 | +0.035 | +0.003 to +0.081 | +0.001 to +0.073 |
| Guard A03 − Gaussian σ10 A10 | −0.003 | −0.043 to +0.031 | −0.043 to +0.029 |
| Spaced A14 − bicubic A01 | +0.357 | +0.282 to +0.435 | +0.289 to +0.440 |
| Spaced A14 − Guard A03 | −0.149 | −0.225 to −0.026 | −0.219 to −0.008 |

Preserve gained 595 successful voxel estimates over bicubic out of 138,240
requests. Its difference from Gaussian σ10 was only 22. Gaussian won five
bends, tied one and lost four against Preserve. With nearest-only copying
Gaussian recovered 147 more voxels than Preserve. On controls, bicubic,
Guard, Preserve and Spaced tied. The small differences among leading methods
depend on the decoder and the panel. This task does not measure reading
quality or establish which papyrus layer supplied an intensity.
