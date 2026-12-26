# Which fresh-study results reproduce in RayGuard?

**The default Guard recovered 564 more CT targets than bicubic across ten bends.** It improved eight windows and lost ground on two. Restricting recovery to complete packed profiles increased the total gain to 7,343 targets, with one loss. The optional rounded repair protected additional triangles but left the primary recovery count unchanged for both Guard and Preserve.

## Results from the six renderer settings

Each bend supplied the same 24³ physical target cube for all methods, giving 138,240 targets. The primary count uses supported status-3 samples within one voxel, inverse squared distance weighting and a tolerance of five 8-bit CT levels. Missing predictions fail. The packed count uses only profiles accepted at the standard 0.25-voxel minimum gap. Gains and losses count profile indices relative to bicubic.

| Renderer options | Primary targets recovered | Packed profiles gained / lost | Targets recovered from packed profiles |
|---|---:|---:|---:|
| `--mode bicubic` | 102,753 | 0 / 0 | 87,122 |
| `--mode linear` | 102,578 | 10,245 / 1,722 | 98,323 |
| Guard (default) | 103,317 | 6,285 / 287 | 94,465 |
| `--rounded-gate` | 103,317 | 6,285 / 287 | 94,465 |
| `--mode preserve` | 103,348 | 6,169 / 334 | 94,599 |
| `--mode preserve --rounded-gate` | 103,348 | 6,179 / 314 | 94,603 |

Linear changed some centers by up to 3.80 voxels. The other settings kept bicubic centers. Capped Gaussian smoothing at σ10, a study comparator, recovered 103,326 primary targets. The experimental Spaced solver retained all 147,702 original profiles and added 6,001. **No Guard or Preserve setting retained every accepted index.** The study’s resident sampler timings exclude file I/O, packing and decoding and do not measure CLI speed.

## Rounded geometry

Across **12 bends**, the study’s independent path audit found one newly failing full-span triangle under Guard and 20 under Preserve. Both counts fell to zero with repair. Guard changed one proposed ray in W13. Preserve changed 19 across W02, W13 and W16. With repair, Preserve lost zero previously positive rounded depth positions, while Guard lost 4,545. Preserve still had 15,063 neighbor gap violations. A full-span test does not certify spacing or sheet identity.

## Reproduce one adverse case

W13 is PHerc. 139, winding 057. Run from the RayGuard checkout after preparing the study’s verified `../fresh-work/inputs` cache. The pinned chunks cover this window only within the specified crop. Choose new output names for each run.

```sh
python -m rayguard.build
python -m rayguard.rounded_gate
python -m rayguard ../fresh-work/inputs/PHerc0139/segments/20260127000000-w057_2026012713/mesh/20260127000000-on-20250728140407-9.362um.tifxyz ../fresh-work/inputs/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0 ../w13 --roi 5998 7162 128 128 --mode preserve --rounded-gate
python -m rayguard.profiles ../w13 ../w13.npz
python -m rayguard.backproject ../w13 ../w13-ct --box 4261 2299 7980 24 24 24 --method idw
```

Expect nine repaired rays, 11,884 packed profiles and 13,733 covered targets. Of these, 11,121 were within five CT levels. Omitting both mode options selects Guard, with 11,698 packed profiles and 11,101 primary successes, 16 fewer than bicubic. Guard also lost 131 packed-only successes here. The study scored packed-only recovery separately. The command above uses all positive samples.

## Scope of the check

The six settings reproduced the frozen positions and directions exactly for all 16 windows, including four clean controls. Seven absent chunks kept W03 and W06 out of CT scoring. All 84 measured exports matched the reference layer bytes, status values, packed masks and both recovery counts. This check used the same inputs on Windows, untiled 128 × 128 regions, unlocked borders and 28 unit-spaced offsets from −13.5 to +13.5. It tests implementation agreement on four selected meshes from three scans. It provides no human assessment of text or evidence about the frequency of bends.

This directory contains the extracted study. For provenance, the original packaging archive (separate from this checkout) had SHA-256 `d7c2b413db9a92fbc4cb0c4f9e3fb056f1f9099033e80544cac62841ed2de02e`. The replay used the final `study/lock/treatments.json` (`9c853450…`), following the documented dispatch fix. The package’s `reference/ct.csv` and `reference/geometry.csv` give the complete comparison. The public build tested here includes Preserve and rounded repair. Historical commit `87d7fd9` predates both.
