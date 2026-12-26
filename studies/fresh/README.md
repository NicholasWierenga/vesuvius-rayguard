# RayGuard registered depth stacks on unseen bends

**The practical gain was retaining existing profile indices.** The experimental
Spaced solver kept every previously accepted profile and added 6,001 across
ten bends with verified CT. It recovered 113 fewer target voxels than simple
Gaussian smoothing at σ10 and took about twice as long. Linear produced
the best reconstruction from packed profiles but moved centers and lost
1,722 previously accepted rows. The results do not establish a general
CPU or CT advantage for Spaced. [Read the full comparison](RESULTS.md), [the repeat run](REPLAY.md)
and [the matched methods and timing boundaries](provenance/README.md).

The study covers 14 arms, four previously unused meshes from three scans,
12 bends and four clean controls. Missing chunks made two bends eligible
only for geometry. The 10 remaining bends supply 138,240 fixed CT targets.
The comparison used one CPU thread and a common resident sampler. It
excludes file access, profile packing and decoding. It is separate from
any shipped application's throughput. All study code and computational
reviews were developed by AI agents. There was no human assessment of
features in these scans.

## Run the full replay

Run from `studies/fresh`. Choose paths outside the repository so inputs and local results stay private. The study contains its own frozen source snapshots, separate from the main renderer.

Use Python 3.12, a GNU C++17 compiler named g++ with signed 128-bit integer
support and a fresh work directory outside this package. The reference
environment was 64-bit Windows with MinGW-w64. Reserve about 2 GB of
scratch space. No GPU, previous checkout, credentials or paid service is
needed. Only the study inputs require a separate source.

```sh
python -m pip install -r study/requirements.txt
python run.py ../../../fresh-work --download
```

The explicit download option requests objects from the public Vesuvius
Challenge S3 bucket. The measured mesh and CT payloads total approximately
255 MB. No upload occurs. See [input credits and terms](study/DATA.md)
and the [sparse-input record](study/SOURCE_NOTE.md) before use. A changed
source or listing can prevent exact historical replay. Do not fill a
missing chunk, rename an unrelated listing or select another crop.

With a complete cache, run offline instead. This is the tested path.
A cache includes the six historical S3 listings under `metadata`.

```sh
python run.py ../../../offline --cache ../../../fresh-work/inputs --workers 3
```

The worker option parallelizes only the three independent checks after
measurement. The default is one. To check an existing completed first
run again, use `python run.py ../../../fresh-work --verify-only --output second`.
For a source check without CT, compilation or network requests, run
`python run.py ../../../sources --sources-only`. The [synthetic CPU check](profiles/WARM-CHECK.md)
then tests the two constrained solvers on a generated bend.

## Inspect what survived

The first complete replay writes the following to the chosen work folder.

- `checks/comparison.csv` reconciles all 28 method/group rows with the
  recorded results. It keeps local and original timing columns separate.
- `tables-1` contains the full method, mesh, window, eligibility and
  repetition tables. `checks/geometry/decoded` holds the independent
  [all-layer orientation checks](audit/README.md).
- `checks/intensity/sensitivity.csv` gives 728 ordered paired checks and
  [leave-one-mesh-out results](validation/README.md). `checks/profiles.csv`
  contains the complete-profile recovery scores, including three matched
  profile quotas. `run-1/dictionary.json` maps the original scoring labels.
- `checks/example` contains **actual measured profiles** for the first
  CT-eligible window, W01. The unmodified study packer consumes the
  numbered TIFFs and sidecars in temporary storage. Each output row is
  checked against the original in-memory CT samples, canvas index, XYZ
  center and direction. The same workflow can compare a harder window.

```sh
python export_profiles.py ../../../fresh-work ../spaced-W13 --window W13 --arm spaced
python export_profiles.py ../../../fresh-work ../linear-W13 --window W13 --arm linear
```

Open `profiles.npz` with NumPy to get `intensity` (rows × 28), `canvas_yx`,
`xyz`, `direction`, signed `offsets`, rejection and rounded endpoint masks.
`index.npz` maps between bicubic and the selected field in raster order.
An entry of −1 in `old_to_new` marks a dropped row. In `new_to_old` it marks
a newly available row. A retained index can have different measurements and
direction. Always use the matching geometry. Linear may also change centers.
A positive packed profile does not guarantee tissue identity, nonlocal
separation or absence of every rounded interior crossing.

For W01 Spaced keeps 15,905 indices and adds 479. Linear also supplies all
16,384 rows. For W13 Spaced adds 45 and loses none, yet its packed-profile
decoder recovers three fewer target voxels than bicubic. Linear loses 953
rows there and adds 696. These are examples from the reported evaluation.

## Reproduction limits

The [study driver](study/README.md) restores hash-locked source, regenerates
the seeded selection and verifies six historical listings and seven
absences. It rebuilds both solver libraries. The two rounded arms use
the original pinned C++ code and research wrappers. The [source history](study/SOURCES.md)
and [provenance check](provenance/README.md) distinguish these from later
wrappers. Spaced remains a provisional research method. The [pre-opening
decision record](DECISION.md) is historical and refers to the original
workspace filenames.

The CT digest, every window, the whole-profile scores and the exact
integer geometry audit must match the recorded results. Input data,
operating system, compiler or numerical library differences may cause
an exact check to stop. Keep the generated logs and inspect the difference
before interpreting the results. Wall times are expected to vary. Absolute
timing is machine-specific. The six cached listing checks were tested
locally. Live AWS availability was not rechecked during final packaging.

The [MIT software license](LICENSE) is separate from the source data
license. Credit Giorgio Angelotti et al., *Vesuvius Challenge – CT Scans
of Herculaneum Papyri*, Vesuvius Challenge. Source data and locally derived
scan products are subject to [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Do not distribute the generated workspace as software. This package includes
source, metadata, small numerical tables and checksums only.
