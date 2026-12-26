# Third-study data and sparse inputs

The frozen cohort records four selected TIFXYZ surfaces and one unsuccessful selection attempt. All five sets of mesh inputs are required to verify the original selection, even when the optional geometry search is skipped. The scanned papyri are credited to Giorgio Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, Vesuvius Challenge. The study used 2025 ESRF Grenoble reconstructions and access was anonymous on 26 December 2026 UTC. See the [public collection](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/), [organizer citation guidance](https://scrollprize.org/data#how-to-cite), [bucket license](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt) and [CC BY-NC 4.0 terms](https://creativecommons.org/licenses/by-nc/4.0/). Keep these terms and credits with locally generated CT extracts and derived images. Code has a separate license.

| Papyrus and surface | Segment | Level-zero reconstruction | Role |
|---|---|---|---|
| PHerc. 139, winding 057 | 20260127000000 | 20250728140407 | Selected |
| PHerc. 1447, winding 062 | 20260928183145 | 20250521151220 | Selected |
| PHerc. 814 | 20251001060526 | 20250804134230 | No eligible bend group |
| PHerc. 9B | 20250919135433 | 20250521125136 | Selected |
| PHerc. 139, winding 023 | 20260311000000 | 20250728140407 | Reserve selected |

The two PHerc. 139 windings share a scan. The four selected meshes represent three scans. The locked cohort manifest gives the exact public object paths.

A clean transfer expects 20 mesh files, four distinct Zarr headers, 117 stored CT chunks, seven absent-object responses and six distinct XML listings. These are 154 requests before retries. Mesh files and stored CT chunks alone total 255,127,335 bytes. The repeated listing for two neighboring absent chunks is served once from cache. An existing cache must include the six listing files under metadata as well as the measured inputs. A full replay uses a separate working directory.

The seven absent keys are historical exclusions. Their zero-filled digest in the object catalog is a sentinel. No all-zero chunks should be created at these paths. Two PHerc. 9B bends intersect absent chunks and contribute to geometry only. The CT comparison retains ten bends and four controls. A staging check verifies the exact historical listings and their bucket, prefix, completeness and observed keys. If a listing or upstream object changes, do not silently replace the evidence or choose a different crop.
