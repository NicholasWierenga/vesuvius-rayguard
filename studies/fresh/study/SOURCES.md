# Frozen source provenance

This is the randomized third study conducted on 26 December 2026 UTC. It is a standalone historical experiment. The active installation and its command-line defaults may change independently. The versioned code, registered data sources, scorer and gates in this directory are sufficient to reconstruct the comparison. All method and evaluation code was developed with AI assistance.

## Source groups

| Runtime path | Snapshot origin | How it is used |
|---|---|---|
| active/rayguard | Third-study candidate tree, locked before any new scores | 24 original package sources, including both spacing treatments, Guard, Preserve and the common fast sampler. The candidate decision manifest SHA-256 was 78eedb68310710a6560c3d17f0b67d59cabc9b01b6463f215f852d79e5c6f921. |
| active/evidence and active/sources.json | Frozen candidate comparison helpers | Gaussian cap, simultaneous and sequential rollback, and required imports. The older source manifests here are import-time dependencies. The random selection uses the new input register in lock/. |
| baseline/rayguard | Corrected second-study code at registration | Seven original selector files plus an empty package initializer. Used only to identify and verify eligible geometry. |
| full-qa/rayguard | Second-study header set frozen with the independent rounded solver | The exact eight original dependencies. The gate compiles against this header set, separately from the candidate library. |
| rounded_solver | Independent 28-layer rounded solver | Original gate.cpp and gate.py in [the registered freeze](frozen/rounded_solver/freeze.json), SHA-256 de4fabc251f406eaaa449f928fc3239b15621016db1ef052046b58c28c77b2bd. Later integrated wrappers have different filenames and hashes. |
| fidelity | Independent registered CT reconstruction | [The scorer and aggregate freeze](frozen/fidelity/freeze.json), SHA-256 c99037ade2d9d727dd096607fb594306d404a80a821d7adeaadf266de0a3c19e. This replay calls score.py and aggregate.py. Separate development and test files named in that record are not required. |
| tools | Original study-specific drivers | Selection, input verification, timing, auditing, anonymized reconstruction and reporting. The historical freeze.py and meta.py are included to preserve the registration hashes. They are not executed during replay. The reporting helper was finalized after the masked run. |

The [registration](lock/registration.json) binds the initial source and method choices. The [final treatment record](lock/treatments.json) pins the implementation. A synthetic smoke test identified a method-name dispatch conflict before the first held-out run. A single branch was fixed to route the named Gaussian rollback solver independently. The preceding [initial record](lock/treatments_initial.json) is retained for comparison. No geometry, CT, correction parameters or outcome definitions changed as part of that fix.

## Rebuilding the original trees

Files under frozen/ are an archival source pool. Fourteen duplicate files share an existing copy after normalizing line endings, as specified by [shared_sources.json](shared_sources.json). The driver restores original CRLF positions from [line_endings.json](line_endings.json) and verifies every registered hash in a fresh external workspace. All C++ libraries are compiled there from source. Do not use the archival tree as an installed package.

The first pass reconstructs all eligible and rejected geometry proposals directly from the five source grids using the registered seeds. It checks the complete selection against SHA-256 2d2c4753930f42059323b0024662647e8b286756472ab0bfceb6dbbfeafb53ad. The source bundle omits explicit crop and voxel coordinate lists. [The reference record](reference.json) retains the original digests for the selection, CT objects and sparse-contact decision. The independent masked CT replay agreed on all eligible numerical records and the aggregate. The expected canonical CT digest is 8bc4d1560ea1cc40c2ef2925005ed90df9c0420ef04e9e7c590293547645fabb.
