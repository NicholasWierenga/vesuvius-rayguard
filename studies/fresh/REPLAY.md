# Reproduction record

A second workspace regenerated the panel on 26 December 2026 UTC. The
repeat used the same single Windows CPU environment and a read-only copy
of the original verified inputs. Its purpose was to check relocation and
determinism. It is not another holdout. The implementation and its checks
were developed with AI. No independent human review is implied.

| Check | Outcome |
|---|---|
| Seeded selection, CT objects and sparse contacts | Matched the three [registered digests](study/reference.json) |
| All 14 CT window summaries | Exact canonical JSON match |
| Aggregate CT summary | `8bc4d1560ea1cc40c2ef2925005ed90df9c0420ef04e9e7c590293547645fabb` |
| Ordered paired checks | 728 reproduced |
| Whole-profile measurement CSV | `6a9126edeb7f470927b101da9101bc0c1fe00d2bec59a1861f9b27cf81e8a516` |
| Rounded geometry CSV, 224 fields | `bdc350454c50b55ce49a8cdf3807d2776a5698484ab965c695b82a6948816637` |
| Compact rounded geometry summary | `19595d4ac3862b143596d0ffa2c415d2a3204aaec1810af7bb24bb31d4e60602` |
| Combined results | All 28 method/group rows agreed |
| W01 row export and W13 adverse example | Original packer matched all selected positions and intensities |
| Geometry-only W03 and W06 | Both exports stopped as expected |

## Comparable CPU timing

The first run and the repeat use the identical frozen in-memory service.
The clock begins before surface rasterization and ends after CT quantization.
Each arm uses one shared resident sampler, the same physical CT input for a
window and three measured passes in shuffled order after a warm-up. All
14 arms ran sequentially. Additional checks run only after measurement.
The times below are medians of the ten bend-window medians in milliseconds.

| Method | Original | Repeat |
|---|---:|---:|
| Bicubic | 24.50 | 24.99 |
| Linear | 21.49 | 22.29 |
| Gaussian σ10 | 28.77 | 30.89 |
| Gaussian σ15 | 29.39 | 34.70 |
| Gaussian σ10 with spacing rollback | 246.61 | 266.31 |
| Guard | 72.97 | 81.80 |
| Guard with rounded repair | 97.16 | 94.81 |
| Preserve | 143.38 | 158.25 |
| Preserve with rounded repair | 151.58 | 155.37 |
| Spaced | 59.25 | 63.30 |

The two timing runs agree on the broad tradeoff. Smaller differences,
including the ordering of the two Preserve variants, changed under load.
The 50 ms and 100 ms tiers use total warm service time including sampling,
despite the more general wording in the original protocol. No method was
excluded from the accuracy comparison for missing a deadline. This test
does not compare network performance, disk readers, GUI, native rendering
speed, the later NumPy veto or a complete profile export. The
[synthetic comparison](profiles/WARM-CHECK.md) applies the extra veto to
both spacing methods separately.

## Scope of the data check

The original selection and measured inputs were unchanged. The supplementary
listing validator verified the original six archived XML responses and
their bucket, prefix, completeness and exclusions. A local HTTP simulation
exercised the 154 expected cold requests, including seven absent payloads.
Both cache replays required zero network requests. The final source kit
contains no XML or CT objects. A future change in the public bucket or XML
serialization can prevent exact replay.
