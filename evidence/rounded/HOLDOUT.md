# Rounded query checks on the second holdout

This follow-up uses the **existing 20 bends and five separate controls** from the [locked holdout](../holdout/README.md). The rounded-coordinate test was added after that study opened. No solver, window or evaluation depth was changed. Each method contributes 124,820 bend cells, 499,280 oriented triangles and 3,584,000 supported samples. The [full method](README.md) explains why the analytical and rounded tests can disagree.

| Full-range or endpoint measure | Bicubic | Guard | Preserve |
|---|---:|---:|---:|
| Analytical affected cells | 13,100 | 5,960 | 4,131 |
| Newly failing analytical triangles vs bicubic | 0 | 0 | 0 |
| Rounded low-tip affected cells | 6,141 | 3,558 | 2,647 |
| Rounded high-tip affected cells | 6,859 | 2,416 | 1,513 |
| Rounded tip union, affected cells | 12,921 | 5,897 | 4,084 |
| New tip-union cells vs rounded bicubic tips | 0 | 110 | 116 |
| Rounded full-range affected cells | 13,100 | 5,961 | 4,150 |
| Rounded full-range affected triangles | 50,693 | 23,002 | 14,380 |
| Newly failing full-range triangles vs rounded bicubic | 0 | 0 | 12 |
| Newly affected full-range cells vs rounded bicubic | 0 | 0 | 11 |
| Analytical-clear cells affected in the same method after rounding | 2 | 1 | 19 |
| Triangles detected only between rounded layers | 1 | 3 | 4 |

Tips alone miss some failures. A triangle can become nonpositive at a tip while already failing in the interior under bicubic. This is why Guard can have 110 new tip-union cells yet zero newly affected full-range cells. Even the unchanged bicubic totals conceal two newly affected and two no-longer-affected cells after rounding.

| Per-sample measure | Bicubic | Guard | Preserve |
|---|---:|---:|---:|
| Analytical warning positions | 87,187 | 45,041 | 45,378 |
| Rounded-path warning positions | 87,192 | 45,035 | 45,422 |
| Recorded positive, rounded warning | 14 | 8 | 47 |
| Recorded warning, rounded positive | 9 | 14 | 3 |
| Positive positions gained vs rounded bicubic | 0 | 43,267 | 41,801 |
| Positive positions lost vs rounded bicubic | 0 | 1,110 | 31 |

**Preserve's interval guarantee applies to the analytical model.** Two PHerc. 1447 windows account for all 11 newly affected rounded cells. At the 75th percentile there were five such cells, five new triangles and 10 positive positions lost. At the maximum bend there were six such cells, seven new triangles and 21 positive positions lost. Guard had one analytical-clear corrected cell affected after rounding at the 75th percentile. It was already affected in rounded bicubic. The separate PHerc. 841 [counterexample](README.md) shows why the zero-new result for Guard here cannot be generalized.

All five controls were clear in both tests for all three fields. The exact one-sided tip bitmaps matched the Python endpoint diagnostic throughout. The default guard field was regenerated with both the original 9cfd93d build and the revised build. The directions were identical to the retained exports. The preserve column checks the stored preserve directions directly. Native intensity parity is a separate [operator replay](../holdout/OPERATOR.md).

## Reproduce

Prepare the [holdout input cache](../holdout/README.md) and follow the [operator instructions](../holdout/OPERATOR.md) with retained exports. Set `RAYS_NATIVE_DIR` for the operator replay as described there. Then run the rounded checks on the saved outputs. These two commands require only pre-existing local inputs and built packages. The optional `--original` argument requires the separately built, trusted reference checkout described in the [core replay](README.md).

~~~sh
python -m evidence.holdout.operator_replay ../rayguard-evaluation/inputs ../operator-check --keep-exports
python -m evidence.rounded.verify --operator ../operator-check --preserve --original ../rayguard-v1 --out ../rounded-holdout
~~~

The [bicubic and guard table](actual.csv) and [preserve table](preserve.csv) contain per-window counts. Rows ending in `-control` are separate controls. The `new_side_triangles` column counts newly failing triangle and outer-side combinations. The `new_tip_triangles` column first unions both tips for each method. The `rounded_span_new_triangles` column first unions all intervals. The `all_step_sides` column includes both one-sided endpoint checks for each of 27 steps on every oriented triangle. A site can therefore contribute multiple times there. The two `recorded_*` disagreement columns use the per-ray center-to-sample path convention described in the core replay.

The [holdout source manifest and credits](../holdout/README.md#inputs-and-credit) apply. The released products are code and aggregate numerical results.
