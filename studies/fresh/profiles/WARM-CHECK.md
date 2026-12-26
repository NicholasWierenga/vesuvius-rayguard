# Offline timing and numerical check

This check uses an in-memory synthetic ridge and a patterned 8-bit volume. It calls the frozen Spaced and Gaussian-with-spacing-rollback functions. It adds no solver, never fetches data and does not read a study mesh or CT cache. It prints a local numerical check and timings. The scripted comparison is separate from the locked study.

## Run

Use the study environment and a C++17 compiler. The following commands start in the kit root with a fresh scratch directory outside the kit. The source-only stage verifies the pins and prepares the application without compiling it.

~~~sh
python run.py ../ray-test --sources-only
cd ../ray-test/active
python -m rayguard.build
~~~

Return to the kit root, then run

~~~sh
python profiles/warm_check.py --root ../ray-test/active --veto profiles/validate_gap.py --service ../ray-test/tools/service.py
~~~

A completed study already has a built `active` directory. Reuse that directory instead of preparing the sources again. The supplied Python modules must be trusted local code. The gap validator is a separate, post-freeze diagnostic. It stays outside the pinned treatment tree.

## Reading the output

- Both methods use the same synthetic 96 × 80 ROI, original registered coordinates, 28 half-integer offsets from −13.5 to +13.5, dense CT bounds and single-threaded sampler. No ray is tiled or locked. The synthetic pattern and ridge match the existing offline operator example.
- The script discards one warmup per method and path. Each of three measured rounds shuffles the two method calls. The order of checked and raw calls alternates within the pairs. Each reported time is a median wall time in milliseconds. Separate medians need not add to the median total.
- The raw path includes bicubic rasterization, the low-level solver, analytical interval checks, status construction, sampling and quantization. Geometry includes the raster and solve. The checked path also runs the post-freeze gap veto on the proposed field immediately after the solve, for **both** methods. The veto column measures that call directly. There is no profile packing, file access, downstream decoding or timing of the independent assertions. This local test cannot reproduce the numerical timing values of the real study.
- If the optional service module is given, the script calls its original repeated-run function and compares centers, directions, geometric support, triangle flags, depth limits, status and quantized values byte for byte. That comparison is outside the local timers. The same seven arrays must also agree between the raw and checked paths.
- The script independently checks the original triangle obligations, unit lengths, tilt, both rounded tips, and exact agreement of the quantized stack with the NumPy sampler. It requires a complete dense measurement at every site. It also exercises equality at 0.25 voxel and a negative control with a previously short edge getting shorter. The veto raises an exception on failure and never modifies a ray.
- This check concerns same-layer horizontal and vertical neighbors at the sampled depths. It does not test arbitrary holes in an acquisition, nonlocal collisions, every between-layer crossing, tissue identity, or any reading.

The study's recorded service times exclude the later veto. Keep those numbers and their original thresholds separate. Adding the median veto time to a median study time would not give the median time of a checked service. A new timing claim needs direct paired measurements on the intended inputs.
