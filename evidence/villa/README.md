# Check the axes and layer order before Villa inference

RayGuard writes TIFF layers in depth order. If you convert them to Zarr for [Villa flat inference](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/inference/infer.py#L1145-L1197), check the selected array level and the model’s input depth. These examples apply to Villa revision `54e1f07`.

## Keep the full canvas

Villa treats the first axis as depth when it is the first minimum dimension. Otherwise it takes the last axis. For a depth-first stack, keep both spatial dimensions larger than the depth to avoid ambiguity.

| Stored shape | Villa reads |
|---|---|
| 28 × 16 × 16 | 16 layers, height 28, width 16 |
| 28 × 32 × 32 | 28 layers, height 32, width 32 |
| 28 × 128 × 128 | 28 layers, height 128, width 128 |

The [independent block tests](../../BLOCKS.md) measure RayGuard’s own geometry and support checks. Villa [pads short inputs and tests raw occupancy](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/inference/infer.py#L550-L614). It does not read `status.tif`. Padding cannot restore missing neighbors. Even with the right axes, a 128 × 128 interior output at stride 64 can depend on nine [overlapping patches](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/inference/infer.py#L245-L309) spanning 256 × 256 pixels.

## Match a specific 17-plane window

Count from zero in the original unflipped 28-layer stack. The [Reader study](../../studies/reader/POLARITY.md) reversed all 28 layers before taking `[6:23]`. Villa [crops before reversing](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/inference/infer.py#L187-L243). For a checkpoint expecting 17 planes, these [inference options](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/inference/infer.py#L1604-L1608) select the following positions.

| Input order | Villa options | Original indices |
|---|---|---|
| Unflipped | `--direction reverse` | 22 down to 6 |
| Unflipped | `--layer-start 5 --layer-end 22 --direction reverse` | 21 down to 5 |
| All 28 layers already reversed | `--direction forward` | 21 down to 5 |

The last two rows reproduce the study’s layer order. The end index is exclusive. At unit spacing the first row differs by one CT voxel along each ray. Verify polarity independently for your surface and model. These indices cannot identify which side faces the ink.

From the RayGuard repository root, check the examples offline with Python and NumPy.

~~~sh
python -B evidence/villa/check_layout.py
~~~

The check uses synthetic indices only. It runs no model and reads no scans.
