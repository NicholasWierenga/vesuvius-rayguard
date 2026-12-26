"""Check the Villa flat-inference examples using synthetic layer and patch indices."""

import numpy as np


def inferred_zyx(shape):
    """Express Villa's assumed axes in depth, row, column order."""
    first, middle, last = shape
    return shape if first == min(shape) else (last, first, middle)


def main():
    for side, expected in [(16, (16, 28, 16)), (32, (28, 32, 32)), (128, (28, 128, 128))]:
        shape = (28, side, side)
        observed = inferred_zyx(shape)
        np.testing.assert_equal(observed, expected)
        print("Stored", shape, "reads as ZYX", observed)

    # Which 128-square tiles on a 512-square canvas touch [128, 256) on each axis?
    starts = np.arange(0, 512 - 128 + 1, 64)
    parents = starts[(starts < 256) & (starts + 128 > 128)]
    np.testing.assert_array_equal(parents, [64, 128, 192])
    span = int(parents[-1] + 128 - parents[0])
    np.testing.assert_equal((parents.size ** 2, span), (9, 256))

    layers = np.arange(28)
    start = len(layers) // 2 - 17 // 2
    reverse_after_crop = layers[start:start + 17][::-1]
    reverse_before_crop = layers[::-1][start:start + 17]
    explicit_window = layers[5:22][::-1]
    np.testing.assert_array_equal(reverse_after_crop, np.arange(22, 5, -1))
    np.testing.assert_array_equal(reverse_before_crop, np.arange(21, 4, -1))
    np.testing.assert_array_equal(explicit_window, reverse_before_crop)
    np.testing.assert_array_equal(reverse_after_crop - explicit_window, np.ones(17, int))
    print("Crop then reverse", reverse_after_crop.tolist())
    print("Reader order and explicit Villa window", explicit_window.tolist())


if __name__ == "__main__":
    main()
