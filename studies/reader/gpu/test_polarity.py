"""Synthetic layer-order and shared-recipe tests. No torch import."""

import unittest
from types import SimpleNamespace

import numpy as np

import paired_reader
import polarity_reader as pr


class Polarity(unittest.TestCase):
    def test_full_reversal_before_slice(self):
        a = np.broadcast_to(
            np.arange(28, dtype=np.uint8)[:, None, None], (28, 384, 385)
        )

        def fake(net, x, **kw):
            self.assertEqual(
                kw,
                {
                    "size": 384,
                    "batch": 4,
                    "offset": 0,
                    "mirror": True,
                    "views": (0, 1, 2, 3),
                },
            )
            np.testing.assert_array_equal(x[:, 0, 0], np.arange(27, -1, -1))
            self.assertTrue(np.shares_memory(a, x))
            return x[6:23, 0, 0].tolist()

        infer = SimpleNamespace(
            starts=lambda length, size: paired_reader.starts(length), predict=fake
        )
        self.assertEqual(pr.reversed_evaluate(infer, None, a), list(range(21, 4, -1)))
        np.testing.assert_array_equal(a[:, 0, 0], np.arange(28))
        with self.assertRaises(ValueError):
            pr.reversed_evaluate(infer, None, a[6:23])

    def test_receipt(self):
        forward = paired_reader.recipe()
        reverse = pr.reversed_recipe()
        self.assertEqual(reverse.pop("polarity"), "reversed")
        self.assertTrue(reverse.pop("reverse_full_28_before_slice"))
        self.assertEqual(reverse.pop("original_plane_indices"), list(range(21, 4, -1)))
        self.assertEqual(
            reverse.pop("reader_slice_half_open"),
            forward.pop("forward_layers_half_open"),
        )
        self.assertEqual(forward, reverse)


if __name__ == "__main__":
    unittest.main()
