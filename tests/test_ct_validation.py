"""Independent synthetic tests. No CT image, network or optimizer required."""
import json
import unittest

import numpy as np
from scipy.spatial.distance import cdist

from evidence.ct_validation import evaluate


def plane():
    z, y, x = np.indices((16, 18, 20))
    ct = (100*z + 10*y + x).astype(np.uint16)
    p = np.stack((x[7, 4:13, 5:15], y[7, 4:13, 5:15], z[7, 4:13, 5:15]),
                 axis=-1).astype(float)
    d = np.zeros_like(p)
    d[..., 2] = 1
    return ct, p, d, np.arange(-2., 3.)


class TestValidation(unittest.TestCase):
    def test_lattice_identity_and_budget(self):
        ct, p, d, t = plane()
        r = evaluate(ct, p, t, {"A": (p, d)})
        json.dumps(r, allow_nan=False)
        self.assertEqual(r["n_targets"], 5*6*5)
        self.assertEqual(r["n_samples"], 9*10*5)
        e = r["methods"]["A"]
        self.assertEqual([e[k]["n"] for k in ("inner","middle","outer")], [30, 60, 60])
        self.assertEqual(e["all"]["target_bins_hit"], r["n_targets"])
        for k in ("mae", "bias", "rmse", "variation_mae", "nearest_mae",
                  "p95_distance", "mean_distance", "fraction_farther_than_one",
                  "extra_hits"):
            self.assertEqual(e["all"][k], 0)
        self.assertIsNone(e["sampling_mae"])

    def test_axes_and_use_of_actual_export(self):
        ct, p, d, _ = plane()
        t = np.arange(-1.5, 2)
        shifted = p + [0.25, 0, 0]
        exact = (shifted @ np.array([1, 10, 100]))[None] + 100*t[:, None, None]
        methods = {"independent": (shifted, d), "raw": (shifted, d, exact),
                   "biased": (shifted, d, exact + 100)}
        r = evaluate(ct, p, t, methods)
        e = r["methods"]
        self.assertEqual(e["raw"]["sampling_max_error"], 0)
        self.assertEqual(e["raw"]["center_shift_max"], .25)
        self.assertEqual(e["raw"]["all"], e["independent"]["all"])
        self.assertEqual(e["biased"]["sampling_mae"], 100)
        self.assertAlmostEqual(e["biased"]["all"]["bias"] - e["raw"]["all"]["bias"], 100)
        # Rounding up on half ties gives 3 represented z bins in the target.
        self.assertEqual(e["raw"]["all"]["target_bins_hit"], 3*5*6)

    def test_nonuniform_targets_and_decoder_against_exhaustive_oracle(self):
        ct, p, _, t = plane()
        rng = np.random.default_rng(57)
        p += rng.uniform(-.3, .3, size=p.shape)
        d = rng.normal(size=p.shape)
        d[..., 2] += 5
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        core = np.zeros(p.shape[:2], bool)
        core[2:6, 3:7] = True
        core[4, 4] = False
        r = evaluate(ct, p, t, {"X": (p, d)}, core=core)
        e = r["methods"]["X"]["all"]
        q = np.indices(ct.shape).reshape(3, -1).T[:, ::-1]
        dist = cdist(q, p.reshape(-1, 3))
        selected = (dist.min(1) <= 2) & core.ravel()[dist.argmin(1)]
        q = q[selected]
        self.assertEqual(e["n"], len(q))
        truth = ct.ravel()[selected].astype(float)
        xyz = (p + t[:, None, None, None] * d).reshape(-1, 3)
        values = xyz @ [1., 10., 100.]
        dist = cdist(q, xyz)
        index = dist.argsort(axis=1)[:, :8]
        w = np.take_along_axis(dist, index, axis=1)**-2
        expected = (w * values[index]).sum(1) / w.sum(1) - truth
        self.assertAlmostEqual(e["mae"], np.abs(expected).mean())
        self.assertAlmostEqual(e["rmse"], np.sqrt((expected**2).mean()))
        self.assertAlmostEqual(e["variation_mae"], e["mae"])
        self.assertAlmostEqual(e["nearest_mae"], np.abs(values[index[:, 0]] - truth).mean())
        self.assertAlmostEqual(e["mean_distance"], dist.min(1).mean())
        hits = (cdist(q, np.floor(xyz + .5)) == 0).sum(1)
        self.assertEqual(e["target_bins_hit"], np.count_nonzero(hits))
        self.assertEqual(e["extra_hits"], np.maximum(hits-1, 0).sum())

    def test_collision_and_new_holes_are_visible(self):
        ct, p, d, t = plane()
        folded = d.copy()
        folded[:, ::2, 0], folded[:, 1::2, 0] = .5, -.5
        folded[..., 2] = np.sqrt(.75)
        e = evaluate(ct, p, t, {"flat": (p, d), "folded": (p, folded)})["methods"]
        a, b = e["flat"]["all"], e["folded"]["all"]
        self.assertEqual(a["n"], b["n"])
        self.assertGreater(b["extra_hits"], 0)
        self.assertLess(b["target_bins_hit"], a["target_bins_hit"])
        self.assertGreater(b["mean_distance"], a["mean_distance"])
        self.assertGreater(b["mae"], a["mae"])

    def test_constant_field_and_guard_tie_exclusion(self):
        ct, p, d, t = plane()
        ct.fill(0)
        core = np.zeros(p.shape[:2], bool)
        core[2, 2:4] = True
        # The duplicated first core center is also in the guard.
        p[2, 1] = p[2, 2]
        result = evaluate(ct, p, t, {"A": (p, d)}, core)
        self.assertEqual(result["n_targets"], 5)
        self.assertIsNone(result["methods"]["A"]["all"]["variation_mae"])
        json.dumps(result, allow_nan=False)

    def test_malformed_and_clipped_inputs_rejected(self):
        ct, p, d, t = plane()
        nan = p.copy()
        nan[0, 0] = np.nan
        for spec in [(p, d*.9), (nan, d), (p, d, np.zeros((9, 10, 5))),
                     (p, d, np.full((5, 9, 10), np.nan)), (p+[0,0,7], d)]:
            with self.assertRaises(ValueError):
                evaluate(ct, p, t, {"A": spec})
        with self.assertRaisesRegex(ValueError, "halo"):
            evaluate(ct[:10], p, t, {"A": (p, d)})
        with self.assertRaisesRegex(ValueError, "offsets"):
            evaluate(ct, p, t*.8, {"A": (p, d)})
        with self.assertRaisesRegex(ValueError, "core"):
            evaluate(ct, p, t, {"A": (p, d)}, core=np.zeros(p.shape[:2], bool))


if __name__ == "__main__":
    unittest.main()
