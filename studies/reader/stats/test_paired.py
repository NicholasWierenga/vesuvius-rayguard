"""Offline checks of the paired spatial estimator using only synthetic arrays."""

import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import paired as p
else:
    import paired as p

np = p.np


def brute(scores, truth):
    a = scores[truth]
    b = scores[~truth]
    auc = ((a[:, None] > b).sum() + 0.5 * (a[:, None] == b).sum()) / (len(a) * len(b))
    ap = 0.0
    fpr = None
    for t in np.unique(scores)[::-1]:
        selected = scores >= t
        ap += (a == t).sum() * truth[selected].mean() / len(a)
        if fpr is None and (a >= t).mean() >= 0.8:
            fpr = (b >= t).mean()
    return [auc, ap, fpr]


class PairedTests(unittest.TestCase):
    def test_streamed_mirrors_and_no_data(self):
        rng = np.random.default_rng(9)
        shape = (517, 269)
        ink = rng.random(shape) > 0.5
        keep = np.zeros(shape, bool)
        keep[::21, ::35] = True
        keep[-1, ::35] = True
        keep[::21, -1] = True
        keep[-1, -1] = True
        support = np.zeros(shape, bool)
        support[::2, :] = True
        scores = {k: rng.random((4, *shape), dtype=np.float32) for k in p.METHODS}
        for a in scores.values():
            a[:, 0, 0] = 0
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as root:
            files = {k: Path(root) / (k + ".npy") for k in scores}
            for k, file in files.items():
                np.save(file, scores[k])
            actual = p.panel_summary(ink, keep, files, {"affected": support})
        expected = p.panel_summary(
            ink, keep, {k: a.mean(0) for k, a in scores.items()}, {"affected": support}
        )
        self.assertEqual(actual, expected)
        counts = actual["populations"]["all"]
        self.assertEqual(counts["reviewed"], int(keep.sum()))
        self.assertEqual(counts["grids"]["256"]["support"]["all"]["occupied"], 6)
        for population, mask in (("all", keep), ("affected", keep & support)):
            result = actual["populations"][population]
            for k, value in scores.items():
                q = (255 * value.mean(0)[mask]).astype(np.uint8)
                np.testing.assert_allclose(
                    result["scores"][k], brute(q, ink[mask]), atol=1e-13
                )
            for label, (i, j) in zip(p.LABELS, p.PAIRS):
                left, right = [
                    scores[p.METHODS[t]].mean(0)[mask].astype(float) for t in (i, j)
                ]
                d = left - right
                y = ink[mask]
                raw = result["comparisons"][label]["raw"]
                np.testing.assert_allclose(
                    [raw[r] for r in p.RAW],
                    [
                        d.mean(),
                        abs(d).mean(),
                        np.where(y, d, -d).mean(),
                        d[y].mean(),
                        d[~y].mean(),
                    ],
                    atol=1e-13,
                )
                self.assertEqual(raw["changed_raw"], int((d != 0).sum()))
        json.dumps(actual, allow_nan=False)

    def test_ties_and_empty_classes(self):
        labels = np.array([[0, 0, 1, 1]], bool)
        mask = np.ones_like(labels)
        scores = {k: np.zeros(labels.shape, np.float32) for k in p.METHODS}
        outcome = p.panel_summary(labels, mask, scores, {"empty": ~mask, "ink": labels})
        pop = outcome["populations"]
        self.assertEqual(pop["all"]["scores"]["guard"], [0.5, 0.5, 1.0])
        self.assertEqual(pop["empty"]["reviewed"], 0)
        self.assertEqual(pop["ink"]["reviewed"], 2)
        for which in ("empty", "ink"):
            self.assertIsNone(pop[which]["scores"]["guard"])
            self.assertIsNone(
                pop[which]["comparisons"][p.LABELS[0]]["raw"]["signed_negative"]
            )
            self.assertEqual(pop[which]["grids"]["256"]["valid_draws"], 0)
        json.dumps(outcome, allow_nan=False)

    def test_invalid_predictions(self):
        ink = np.array([[0, 1]], bool)
        scores = {k: np.zeros(ink.shape, np.float32) for k in p.METHODS}
        scores["linear"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            p.panel_summary(ink, np.ones_like(ink), scores, {})
        with self.assertRaises(ValueError):
            p.panel_summary(ink, np.ones_like(ink), scores, {"all": ink})

    def test_effective_support(self):
        c = np.ones((25, 2), int)
        c[1, 0] = 200
        c[0, 1] = 200
        diag = p.bs.support(c)
        self.assertLess(diag["all"]["effective"], 5)
        self.assertTrue(p.support_reasons(diag, 2000))
        self.assertFalse(p.support_reasons(p.bs.support(np.ones((10, 2), int)), 1900))
        self.assertTrue(p.support_reasons(p.bs.support(np.ones((10, 2), int)), 1899))

    def test_direct_refit(self):
        # Twenty spatial blocks with two positive and two negative points each.
        # Evaluate the bootstrap directly by repeating the eligible pixels only.
        y = np.arange(20) * 256 + 10
        shape = (int(y[-1]) + 1, 4)
        mask = np.zeros(shape, bool)
        mask[y, :] = True
        ink = np.zeros(shape, bool)
        ink[y, :2] = True
        rng = np.random.default_rng(71)
        scores = {k: np.zeros(shape, np.float32) for k in p.METHODS}
        for a in scores.values():
            a[y, :] = rng.integers(0, 6, (20, 4)) / 6
        scores["rollback"] = scores["guard"].copy()
        scores["linear"] = scores["guard"].copy()
        scores["linear"][y[:4], :] = 0.05
        scores["gauss10"] = scores["guard"].copy()
        scores["gauss10"][y, :] = np.nextafter(scores["guard"][y, :], np.float32(1.0))
        b = p.panel_bundle(ink, mask, scores, {}, seed=4)
        report = b[0]["populations"]["all"]["grids"]["256"]
        self.assertEqual(report["valid_draws"], 2000)
        self.assertEqual(
            report["comparisons"]["guard minus rollback"]["changed_raw_blocks"], 0
        )
        self.assertIsNone(report["comparisons"]["guard minus linear"]["ci95"])
        self.assertIsNone(report["comparisons"]["guard minus gauss10"]["ci95"])
        self.assertIsNotNone(report["comparisons"]["guard minus gauss10"]["raw_ci95"])
        sims = []
        for idx in np.random.default_rng(4).integers(20, size=(2000, 20)):
            take = y[idx]
            truth = ink[take].ravel()
            left, right = [scores[k][take].ravel() for k in ("guard", "bicubic")]
            delta = np.subtract(
                brute((255 * left).astype(np.uint8), truth),
                brute((255 * right).astype(np.uint8), truth),
            )
            d = left.astype(float) - right
            sims.append(
                [
                    *delta,
                    d.mean(),
                    abs(d).mean(),
                    np.where(truth, d, -d).mean(),
                    d[truth].mean(),
                    d[~truth].mean(),
                ]
            )
        r = report["comparisons"]["guard minus bicubic"]
        q = np.percentile(sims, [2.5, 97.5], axis=0)
        np.testing.assert_allclose(r["ci95"], q[:, :3], atol=1e-13)
        np.testing.assert_allclose(r["raw_ci95"], q[:, 3:], atol=1e-13)
        c = p.panel_bundle(ink, mask, scores, {}, seed=5)
        combined = p.aggregate({"w058": b, "w060": c})
        joint = combined["populations"]["all"]["grids"]["256"]["comparisons"][
            p.LABELS[0]
        ]
        paired = (np.array(sims) + c[1]["all"]["256"][0][:, 0]) / 2
        np.testing.assert_allclose(
            joint["ci95"], np.percentile(paired[:, :3], [2.5, 97.5], axis=0), atol=1e-13
        )
        json.dumps(combined, allow_nan=False)
        with self.assertRaises(ValueError):
            p.aggregate({"w058": b, "w060": b})
        with self.assertRaises(ValueError):
            p.aggregate({"w058": b, "0841": c})


if __name__ == "__main__":
    unittest.main()
