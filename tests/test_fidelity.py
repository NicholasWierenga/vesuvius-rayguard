"""Independent array-level checks. No CT files or RayGuard build needed."""
import unittest

import numpy as np
from scipy.spatial.distance import cdist

from evidence.fidelity.scorer import (DEPTHS, Targets, capacities, hard_rays, matched_indices,
                      rankings, score, status, tube_zyx)


class TestFidelity(unittest.TestCase):
    def test_sides_and_cutoffs(self):
        a = np.array([[[9.,14.5],[10.,8.],[1.,7.]]])
        b = np.array([[[7.,14.5],[9.,10.],[2.,7.]]])
        core = np.ones((1,3), bool)
        self.assertEqual(hard_rays(core, a, b).tolist(),[[0,0,-1],[0,2,-1],[0,2,1]])
        core[0,2] = False
        self.assertEqual(hard_rays(core, a, b).tolist(),[[0,0,-1]])
        a[0,0] = (9.5, 0.)
        self.assertEqual(status(a)[:,0,0].tolist(),((DEPTHS > -9.5) & (DEPTHS < 0)).tolist())

    def test_tubes_by_exhaustive_grid(self):
        rng = np.random.default_rng(15)
        shape = (38,41,39)
        p = rng.uniform(16.,20.,(2,4,3))
        d = rng.normal(size=p.shape)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        rays = np.array([[0,0,1],[0,1,-1],[1,0,-1],[0,2,1],[0,2,1]])
        xyz = np.indices(shape).reshape(3,-1).T[:,::-1]
        for opposite in (True,False):
            hit = np.zeros(len(xyz), bool)
            for y,x,s in rays:
                n = d[y,x]*(-s if opposite else s)
                delta = xyz - p[y,x]
                t = (n*delta).sum(1)
                r = np.linalg.norm(delta-t[:,None]*n, axis=1)
                hit |= (t>=9) & (t<=13.5) & (r<=1.75)
            actual = tube_zyx(p, d, rays, shape, opposite)
            np.testing.assert_array_equal(actual, xyz[hit, ::-1])
        self.assertEqual(len(tube_zyx(p,d,rays[:0],shape)),0)

    def test_budget_and_availability(self):
        full = np.ones((2,4,5), bool)
        reduced = full.copy()
        reduced[0,0,2:] = False
        quota = capacities([full, reduced])
        np.testing.assert_array_equal(quota, [16, 19])
        for order in rankings(full.shape):
            selected = matched_indices(reduced, quota, order)
            self.assertTrue(reduced.ravel()[selected].all())
            self.assertEqual(len(np.unique(selected)), sum(quota))
            np.testing.assert_array_equal(np.bincount(selected//20), quota)
        with self.assertRaises(ValueError):
            matched_indices(reduced, quota+2, order)

    def test_face_differences_and_absent_matched_score(self):
        q = np.indices((3,4,5)).reshape(3,-1).T
        ct = (q @ [50,10,1]).reshape(3,4,5).astype(np.uint8)
        t = Targets(ct,q)
        xyz = q[:,::-1].reshape(3,4,5,3)
        ok = np.ones(ct.shape, bool)
        self.assertEqual(t.counts["edges"],2*4*5 + 3*3*5 + 3*4*4)
        self.assertEqual(t.counts["strong_edges"],2*4*5)
        s = score(xyz, ct, ok, {"tube":t}, np.full(3,20))
        self.assertEqual(s["matched"]["tube"]["mae"],0)
        self.assertEqual(s["unrestricted"]["tube"]["strong_mae"],0)
        ok[0,0,0] = False
        s = score(xyz, ct, ok, {"tube":t}, np.full(3,20))
        self.assertIsNone(s["matched"])
        self.assertEqual(s["shortfall"],[1,0,0])
        self.assertGreater(s["positive"]["tube"]["contrast_mae"],0)
        s = score(xyz, ct+1, ok, {"tube":t}, np.full(3,19))
        self.assertEqual(s["unrestricted"]["tube"]["mae"],1)
        self.assertEqual(s["unrestricted"]["tube"]["contrast_mae"],0)

    def test_independent_decoder_and_sparse_pairs(self):
        rng = np.random.default_rng(19)
        q = np.array([[0,0,0],[0,0,1],[0,0,2],[0,1,0],[1,1,0],[1,1,1]])
        ct = rng.integers(0,100,size=(2,2,3)).astype(float)
        t = Targets(ct,q)
        xyz = rng.uniform(-1,4,size=(2,3,4,3))
        stack = rng.uniform(0.,100.,size=(2,3,4))
        ok = np.ones(stack.shape, bool)
        m = score(xyz, stack, ok, {"tube":t}, np.full(2,12))["matched"]["tube"]
        dist = cdist(q[:,::-1],xyz.reshape(-1,3))
        idx = dist.argsort(axis=1)[:,:8]
        w = np.take_along_axis(dist,idx,axis=1)**-2
        predicted = (w*stack.ravel()[idx]).sum(1)/w.sum(1)
        errors = predicted-ct[tuple(q.T)]
        i,j = np.where(np.triu(cdist(q,q)==1))
        self.assertAlmostEqual(m["mae"],np.abs(errors).mean())
        self.assertAlmostEqual(m["contrast_mae"],np.abs(errors[i]-errors[j]).mean())
        self.assertAlmostEqual(m["mean_distance"],dist.min(1).mean())


if __name__ == "__main__":
    unittest.main()
