"""Synthetic prism contacts that challenge a direct float64 discriminant."""
import numpy as np
import pytest

from rayguard.guard import check


VALID = np.array([[True, True], [True, False]])


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("all_three", [True, False])
def test_closed_endpoint_and_strictly_earlier_positive_depth(side, all_three):
    # Exact binary coordinates. The upper edge vanishes at t=10. In the
    # first case the whole triangle shrinks to a point (a double root).
    coefficients = (
        [[[2308247, 2358506, 2588751], [2465798, 2282697, 2510243]],
         [[2351403, 2574971, 2330797], [0, 0, 0]]] if all_three else
        [[[2401109, 2697327, 2133375], [2306945, 2526564, 2426245]],
         [[2379774, 2516508, 2365597], [0, 0, 0]]]
    )
    d = np.array(coefficients, dtype="f") * 2.**-22
    p = 8 - 10*d
    if not all_three:
        p[1, 0] = [2.0046653747558594, 1.8321541547775269, 2.2176713943481445]
    tip = p.astype(float) + 10*d.astype(float)
    np.testing.assert_array_equal(tip[VALID] if all_three else tip[0], 8)
    np.testing.assert_allclose(np.linalg.norm(d[VALID].astype(float), axis=1),
                               1, rtol=0, atol=3e-8)
    if side < 0:
        p, d = p.swapaxes(0, 1), -d.swapaxes(0, 1)
    assert not check(p, d, VALID, 10-1e-8)[0].any()
    for depth in (10., 13.5):
        flags, limits = check(p, d, VALID, depth, intervals=True)
        np.testing.assert_array_equal(flags, [[1, 0], [0, 0]])
        contact = limits[VALID, int(side > 0)]
        assert np.all((10-1e-8 < contact) & (contact <= 10))
        assert np.all(limits[VALID, int(side < 0)] > depth)
        assert np.all(limits[~VALID] == -1)


@pytest.mark.parametrize("exponent", [18, 20, 24, 28, 38])
def test_near_double_root_without_contact(exponent):
    e = 2.**-exponent
    p = np.array([[[e, 0, 8], [10+e, e, 8]], [[0, 10, 8], [0, 0, 0]]], 'f')
    z = np.sqrt(.5)
    d = np.array([[[.5, .5, z], [-.5, .5, z]],
                  [[.5, -.5, z], [0, 0, 0]]], 'f')
    # J(t)/z = (w-t)(10-t) + e^2 for each vertex.
    w = float(p[0, 1, 0]) - e
    assert e**2 - .25*(w-10)**2 > 0
    flags, limits = check(p, d, VALID, 13.5, intervals=True)
    assert not flags.any()
    assert (limits[VALID] > 13.5).all()
