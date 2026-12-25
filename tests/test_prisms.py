import numpy as np
import pytest

from rayguard.grid import Grid, unit
from rayguard.guard import check, correct
from rayguard.sample import sample


def plane(h=17, w=49):
    x, y = np.meshgrid(np.arange(w, dtype='f'), np.arange(h, dtype='f'))
    p = np.stack((x+20, y+20, x*0+25), -1)
    n = np.zeros_like(p)
    n[..., 2] = 1
    return p, n, np.ones((h,w), bool)


def test_flat_and_reversed():
    p, n, v = plane()
    d, before = correct(p, n, v, 13.5)
    assert not before.any()
    np.testing.assert_array_equal(n, d)
    assert check(p, -n, v, 13.5)[0][:-1, :-1].min() == 15
    assert not check(p[:, ::-1], -n[:, ::-1], v, 13.5)[0].any()


def test_cylinder_both_signs():
    p, n, v = plane()
    t = np.linspace(-1, 1, p.shape[1])
    n[..., 0], n[..., 2] = np.sin(t), np.cos(t)
    p[..., 0] = 10*n[..., 0]+20
    p[..., 2] = 10*n[..., 2]+20
    for axis, s in [(0, 1), (1, -1)]:
        b, limits = check(p[:, ::s], s*n[:, ::s], v, 13.5, True)
        assert (b[:-1,:-1] == 15).all()
        assert not check(p[:, ::s], s*n[:, ::s], v, 9.9)[0].any()
        np.testing.assert_allclose(limits[..., axis], 10., atol=.0002)
        assert np.min(limits[..., 1-axis]) > 13.5


def test_endpoint_only_would_miss_interior_fold():
    p, n, v = plane(2, 2)
    v[1, 1] = False
    n[0, 1] = [-.25, 0, np.sqrt(1-.25**2)]
    n[1, 0] = [0, -.5, np.sqrt(.75)]
    # At the first vertex the sign is (1-t/4)(1-t/2).
    # Both endpoints are positive. The interior includes a negative interval.
    for z in (-6, 6):
        a = p+n*z
        normal = np.cross(a[0,1]-a[0,0], a[1,0]-a[0,0])
        assert ((n[v] @ normal) > 0).all()
    flags, bounds = check(p, n, v, 6, True)
    assert flags[0,0] == 1
    # At vertex (1,0) the first factor instead vanishes at 2*cos(30°).
    assert np.allclose(bounds[v,1], np.sqrt(3.), atol=.00001)
    assert (bounds[~v] < 0).all()


def test_random_prisms_vs_independent_quadratic_interpolant():
    rng = np.random.default_rng(2307)
    for _ in range(80):
        p, n, v = plane(2, 2)
        p += rng.normal(0, .15, p.shape)
        n = unit(n+rng.normal(0, .18, n.shape)).astype('f')
        p64, n64 = p.astype(float), n.astype(float)
        idx = [(0,0),(0,1),(1,1),(1,0)]
        expected = 0
        for m in range(4):
            i,j,k = idx[m], idx[(m+1)%4], idx[m-1]
            def jac(t):
                a = p64+n64*t
                return np.stack([n64[i], n64[j], n64[k]]) @ np.cross(a[j]-a[i], a[k]-a[i])
            c = jac(0)
            a = (jac(1)+jac(-1))/2-c
            b = (jac(1)-jac(-1))/2
            z = np.clip(-b/(2*np.maximum(a,1e-10)), -8, 8)
            if np.min(np.minimum(c+a*64-8*abs(b), c+z*(b+a*z))) <= 0:
                expected |= 1<<m
        assert check(p,n,v,8)[0][0,0] == expected


def test_straight_marker_phantom_and_rollback():
    p, n, v = plane()
    n[..., 0] = -.14*np.tanh((p[..., 0]-44)/.75)
    n = unit(n)
    d, initial = correct(p, n, v, 13.5)
    flags = check(p, d, v, 13.5)[0]
    assert initial.any() and not flags.any()
    assert not (flags & ~initial).any()
    assert np.linalg.norm(n-d, axis=-1).max() < 2*np.sin(np.pi/36)
    # CT phantom encodes the X index at every voxel. An intensity reversal
    # along any row is therefore precisely a reversal in sample order.
    ct = np.broadcast_to(np.arange(96, dtype='u1'), (64, 64, 96))
    a, ok = sample(ct, (0,0,0), p, n, [0,13.5])
    b, _ = sample(ct, (0,0,0), p, d, [0,13.5])
    assert ok.all()
    assert np.diff(a[1],axis=1).min() < 0 < np.diff(b[1],axis=1).min()
    np.testing.assert_array_equal(a[0], b[0])
    fixed, _ = correct(p,n,v,13.5,lock_border=True)
    np.testing.assert_array_equal(fixed[[0,-1]], n[[0,-1]])
    np.testing.assert_array_equal(fixed[:,[0,-1]], n[:,[0,-1]])
    assert not (check(p,fixed,v,13.5)[0] & ~initial).any()


def test_mask_holes_and_grid_axes():
    p, _, _ = plane(6, 8)
    mask = np.ones((12, 24), 'u1')
    mask[4, 10] = 0
    p[4, 6] = np.nan
    grid = Grid(p,(.25, .5), mask)
    assert grid.size == (32, 12)
    for mode in ('bicubic', 'linear'):
        a, n, ok = grid.rays((0,0,*grid.size), mode)
        assert ok[0,0] and not ok[4,12] and not ok[8,24]
        assert not ok[-2:].any() and not ok[:, -4:].any()
        np.testing.assert_allclose(a[0,0], [20.125,20.25,25], atol=1e-4)
        assert np.allclose(n[ok], [0,0,1])
    with pytest.raises(ValueError):
        Grid(p, (.25, .5), mask[:-1])


def test_shared_locked_seams_and_partial_tiles():
    from rayguard.tiles import tiled
    p,n,v = plane(53,81)
    n[...,0] = -.16*np.tanh((p[...,0]-60)/.7)
    n[...,1] = -.14*np.tanh((p[...,1]-40)/.6)
    n = unit(n)
    v[7:13,16:29] = False
    d, before = tiled(p,n,v,13.5,20)
    flags, limits = check(p,d,v,13.5,intervals=True)
    assert not (flags & ~before).any()
    assert np.array_equal(d[::20], n[::20])
    assert np.array_equal(d[:,::20], n[:,::20])
    # The seam must include the incident prisms on BOTH sides.
    clipped = np.full(limits.shape, 14.5)
    for y in range(0,52,20):
        for x in range(0,80,20):
            tile = np.s_[y:y+21,x:x+21]
            _, lim = check(p[tile],d[tile],v[tile],13.5,True)
            clipped[tile] = np.minimum(clipped[tile], np.where(lim<0,14.5,lim))
    assert np.allclose(clipped[limits>=0], limits[limits>=0])
