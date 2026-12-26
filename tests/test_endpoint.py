"""A small positive model edge can collapse after float32 rounding."""
import numpy as np

from rayguard.endpoint import rounded_endpoint_flags
from rayguard.guard import check


def test_rounded_endpoint_contact_across_read_boundary():
    p = np.zeros((2, 162, 3), 'f4')
    p[0, 159] = [10240, 4, 40]
    p[0, 160] = [10241, 4, 40]
    p[1, 159] = [10240, 5, 40]
    valid = p[..., 0] > 0
    offsets = np.arange(28, dtype='f4') - 13.5
    for side, sign in enumerate((-1, 1)):
        # At the selected endpoint the exact horizontal edge is 0.0005
        # voxel long. Its two endpoints both round to x = 10240.5.
        x = sign * .9995 / 27
        d = np.zeros_like(p)
        d[valid] = [x, 0, np.sqrt(1 - x*x)]
        d[0, 160, 0] = -x
        assert not np.any(check(p, d, valid, 13.5)[0])
        expected = np.zeros((2, 2, 162), 'u1')
        expected[side, 0, 159] = 1
        for t in (offsets, offsets[::-1]):
            np.testing.assert_array_equal(rounded_endpoint_flags(p, d, t, valid), expected)
