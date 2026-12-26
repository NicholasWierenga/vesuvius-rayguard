"""Exercise the on-disk demo check without a network or real-volume fixture."""

import shutil

import numpy as np
import pytest
import tifffile

from evidence.check_demo import verify
from rayguard.grid import Grid
from rayguard.render import render


def test_check_demo_and_corruption(tmp_path):
    y, x = np.indices((4, 4))
    grid = Grid(np.stack((10 + 4*x, 10 + 4*y, 20 + 0*x), -1), (.25, .25))
    ct = np.broadcast_to(np.arange(48, dtype=np.uint8)[:, None, None], (48, 36, 36))
    left, right = tmp_path / "first", tmp_path / "second"
    for mode in ("bicubic", "linear", "guard"):
        render(grid, ct, (1, 1, 8, 9), left / mode, mode=mode)
    shutil.copytree(left, right)
    verify(left, compare=right)

    path = right / "guard/layers/00.tif"
    image = tifffile.imread(path)
    image[0, 0] ^= 1
    tifffile.imwrite(path, image)
    with pytest.raises(AssertionError):
        verify(left, compare=right)

    path = left / "guard/layers/27.tif"
    path.unlink()
    with pytest.raises(ValueError, match="layer names"):
        verify(left)
