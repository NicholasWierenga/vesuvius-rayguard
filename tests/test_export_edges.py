"""Additional optional operator checks for the proposed export changes."""
import json

import numpy as np
import pytest
import tifffile

from rayguard.grid import Grid
from rayguard.render import render
from rayguard.stream import render_stream


def _plane():
    y, x = np.indices((5, 6))
    return Grid(np.stack((x+8, y+6, x*0+7), axis=-1), (1, 1))


@pytest.mark.parametrize('width,height', [(1, 1), (1, 3), (4, 1), (4, 3)])
@pytest.mark.parametrize('extract',[render, render_stream])
def test_one_physical_status_page_per_offset(tmp_path, width, height, extract):
    out = tmp_path / 'ribbon'
    volume = np.zeros((12, 13, 14), 'u1')
    origin = np.array([3, 2, 1])
    extract(_plane(), volume, (0, 0, width, height), out, origin=origin, layers=5)
    with tifffile.TiffFile(out / 'status.tif') as tf:
        assert len(tf.pages) == 5
        assert all(page.shape == (height, width) for page in tf.pages)
        assert tf.asarray().shape == (5, height, width)
        np.testing.assert_array_equal(tf.asarray(), 1 if min(height, width) == 1 else 3)
    report = json.loads((out / 'render.json').read_text())
    assert report['volume_origin_zyx'] == origin.tolist()
    assert report['volume_shape_zyx'] == list(volume.shape)


@pytest.mark.parametrize('origin', [(1,), (1, 2), (0, 0, .75), (0, np.nan, 0)])
def test_crop_origin_cannot_silently_move_the_volume(tmp_path, origin):
    out = tmp_path / 'invalid'
    with pytest.raises(ValueError, match='origin'):
        render(_plane(), np.zeros((12, 13, 14), 'u1'), (0, 0, 3, 3), out,
               origin=origin, layers=3)
    assert not out.exists()
