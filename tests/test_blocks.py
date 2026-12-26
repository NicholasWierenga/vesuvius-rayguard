"""Validate independent, native-first TIFF work items on a bent sampling phantom."""
import json
import numpy as np
import pytest
import tifffile

from rayguard.blocks import crowded, export
from rayguard.render import render


class Phantom:
    size = (96, 64)

    def rays(self, box, mode):
        assert mode == 'bicubic'
        x, y, w, h = box
        j, i = np.meshgrid(np.arange(x, x+w, dtype='f'), np.arange(y, y+h, dtype='f'))
        xyz = np.stack((j, i, j*0+26), -1)
        dx = -.14*np.tanh((j-44)/.75)
        direction = np.stack((dx, dx*0, np.sqrt(1-dx*dx)), -1)
        valid = np.ones((h,w), bool)
        valid[:4,:4] = False
        xyz[~valid] = 0
        direction[~valid] = 0
        return xyz, direction, valid


@pytest.fixture
def pair(tmp_path):
    vol = np.broadcast_to(np.arange(96,dtype='uint16'), (64, 64, 96))
    for name in ('bicubic','guard'):
        render(Phantom(), vol, (20,20,48,16), tmp_path/name,
               source={'mesh':'bent','volume':'ramp'}, mode=name, flip=True)
    return tmp_path/'bicubic', tmp_path/'guard', tmp_path/'out'


def test_independent_sources(pair):
    b,g,out = pair
    result = export(b,g,out,side=8,margin=0,status_only=True)
    assert result == json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    assert result['counts']['native'] > 0
    assert result['counts']['extra'] > 0
    assert result['counts']['defer'] == 1
    assert len(result['blocks']) == 12
    for row in result['blocks']:
        if row['route'] == 'defer':
            assert 'file' not in row
            continue
        src = b if row['route']=='native' else g
        got = tifffile.imread(out/row['file'])
        assert got.shape == (28,8,8) and got.dtype == np.uint16
        x, y = row['x']-20, row['y']-20
        for k, layer in enumerate(sorted((src/'layers').glob('*.tif'))):
            np.testing.assert_array_equal(got[k],tifffile.imread(layer)[y:y+8,x:x+8])
        with np.load(out/row['geometry']) as geo:
            assert geo['offsets'][0] == 13.5 and geo['offsets'][-1] == -13.5
            if src == g:
                assert (geo['corrected_status'] == 3).all()
                assert (geo['native_status'] != 3).any()
            else:
                assert (geo['native_status'] == 3).all()
            np.testing.assert_array_equal(geo['roi_xywh'],[row['x'],row['y'],8,8])
    with pytest.raises(FileExistsError):
        export(b,g,out)


@pytest.mark.parametrize('fault', ['scan','geometry','status','layer','unit','tilt','no_room'])
def test_reject_bad_pairs(pair, fault):
    b,g,out = pair
    if fault == 'scan':
        path = g/'render.json'
        info = json.loads(path.read_text())
        info['source']['volume'] = 'different'
        path.write_text(json.dumps(info))
    if fault == 'status':
        path = g/'status.tif'
        state = tifffile.imread(path)
        state[2,5,7] = 2
        tifffile.imwrite(path, state, photometric='minisblack')
    if fault == 'layer':
        (g/'layers'/'04.tif').rename(g/'absent.tif')
    if fault in ('geometry','unit','tilt'):
        path = g/'geometry.npz'
        with np.load(path) as geo:
            fields = dict(geo)
        if fault == 'unit':
            fields['direction'][5,7] *= 0.9
        elif fault == 'tilt':
            fields['direction'][5,7] *= -1
        else:
            fields['xyz'][5,7,0] += 2
        np.savez(path, **fields)
    with pytest.raises(ValueError):
        export(b,g,out,side=8,margin=8 if fault=='no_room' else 0)
    assert not out.exists()


def test_spacing_marks_both_rays_and_respects_bounds():
    p = np.array([[[0,0,0],[.125,0,0],[.375,0,0]],[[0,.125,0],[1,1,0],[2,1,0]]], dtype='f')
    d = np.zeros_like(p)
    d[...,2] = 1
    s = np.full((2,2,3),3,np.uint8)
    np.testing.assert_array_equal(crowded(p,d,[-1,1],s,.25),[[1,1,0],[1,0,0]])
    s[:,0,0] = 0
    assert not crowded(p,d,[-1,1],s,.25).any()
    with pytest.raises(ValueError):
        crowded(p,d,[-1,1],s,-.01)


def test_spacing_can_defer_all(pair):
    b, g, out = pair
    info = export(b,g,out,side=8,margin=0,min_spacing=8.)
    assert info['counts'] == {'native':0,'extra':0,'defer':12}
    assert not list(out.rglob('*.tif'))


def test_rounded_endpoint_recheck(pair):
    b,g,out = pair
    # The stored status mask is unchanged. The very large coordinates
    # make multiple distinct nominal queries round to the same float32.
    for folder in (b,g):
        path = folder/'geometry.npz'
        with np.load(path) as data:
            geo = dict(data)
        geo['xyz'] += np.float32(2**29)
        np.savez(path,**geo)
    checked = export(b,g,out,side=8,margin=0,min_spacing=0.)
    assert checked['checked_endpoints']
    assert checked['counts']['defer']==12
    assert sum(row['native_endpoint_rays'] for row in checked['blocks']) > 0
