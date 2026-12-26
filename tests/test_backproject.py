"""Small independent TIFF fixtures. No CT, mesh or compiled solver needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import warnings

import numpy as np
import tifffile

from rayguard.backproject import backproject


class TestBackproject(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.src, self.out = self.root/"render", self.root/"crop"
        (self.src/"layers").mkdir(parents=True)
        y,x = np.indices((3,4))
        self.p = np.stack((x+10,y+20,x*0+31),axis=2).astype(np.float32)
        self.d = np.zeros_like(self.p)
        self.d[...,2] = 1
        self.offsets = np.array([1.,0.,-1.],np.float32)
        self.status = np.full((3,3,4),3,np.uint8)
        self.status[0,1,2] = 1
        self.status[2,2,3] = 0
        self.valid = np.ones((3,4),bool)
        self.limits = np.full((3,4,2),2.,np.float64)
        self.limits[1,2,1] = 1.
        self.values = np.arange(36,dtype=np.uint16).reshape((3,3,4))*1000
        self.values[0,1,2] = 65535
        self.values[2,2,3] = 65000
        self.box = [10,20,30,4,3,3]
        self.write()

    def write(self):
        info = dict(mode="preserve",roi_xywh=[90,130,4,3],volume_origin_zyx=[30,20,10],
                    volume_shape_zyx=[3,3,4],dtype="uint16",
                    offsets_along_geometric_normal_voxels=self.offsets.tolist(),
                    supported_samples=int((self.status>0).sum()),
                    locally_positive_samples=int((self.status==3).sum()))
        (self.src/"render.json").write_text(json.dumps(info),encoding="utf-8")
        np.savez_compressed(self.src/"geometry.npz",xyz=self.p,direction=self.d,valid=self.valid,
                            limits=self.limits,offsets=self.offsets)
        tifffile.imwrite(self.src/"status.tif",self.status,photometric="minisblack",
                         metadata=dict(axes="ZYX"))
        for k,image in enumerate(self.values):
            tifffile.imwrite(self.src/"layers"/f"{k:02d}.tif",image,photometric="minisblack")

    def read(self,name):
        return tifffile.imread(self.out/(name+".tif"))

    def test_origin_flip_zero_warning_hole_and_provenance(self):
        with self.assertWarnsRegex(RuntimeWarning,"2 of 36"):
            info = backproject(self.src,self.out,self.box,radius=.25)
        self.assertEqual(info["origin_xyz"],[10,20,30])
        self.assertEqual(info["shape_zyx"],[3,3,4])
        self.assertEqual(info["covered"],34)
        affine = np.asarray(info["xyz_voxel_from_zyx_index"])
        np.testing.assert_array_equal(affine @ [0,0,0,1],[10,20,30,1])
        np.testing.assert_array_equal(affine @ [2,1,3,1],[13,21,32,1])
        mask = self.status[::-1]==3
        np.testing.assert_array_equal(self.read("coverage"),mask)
        np.testing.assert_array_equal(self.read("support_count"),mask)
        np.testing.assert_array_equal(self.read("values"),np.where(mask,self.values[::-1],np.nan))
        np.testing.assert_array_equal(self.read("distance"),np.where(mask,0.,np.nan))
        index = np.arange(36).reshape(self.values.shape)[::-1]
        np.testing.assert_array_equal(self.read("source_index"),np.where(mask,index,-1))
        self.assertEqual(self.read("values")[2,0,0],0)
        with self.assertRaises(FileExistsError):
            backproject(self.src,self.out,self.box)

    def test_slab_nearest_tie_and_bounded_idw(self):
        self.p[:,:,0] += .25
        self.p[:,3,0] = 13.
        self.p[:,0,0],self.p[:,1,0] = 10.5,11.5
        self.write()
        info = backproject(self.src,self.out,[11,21,31,1,1,1],depth=(0,0))
        self.assertEqual(info["selected_layers"],[1])
        self.assertEqual(self.read("values").item(),16000)
        self.assertEqual(self.read("source_index").item(),16)
        self.assertEqual(self.read("support_count").item(),2)
        self.assertEqual(self.read("distance").item(),.5)
        self.out = self.root/"idw"
        backproject(self.src,self.out,[11,21,31,1,1,1],depth=(0,0),method="idw")
        self.assertEqual(self.read("values").item(),16500)
        self.assertEqual(self.read("source_index").item(),16)

    def test_inclusive_radius_no_fill_outside_volume_and_exact_idw(self):
        with self.assertWarns(RuntimeWarning):
            backproject(self.src,self.out,[9,20,30,2,1,1],method="idw")
        np.testing.assert_array_equal(self.read("coverage"),[[[0,1]]])
        np.testing.assert_array_equal(self.read("support_count"),[[[0,4]]])
        np.testing.assert_array_equal(self.read("values"),[[[np.nan,24000]]])

    def test_entire_uncovered_box(self):
        with self.assertWarns(RuntimeWarning):
            result = backproject(self.src,self.out,[99,99,99,2,2,2])
        self.assertEqual(result["covered"],0)
        self.assertTrue(np.isnan(self.read("distance")).all())
        self.assertTrue(np.isnan(self.read("values")).all())
        self.assertTrue((self.read("source_index")==-1).all())

    def test_status_and_geometry_disagreement(self):
        for key in ("p","d","limits"):
            x = getattr(self,key)
            old = x.copy()
            x[0,0,0] = np.nan
            self.write()
            with self.assertRaisesRegex(ValueError,"nonfinite"):
                backproject(self.src,self.out,self.box)
            x[:] = old
        self.status[0,1,2] = 3
        self.write()
        with self.assertRaisesRegex(ValueError,"depth limits"):
            backproject(self.src,self.out,self.box)
        self.status[0,1,2] = 2
        self.write()
        with self.assertRaisesRegex(ValueError,"status code"):
            backproject(self.src,self.out,self.box)
        self.status[0,1,2] = 1
        self.valid[0,0] = False
        self.write()
        with self.assertRaisesRegex(ValueError,"geometry"):
            backproject(self.src,self.out,self.box)
        self.assertFalse(self.out.exists())

    def test_stale_files_and_bad_request(self):
        for kwargs in ({"radius":1.01},{"radius":np.nan},{"depth":(3,4)},
                       {"method":"smooth"},{"depth":(1,-1)}):
            with self.assertRaises(ValueError):
                backproject(self.src,self.out,self.box,**kwargs)
        tifffile.imwrite(self.src/"layers"/"03.tif",self.values[0])
        with self.assertRaisesRegex(ValueError,"stale"):
            backproject(self.src,self.out,self.box)
        (self.src/"layers"/"03.tif").unlink()
        tifffile.imwrite(self.src/"layers"/"01.tif",self.values[0].astype(np.uint8))
        with self.assertRaisesRegex(ValueError,"dtype"):
            backproject(self.src,self.out,self.box,depth=(1,1))
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
