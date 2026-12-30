"""Synthetic checks. No episode-specific material or licensed weights."""
import unittest
import importlib.util
import numpy as np


@unittest.skipUnless(importlib.util.find_spec('scipy'),"scipy optional")
class SweepTests(unittest.TestCase):
    def test_half_turn_support(self):
        from .swept import samples, local_samples, keep_above
        from scipy.spatial.transform import Rotation
        # Endpoints are on a plane. The intermediate support is lower.
        r=Rotation.from_euler('y',[[-55],[55]],degrees=True).as_matrix()
        v=np.array([[0.,0.,-2.]])
        t=np.zeros((2,3));t[:,2]=2*np.cos(np.deg2rad(55))
        dz=keep_above(r,t,v)
        self.assertTrue(np.allclose(t[:,2]+dz,2.))
        t[:,2]+=dz
        a=local_samples(np.zeros((2,1,3)),t,samples(r,[.5]))
        self.assertTrue(np.allclose(a[0],v))

    def test_wrap_and_subsets(self):
        from .swept import samples, local_samples
        from scipy.spatial.transform import Rotation
        r=Rotation.from_euler('z',[[0],[178],[-178]],degrees=True).as_matrix()
        p=samples(r,[0,.5,1],[1])
        a=local_samples(np.array([[[0.,0,0]],[[0.,2,0]],[[4.,2,0]]]),np.zeros((3,3)),p)
        np.testing.assert_allclose(a[1,0],[-2,-2,0],atol=1e-7)
        with self.assertRaises(ValueError):samples(r,[.2],[2])
        with self.assertRaises(ValueError):samples(r,[1.2])


@unittest.skipUnless(importlib.util.find_spec('cv2') and importlib.util.find_spec('scipy'),"vision optional")
class PrintTests(unittest.TestCase):
    def test_blank_and_partial_occlusion(self):
        from .printed_plane import PrintedPlane
        xy=np.array([[-75,-60],[75,-60],[75,60],[-75,60]],float)
        xyz=np.column_stack((xy,np.zeros(4)))
        c=xy+[160,120];K=np.array([[500,0,160],[0,500,120],[0,0,1]],float)
        blank=np.zeros((240,320),'uint8')
        ref=blank.copy()
        ref[60:180,85:235]=np.random.default_rng(42).integers(40,236,(120,150),dtype=np.uint8)
        tracker=PrintedPlane(xyz,[(blank,c,None),(ref,c,None)],K,side=180)
        current=np.roll(ref,4,axis=1);current[50:100,:]=0
        seed=np.array([0.,0.,500.])
        fit=tracker.fit(current,np.eye(3),seed)
        self.assertTrue(fit.observed)
        self.assertEqual(fit.reference,1)
        self.assertAlmostEqual(fit.translation[0],4,delta=.75)
        self.assertGreater(fit.area_fraction,.25)
        miss=tracker.fit(blank,np.eye(3),seed)
        self.assertFalse(miss.observed)
        np.testing.assert_array_equal(miss.translation,seed)


@unittest.skipUnless(importlib.util.find_spec('torch'),"Torch optional")
class StrainTests(unittest.TestCase):
    def test_rigid_and_flipped(self):
        import torch
        from .skin_strain import SkinStrain
        x=torch.tensor([[0.,0,0],[1.,0,0],[0.,1,0]])
        test=SkinStrain(x,[[0,1,2]],torch.ones((3,1)),[-1])
        r=torch.tensor([[[[1.,0,0],[0.,-1,0],[0.,0,-1]]]])
        y=(x@r[0,0].T)[None]
        a,g=test.ratios(y,r)
        self.assertAlmostEqual(a.item(),1.)
        self.assertTrue(torch.allclose(g,torch.ones_like(g)))
        flipped=y[:,[0,2,1]].requires_grad_()
        loss=test.penalties(flipped,r)[0].sum()
        self.assertGreater(loss.item(),1.)
        loss.backward()
        self.assertTrue(torch.isfinite(flipped.grad).all())
        self.assertGreater(flipped.grad.abs().max().item(),0.)


class RelocatedTests(unittest.TestCase):
    def test_original_binding(self):
        from pathlib import Path
        import tempfile
        from .__main__ import start, check
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp)
            a=base/"a"/"source.mp4"
            b=base/"b"/"source.mp4"
            a.parent.mkdir()
            b.parent.mkdir()
            a.write_bytes(b"original")
            w=base/"job"
            start(w,a,"relocate","dev")
            before=(w/"source.json").read_bytes()
            a.rename(b)
            check(w,b)
            b.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                check(w,b)
            self.assertEqual(before,(w/"source.json").read_bytes())


if __name__=="__main__":
    unittest.main()
