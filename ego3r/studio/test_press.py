import unittest
import numpy as np
from .plunger import clearance_stroke, axial_track

class TestStroke(unittest.TestCase):
    def test_wide_patch_and_rebound(self):
        # Moving the sample along the rectangular face must not centre it.
        p=np.array([[[4,0,-1],[5,1,-3]], [[-4,0,-1],[5,1,-3]],
                    [[0,0,1],[5,0,-3]], [[0,0,-2],[7,0,0]], [[np.nan,0,0],[9,0,0]]])
        a=clearance_stroke(p,[10,3],1.2,inset=.3,clearance=.1,
                           eligible=np.array([1,1,1,0,1],bool))
        np.testing.assert_allclose(a["stroke"],[1.1,1.1,0,0,0])
        np.testing.assert_allclose(a["residual"],[0,0,0,2.1,0])
        self.assertTrue(np.isnan(a["gap"][-1]) and a["witness"][-1]==-1)
        self.assertAlmostEqual(clearance_stroke(p,[10,3],.5,inset=.2)["residual"][3],1.5)
        with self.assertRaises(ValueError):clearance_stroke(p,[2,1],.2,inset=.9)
    def test_read_relative(self):
        class Dummy:
            objects={"a":{"parent":"base","joint":{"type":"prismatic",
                "axis_parent":[0,-2,0],"rest_parent_m":[.3,.1,.4]}}}
            def track(self,k,relative_to):
                if relative_to!="base":raise AssertionError()
                m=np.tile(np.eye(4),(3,1,1))
                m[:,:3,3]=[[.3,.1,.4],[.305,.08,.4],[np.nan]*3]
                return m,np.array([1,1,0],bool)
        d=axial_track(Dummy(),"a")
        np.testing.assert_allclose(d['travel_m'],[0,.02,np.nan])
        np.testing.assert_allclose(d['transverse_m'],[0,.005,np.nan])
    def test_patch(self):
        try:import cv2
        except ImportError:self.skipTest("optional OpenCV unavailable")
        from .patch_flow import patch_motion
        a=np.random.default_rng(15).integers(0,255,(88,96),dtype='uint8')
        b=np.roll(a,2,axis=1)
        p=np.array([[30.,32],[40,52],[55,60],[0,1],[np.nan,12]])
        disp,valid,_=patch_motion(a,b,p,p+[1.5,0],visible=[1,1,0,1,1],levels=1)
        np.testing.assert_array_equal(valid,[1,1,0,0,0])
        np.testing.assert_allclose(disp[:2],[[2,0],[2,0]],atol=.05)
        self.assertTrue(np.isnan(disp[2:]).all())
        with self.assertRaises(ValueError):patch_motion(a,b,p,p[:-1])
