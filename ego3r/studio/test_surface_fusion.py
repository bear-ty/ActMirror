"""Synthetic geometry, no source imagery, Blender, or experts required."""
import unittest
import numpy as np
try:
    import cv2
except ImportError:
    cv2=None


@unittest.skipIf(cv2 is None, "OpenCV unavailable")
class SurfaceTests(unittest.TestCase):
    def setUp(self):
        from . import surface_fusion
        self.f=surface_fusion
        self.C=np.eye(4)
        self.K=np.array([[32.,0,32],[0,32,32],[0,0,1]])
        self.s=self.f.plane([-1,-1,2],[2,0,0],[0,2,0],(32,32))
        self.im=np.zeros((64,64,3),np.uint8)+100

    def test_depth(self):
        f=self.f
        faces=np.array([[0,1,2]])
        tri=np.array([[-.35,-.35,1],[.35,-.35,1],[0.,.35,1]])
        def draw(z):
            d=f.mesh_depth((64,64),tri*z,faces,self.C,self.K)
            self.assertAlmostEqual(float(d[32,32]),z,places=5)
            self.assertTrue(np.isinf(d[0,0]))
            return f.observe(self.s,self.im,self.C,self.K,frame=1,depth=d)
        self.assertEqual(draw(1).weight[16,16],0)
        self.assertGreater(draw(3).weight[16,16],0)
        with self.assertRaises(ValueError):
            draw(-1)
        # Reciprocal Z interpolation: the three rays still hit the same pixels.
        d=f.mesh_depth((64,64),tri*np.array([[1],[2],[4]]),faces,self.C,self.K)
        self.assertAlmostEqual(float(d[32,32]),2.,places=5)

    def test_reject_masked_outlier_and_back(self):
        f=self.f
        block=np.zeros((64,64),bool)
        block[28:37,28:37]=1
        samples=[f.observe(self.s,self.im+i,self.C,self.K,exclude=block,frame=j)
                 for j,i in enumerate([0,2,139])]
        a=f.combine(samples,rows=7)
        self.assertEqual(a.support[0,0],2)
        self.assertEqual(a.rgb[0,0,0],101)
        self.assertEqual(a.support[16,16],0)
        self.assertEqual(a.best_frame[16,16],-1)
        with self.assertRaises(ValueError):
            f.combine([samples[0],samples[0]])
        back=(self.s[0],-self.s[1])
        self.assertFalse(f.observe(back,self.im,self.C,self.K,frame=0).weight.any())

    def test_cylinder_reprojection_and_registration(self):
        f=self.f
        grid=f.cylinder(.1,-.1,.1,(20,120))
        R=np.array([[1.,0,0],[0,0,-1],[0,1,0]])
        cp=f.observe(grid,self.im,self.C,self.K,frame=2,R=R,T=np.array([0.,0.,1.]))
        self.assertGreater(cp.weight[:,30].min(),0)
        self.assertEqual(cp.weight[:,90].max(),0)
        ref=self.im.copy()
        cv2.circle(ref,(31,17),6,(6,20,40),-1)
        cv2.rectangle(ref,(29,36),(48,48),(166,226,234),-1)
        wm=np.ones((64,64),np.float32)
        x=f.Sample(ref,wm,1)
        y=f.Sample(np.roll(ref,2,axis=1),wm,2)
        z,info=f.register(y,x)
        self.assertIsNotNone(z)
        self.assertLess(abs(info["shift"]-2),.15)
        self.assertAlmostEqual(float(np.mean(np.abs(z.image[:,:-3].astype(float)-ref[:,:-3]))),0.,delta=.25)
        self.assertEqual(z.weight[:,-1].max(),0.)
        self.assertIsNone(f.register(y,x,max_shift=1)[0])
