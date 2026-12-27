"""Synthetic motion, independent of any episode or MANO file."""
import unittest
from importlib.util import find_spec

if find_spec("scipy") is None:
    raise unittest.SkipTest("optional scipy dependency, install the vision extra")

import numpy as np
from scipy.spatial.transform import Rotation
from .group_fit import solve_delta,world_delta


class DeltaTest(unittest.TestCase):
    def test_off_axis_metric_and_missing(self):
        rng=np.random.default_rng(71)
        C=np.eye(4)
        C[:3,:3]=Rotation.from_rotvec([.31,-.21,.4]).as_matrix()
        C[:3,3]=[.08,-.02,.32]
        K=np.array([[712,0,321],[0,706,240],[0,0,1.]])
        pivot=C[:3,3]+C[:3,:3]@np.array([.21,.12,.6])
        local=rng.uniform(-.09,.09,(24,3))
        points=pivot+local
        ref=np.array([.07,-.05,.08,9.,-24.,33.])
        target=local@Rotation.from_rotvec(ref[:3]).as_matrix().T+pivot+ref[3:]*.001
        p=(target-C[:3,3])@C[:3,:3]@K.T
        uv=p[:,:2]/p[:,2:]
        uv[-1]=np.nan
        gain=np.ones(24)
        gain[-1]=0.
        fit=solve_delta(local,uv,pivot=pivot,K=K,camera=C,gain=gain)
        self.assertTrue(fit.success)
        np.testing.assert_allclose(fit.x,ref,atol=1e-6)
        A,b=world_delta(pivot[None],fit.x[None])
        np.testing.assert_allclose(points@A[0].T+b[0],target,atol=1e-8)

    def test_anchor_and_custom_cost(self):
        pivot=np.array([0.,0.,.8])
        args=dict(pivot=pivot,camera=np.eye(4),K=np.diag([600.,600.,1.]))
        x=np.zeros((1,3))
        obs=np.array([[24.,0.]])
        fit=solve_delta(x,obs,protect=x,protect_scale=.01,extra=lambda a,p:[(p[2]-.8)*1000],prior=[.1]*3+[50.]*3,**args)
        self.assertLess(abs(fit.x[3]),.01)
        with self.assertRaises(ValueError):
            solve_delta(x,obs,gain=0.,**args)
        with self.assertRaises(ValueError):
            solve_delta(x,obs,pixel_scale=0.,**args)
