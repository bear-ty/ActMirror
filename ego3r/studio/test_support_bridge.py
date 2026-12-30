import unittest
from importlib.util import find_spec

if find_spec("scipy") is None:
    raise unittest.SkipTest("optional scipy dependency, install the vision extra")

import numpy as np
from scipy.spatial.transform import Rotation
from .support_bridge import bridge

class BridgeTest(unittest.TestCase):
    def setUp(self):
        self.t=np.cumsum([0,.02,.03,.02,.04,.05,.02,.06,.03])
        self.x=np.stack([self.t,self.t*0,self.t*0],1)
        self.r=Rotation.from_euler('z',(self.t*2).reshape(-1,1)).as_matrix()
    def test_preserves_outside_and_waypoints(self):
        x=self.x.copy();r=self.r.copy()
        x[2:7]=np.nan;r[2:7]=np.nan
        p=np.array([0.,1.,2.]);q=np.eye(3)
        a,b=bridge(self.t,r,x,1,7,[(4,q,p)])
        np.testing.assert_allclose(a[4],q,atol=1e-10)
        np.testing.assert_allclose(b[4],p)
        np.testing.assert_allclose(np.linalg.det(a),1.)
        np.testing.assert_array_equal(a[[0,1,7,8]],r[[0,1,7,8]])
        np.testing.assert_array_equal(b[[0,1,7,8]],x[[0,1,7,8]])
        self.assertTrue(np.isnan(x[4]).all())
    def test_velocity_continuation(self):
        a,b=bridge(self.t,self.r,self.x,1,7)
        np.testing.assert_allclose(b,self.x,atol=1e-10)
        np.testing.assert_allclose(a,self.r,atol=1e-10)
    def test_invalid_time_or_guides(self):
        with self.assertRaises(ValueError):bridge(-self.t,self.r,self.x,1,7)
        with self.assertRaises(ValueError):bridge(self.t,self.r,self.x,1,7,[(1,self.r[0],self.x[0])])
