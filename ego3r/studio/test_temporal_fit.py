"""Independent checks for per-frame and shared variables."""
import unittest
from importlib.util import find_spec
import numpy as np


@unittest.skipUnless(find_spec("scipy"), "scipy not installed")
class TemporalTests(unittest.TestCase):
    def test_shared_and_missing(self):
        from .temporal_fit import solve
        t=np.arange(10.)
        observed=2*t+1
        weight=np.ones_like(t)
        weight[3:7]=0
        def terms(x,b):
            return (x[:,0]-observed)*weight, np.diff(x[:,0])-b[0], np.diff(x,n=2,axis=0)
        x,b,result=solve(np.zeros((10,1)),terms,shared=[.4],prior=lambda s:(s-2)*.01)
        self.assertTrue(result.success)
        np.testing.assert_allclose(x[:,0],observed,atol=1e-6)
        np.testing.assert_allclose(b,[2],atol=1e-6)

    def test_unsmoothed_and_invalid(self):
        from .temporal_fit import solve
        x,b,result=solve(np.zeros((4,2)),lambda x,s:x-1)
        np.testing.assert_allclose(x,1,atol=1e-6)
        self.assertFalse(len(b))
        with self.assertRaises(ValueError):
            solve(x,lambda x,b:(x,x))
        with self.assertRaises(ValueError):
            solve(x,lambda x,b:(None,None))
