from unittest import TestCase
import numpy as np
from .surface_transfer import match_clearance


class TransferTests(TestCase):
    def test_normal_transfer_and_unobserved(self):
        def sphere(p):
            return np.linalg.norm(p,axis=-1)-.5,p
        v=np.array([[0.,.3,0.],[2.,0.,0.],[0.,0.,0.]])
        restored=match_clearance(v,[.02,0,np.nan],sphere,influence=[1,.5,0])
        np.testing.assert_allclose(restored,[[0,.52,0],[1.25,0,0],[0,0,0]])
        with self.assertRaises(ValueError):
            match_clearance(v,0,sphere)

    def test_batch_and_bad_data(self):
        def plane(p):
            return p[...,0],np.broadcast_to([1,0,0],p.shape)
        v=np.arange(18.).reshape(2,3,3)
        out=match_clearance(v,.2,plane)
        np.testing.assert_allclose(out[...,0],.2)
        np.testing.assert_allclose(out[...,1:],v[...,1:])
        with self.assertRaises(ValueError):
            match_clearance(v,0,plane,influence=-.1)
        with self.assertRaises(ValueError):
            match_clearance(v,0,lambda x:(x[...,0],np.array([1,0,0])))
