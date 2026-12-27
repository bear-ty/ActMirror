"""Small regressions for optional expert observations and cylindrical contact."""
import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch=None

class MaskTests(unittest.TestCase):
    def test_incomplete_hand(self):
        from .fah_video import fields
        z=lambda *s:np.zeros(s,'f')
        hand=dict(joints2d=z(21,2),joints3d=z(21,3),verts3d=z(778,3),bbox=z(4),score=.83,is_right=True)
        other=dict(hand,contact=z(778),contact_video=z(778),contact_score_video=.05,contact_flag_video=False)
        d=fields([(0,[hand]),(1,[]),(2,[other])])
        np.testing.assert_array_equal(d['frame_ptr'],[0,1,1,2])
        self.assertTrue(np.isnan(d['contact_video'][0]).all())
        np.testing.assert_array_equal(d['contact_flag_video_valid'],[False,True])
        np.testing.assert_array_equal(d['contact_video_valid'],[False,True])
        self.assertTrue(np.isfinite(d['joints2d']).all())
        with self.assertRaises(ValueError):fields([(0,[dict(hand,joints2d=z(20,2))])])

@unittest.skipIf(torch is None,'requires torch')
class CylinderTests(unittest.TestCase):
    def test_crossings_and_near_misses(self):
        from .triangle_cylinder import candidates,separation
        # A corner straddled by an edge despite every vertex clearing the solid.
        t=torch.tensor([[[13.,0.,7.],[7.,0.,12.],[8.,1.,13.]],
                        [[13.,0.,9.],[9.,0.,13.],[9.,1.,14.]],
                        [[15.,1.,1.],[15.,-1.,1.],[15.,2.,1.]],
                        [[0.,1.,15.],[3.,1.,15.],[0.,0.,15.]]],requires_grad=True)
        cand=candidates(t,10.,10.,.7)
        self.assertEqual(cand.tolist(),[True,True,False,False])
        g,n=separation(t,10.,10.,True)
        self.assertTrue(g[0]<0 and g[1]>0)
        self.assertTrue(torch.allclose(g[2:],torch.full((2,),5.)))
        self.assertTrue(torch.allclose(torch.linalg.vector_norm(n,dim=-1),torch.ones(4)))
        g.sum().backward()
        self.assertTrue(torch.isfinite(t.grad).all())
    def test_broad_phase_contains_all_sampled_contacts(self):
        from .triangle_cylinder import candidates
        gen=torch.Generator().manual_seed(124)
        t=torch.rand(502,3,3,generator=gen)*6.-3.
        b=torch.rand(65,3,generator=gen);b/=b.sum(1,keepdim=True)
        samples=b@t
        radial=(torch.linalg.vector_norm(samples[:,:,:2],dim=2)-1.3).clamp_min(0.)
        axial=(samples[:,:,2].abs()-.23).clamp_min(0.)
        within=(radial.square()+axial.square()<=.17**2).any(1)
        self.assertTrue(candidates(t,1.3,.23,.17)[within].all())

if __name__=='__main__':unittest.main()
