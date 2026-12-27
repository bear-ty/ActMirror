"""Regressions for entering an open vessel, and pinching a lateral edge."""
import unittest
try:
    import torch
except ImportError:
    torch=None

@unittest.skipIf(torch is None,'requires torch')
class ApertureTests(unittest.TestCase):
    def test_lip_clipping(self):
        from .aperture import shell_slack
        tri=torch.tensor([
            [[0.,0.,8.],[5.,0.,8.],[11.,0.,16.]],   # crosses opening above lip
            [[0.,0.,8.],[5.,0.,8.],[12.,0.,11.]],   # edge crosses solid
            [[0.,0.,3.],[1.,0.,2.],[2.,0.,1.]],     # meets contents
            [[11.,0.,8.],[11.,1.,8.],[11.,0.,10.]], # outside
            [[9.,0.,8.],[9.,1.,8.],[9.,0.,10.]],    # within wall
            [[8.,0.,12.],[11.,0.,12.],[11.,1.,12.]] # above
        ],requires_grad=True)
        g=shell_slack(tri,10.,8.,10.,2.,.1)
        self.assertEqual((g>0).tolist(),[True,False,False,True,False,True])
        g.sum().backward()
        self.assertTrue(torch.isfinite(tri.grad).all())
    def test_coincident_edge(self):
        from .aperture import inner_slack
        x=torch.tensor([[[7.,1.,10.],[8.,0.,10.],[9.,2.,11.]]],requires_grad=True)
        g=inner_slack(x,8.,10.,0.)
        self.assertAlmostEqual(g.item(),0.)
        g.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        with self.assertRaises(ValueError):inner_slack(x,8.,10.,11.)
    def test_pinch_is_not_press(self):
        from .aperture import band_cost
        pts=torch.tensor([[[8.,0.,4.],[10.,0.,1.],[-10.,0.,1.]],
                          [[8.,0.,4.],[10.,0.,4.],[-10.,0.,1.]]],requires_grad=True)
        cost,idx=band_cost(pts,10.,1.,torch.tensor([1.,0.]),angle_scale=3.)
        self.assertEqual(idx.tolist(),[1,1]);self.assertEqual(cost.tolist(),[0.,9.])
        cost.sum().backward()
        self.assertTrue(torch.isfinite(pts.grad).all())
        self.assertTrue(pts.grad[1,1,2]>0)

if __name__=='__main__':unittest.main()
