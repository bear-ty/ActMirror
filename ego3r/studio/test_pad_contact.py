import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("requires optional Torch runtime")
import torch
try:
    from .pad_contact import opposed
except ImportError:
    from pad_contact import opposed
class TestPatch(unittest.TestCase):
    def test_parallel_patches_and_descent(self):
        x=torch.tensor([[[0.,0.,0.],[0.,1.,0.],[0.,0.,1.]]])
        a=(x+torch.tensor([2.,0.,0.])).requires_grad_()
        g,p,q,n=opposed(a,x)
        self.assertAlmostEqual(g.item(),2.,places=5)
        self.assertTrue(torch.allclose(p-q,2*n))
        g.sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertGreater(a.grad.sum().item(),0.)
    def test_frame_invariance_and_overlap(self):
        torch.manual_seed(37)
        a=torch.randn(7,22,3)
        b=torch.randn(7,32,3)+8.
        Q,_=torch.linalg.qr(torch.randn(3,3))
        g,*_=opposed(a,b)
        r,*_=opposed(a@Q+320,b@Q+320)
        self.assertLess((r-g).abs().max().item(),.001)
        self.assertTrue(torch.all(g<=torch.cdist(a,b).amin((1,2))+.0001))
        self.assertTrue(torch.all(opposed(a,a)[0]<=1e-6))
if __name__=='__main__':unittest.main()
