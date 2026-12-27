import unittest
try:
    import torch
except ImportError:
    torch=None

@unittest.skipIf(torch is None,'needs torch')
class SheetTest(unittest.TestCase):
    def test_reject_different_sides_of_the_part(self):
        from .opposed_sheet import pair
        a=torch.tensor([[[4.,0.,.1],[.4,0.,.3]]],requires_grad=True)
        b=torch.tensor([[[-4.,0.,-1.1],[.5,0.,-1.2]]],requires_grad=True)
        cost,i,j=pair(a,b,1.,overrun=lambda p:(p.abs()-1.).clamp_min(0).sum(-1),clearance=.1)
        self.assertEqual((int(i),int(j)),(1,1))
        cost.sum().backward()
        self.assertGreater(float(a.grad[0,1,2]),0.)
        self.assertLess(float(b.grad[0,1,2]),0.)
    def test_reject_empty(self):
        from .opposed_sheet import pair
        with self.assertRaises(ValueError):
            pair(torch.zeros(1,0,3),torch.zeros(1,1,3),1.,overrun=lambda x:x.sum(-1),clearance=.1)
