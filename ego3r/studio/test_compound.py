import unittest
import numpy as np
from .compound import SpherePairs

try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"optional torch")
class TestSpherePairs(unittest.TestCase):
    def test_three_bodies(self):
        p=SpherePairs([2,4,2,7],[1,2,1,1])
        x=torch.tensor([[[0.,0,0],[4,0,0],[7,0,0],[11,0,0]],
                        [[0.,0,0],[2,0,0],[7,0,0],[10,0,0]]],requires_grad=True)
        self.assertEqual(p.pairs,((2,4),(2,7),(4,7)))
        d,w=p.closest(p.gaps(x),witnesses=True)
        np.testing.assert_allclose(d.detach(),[[0,2,4],[-1,1,5]])
        np.testing.assert_array_equal(w[:,0],[[2,1],[0,1]])
        d[0,0].backward()
        np.testing.assert_allclose(x.grad[0,:,0],[0,-1,1,0])

    def test_pairs_and_ties(self):
        p=SpherePairs([3,3,1,2],[1]*4,pairs=[(3,1)])
        d,w=p.closest(p.gaps(torch.zeros(4,3)),witnesses=True)
        self.assertEqual(d.item(),-2)
        self.assertEqual(w.tolist(),[[2,0]])
        with self.assertRaises(ValueError):
            SpherePairs([0,1],[1,1],pairs=[(1,1)])
        with self.assertRaises(ValueError):
            SpherePairs([0,1],[1,-2])
        with self.assertRaises(ValueError):
            p.gaps(torch.empty(5,3))
