import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("requires optional Torch runtime")
import torch
try:
    from .rotation_motion import increments,energy
except ImportError:
    from rotation_motion import increments,energy
class CheckRotation(unittest.TestCase):
    @staticmethod
    def data(angles):
        a=torch.tensor(angles,dtype=torch.float64,requires_grad=True)
        z=a*0;c=a.cos();s=a.sin()
        return torch.stack([c,-s,z,s,c,z,z,z,1+z],-1).view(-1,1,3,3),a
    def test_uniform_model(self):
        r,a=self.data([0.,.1,.2,.3])
        s,d,x=energy(r,.1,limit_rad_s=1.5)
        self.assertLess(d.max().item(),1e-12)
        self.assertTrue(torch.allclose(s,torch.ones_like(s),atol=.001))
        self.assertEqual(x.sum().item(),0.)
        (s+d.sum()).sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all())
    def test_phase_cut_and_abrupt_twist(self):
        r,a=self.data([0.,0.,1.4,1.4])
        dt=[.07,.05,.06]
        e=energy(r,dt,limit_rad_s=3.)
        self.assertGreater(e[2].max().item(),200.)
        masked=energy(r,dt,weight=[1,0,1],limit_rad_s=3.)
        self.assertEqual(sum(x.sum().item()for x in masked),0.)
        with self.assertRaises(ValueError):energy(r,[-1.,.1,.1])
if __name__=='__main__':unittest.main()
