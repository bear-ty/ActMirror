"""Interface checks on a small synthetic hand. No weights or video needed."""
import importlib.util
import unittest
from types import SimpleNamespace
import numpy as np


@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("torch","smplx","scipy")),
                     "torch, smplx and scipy optional")
class WristTest(unittest.TestCase):
    def test_compose_and_export(self):
        import torch
        from .wrist_fit import WristFit, SkinNeighbours
        class Synthetic:
            def __init__(self):
                self.model=SimpleNamespace(v_template=torch.tensor([[.01,.02,.03],[.02,.02,.03],
                    [.01,.03,.03],[.02,.03,.03],[.02,.04,.03]]),
                    lbs_weights=torch.eye(16)[[15,3,6,12,9]],parents=torch.arange(-1,15))
                self.faces=np.array([[0,1,2],[1,3,2],[2,3,4]])
            def __call__(self,b,r,t):
                v=self.model.v_template@r[:,0].transpose(1,2)+t[:,None]
                return v,v[:,:1]
        model=Synthetic()
        wrist=torch.tensor([[130.,50.,12.],[89.,-9.,35.]])
        fit=WristFit(model,torch.zeros(2,10),torch.eye(3).repeat(2,16,1,1),wrist)
        q=torch.zeros(2,16,3)
        q[0,0,2]=.43
        q.requires_grad_()
        shift=torch.tensor([[0.,-2.,1.],[9.,2.,0.]],requires_grad=True)
        out=fit.export(q,shift)
        v,j=model(out["mano_betas"],out["mano_rotmat"],out["mano_transl"])
        torch.testing.assert_close(v,out["V"])
        torch.testing.assert_close(j[:,0]*1000,wrist+shift)
        torch.testing.assert_close(fit.distal_points(v),v)
        c=SkinNeighbours(fit,exclude_mm=6,max_pairs=5)
        loss=c(v*1000,12.).sum()+fit.distal_points(v)[0,1,0]
        loss.backward()
        for g in (q.grad,shift.grad):
            self.assertTrue(torch.isfinite(g).all() and g.abs().max()>0)

    def test_invalid_shapes(self):
        import torch
        from .wrist_fit import WristFit
        with self.assertRaises(ValueError):
            WristFit(None,torch.zeros(2,10),torch.eye(3).repeat(2,15,1,1),torch.zeros(2,3))
