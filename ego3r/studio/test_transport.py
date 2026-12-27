"""Synthetic regression cases for world re-registration of an articulated group."""
import unittest
import numpy as np
from .transport import move_group

class GroupTest(unittest.TestCase):
    def test_validity_and_rest_pivot(self):
        rng=np.random.default_rng(0)
        A=np.tile([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]],(4,1,1))
        Q=np.tile([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]],(4,1,1))
        b=rng.normal(size=(4,3))
        m=dict(t_ns=np.arange(4),valid=np.array([[1,1],[0,1],[1,1],[1,1]],bool),
               V=rng.normal(size=(4,2,9,3)),J=rng.normal(size=(4,2,4,3)),
               mano_rotmat=np.broadcast_to(Q[:,None,None],(4,2,16,3,3)).copy(),
               mano_transl=rng.normal(size=(4,2,3)),body_T=rng.normal(size=(4,3)),body_R=Q)
        old={k:v.copy()for k,v in m.items()}
        f=lambda u:u.swapaxes(-1,-2)
        out=move_group(m,A,b,hands=[0],objects=['body'])
        for k in m:np.testing.assert_array_equal(old[k],m[k])
        valid=m['valid'][:,0]
        for k in ['V','J','mano_transl','mano_rotmat']:
            np.testing.assert_array_equal(out[k][:,1],m[k][:,1])
            np.testing.assert_array_equal(out[k][~valid,0],m[k][~valid,0])
        def local(s):
            return ((s['V'][:,0]-s['body_T'][:,None])@s['body_R'])[valid]
        np.testing.assert_allclose(local(m),local(out),atol=1.e-10)
        root=lambda x:x['mano_rotmat'][valid,0,0]
        np.testing.assert_allclose(root(out),A[valid]@root(m))
        pivot=lambda x:x['J'][:,:,0]-x['mano_transl']
        np.testing.assert_allclose(pivot(out),pivot(m))
        np.testing.assert_array_equal(out['mano_rotmat'][:,:,1:],m['mano_rotmat'][:,:,1:])
        back=move_group(out,f(A),-(f(A)@b[...,None])[...,0],objects=['body'],hands=[0])
        for k in m:np.testing.assert_allclose(back[k],m[k],atol=1.e-10)
        for a,c in [(-A,b),(A[:-1],b),(A,b*np.nan)]:
            with self.assertRaises(ValueError):move_group(m,a,c,objects=['body'])

if __name__=='__main__':unittest.main()
