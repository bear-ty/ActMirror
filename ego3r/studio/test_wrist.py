"""No model, image or Blender dependency."""
import unittest
import numpy as np
from . import test_delivery as fixtures
from .wrist import dynamics
from .review import screen
from .fah_fit import align


class Wrist(unittest.TestCase):
    def setUp(self):
        case=fixtures.EpisodeTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.ep=e=case.ep
        m=self.m=e.motion
        m['mano_transl'][:]=7
        m['C'][:,2,3]=.7
        for h,f in enumerate([-1,1]):
            J=m['J'][:,h]
            J[:,5]=J[:,0]+[.02*f,.06,0]
            J[:,9]=J[:,0]+[0,.07,0]
            J[:,17]=J[:,0]+[-.02*f,.06,0]

    def test_side_and_reference(self):
        e=self.ep
        for h,s in enumerate(['L','R']):
            w=e.wrist_track(s)
            np.testing.assert_allclose(w['T'][:,:3,:3],np.tile(np.eye(3),(4,1,1)))
            np.testing.assert_allclose(w['T'][:,:3,3],self.m['J'][:,h,0])
            np.testing.assert_allclose(e.wrist_track(s,relative_to='camera')['T'][:,2,3],-.7)
            off=np.eye(4)
            off[0,3]=.05
            a=e.wrist_track(s,relative_to='slide',part_to_object=off)
            self.assertFalse(a['valid'][-1])
            self.assertTrue(np.isnan(a['T'][-1]).all())
            np.testing.assert_allclose((e.track('slide')[0]@off@a['T'])[:-1],w['T'][:-1],atol=1e-7)
        self.assertEqual(e.wrist_track('L',axes='mano')['source'],'MANO root at J[0]')
        with self.assertRaises(ValueError):e.wrist_track('R',relative_to='slide',part_to_object=2*off)

    def test_missing_and_degenerate(self):
        self.m['J'][0,:,9]=self.m['J'][0,:,0]
        self.assertFalse(self.ep.wrist_track('R')['valid'][0])
        del self.m['J']
        cov=screen(self.ep.solver_view())['coverage']['L']
        self.assertEqual((cov['rotation_frames'],cov['orientation']),(0,'unavailable'))
        self.m['palm_world']=np.tile(np.eye(4),(4,2,1,1))
        self.m['palm_valid']=self.m['valid'].copy()
        self.m['palm_valid'][2,0]=False
        self.assertEqual(self.ep.wrist_track('L')['valid'].sum(),3)

    def test_rotation_only_variable_time_and_reentry(self):
        T=np.tile(np.eye(4),(4,1,1))
        T[1,:2,:2]=[[0,-1],[1,0]]
        t=np.array([0,50,150,200])*1000000
        valid=np.ones(4,bool)
        q=dynamics(T,valid,t)
        np.testing.assert_allclose(q['angular_deg_s'][1:],[1800,900,0])
        self.assertAlmostEqual(q['reversal_deg_s'][2],900)
        m=self.ep.solver_view()
        m.update(palm_world=np.stack([T,T],1),t_ns=t)
        kinds={e['kind'] for e in screen(m)['events'] if e['target']=='R'}
        self.assertTrue({'turn_jump','wrist_reversal'}<=kinds)
        m['mask'][1,0]=False
        self.assertNotIn('turn_jump',[e['kind'] for e in screen(m)['events'] if e['target']=='R'])

    def test_post_pnp(self):
        x=np.random.default_rng(0).normal(size=(2,13,3))
        root=x[:,0]
        A=np.array([[0,0,1],[0,1,0],[-1,0,0]])
        y=x@A.T+[1,2,3]
        r,wrist=align(x,root,y)
        np.testing.assert_allclose(r,np.stack([A,A]),atol=1e-8)
        np.testing.assert_allclose(wrist,y[:,0])
