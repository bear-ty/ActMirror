"""Synthetic topology, contact and clip tests, independent of assets."""
import itertools
import unittest
from importlib.util import find_spec

if find_spec("scipy") is None:
    raise unittest.SkipTest("optional scipy dependency, install the vision extra")

import numpy as np
from types import SimpleNamespace
from . import shell, shell_witness, pose_witness, near_runs, view_grid


class TestShell(unittest.TestCase):
    def setUp(self):
        self.cube=np.array(list(itertools.product((-1,1),repeat=3)),float)
        self.v,self.f,self.p=shell.envelope(self.cube,samples=0)

    def test_surface(self):
        v=self.v
        x,y,z=v[self.f].transpose(1,0,2)
        self.assertTrue(((np.cross(y-x,z-y)*x).sum(1)>0).all())
        self.assertTrue(np.allclose(shell.gap(v,self.p),0))
        rng=np.random.default_rng(754)
        x=rng.normal(size=(89,3))*[1,2,.3]
        mesh,faces,planes=shell.envelope(x,58,extra=[[0,0,1],[2,0,0]],margin=.3)
        self.assertTrue((shell.gap(x,planes)<=-.2999999).all())
        self.assertLess(np.max(abs(shell.gap(mesh,planes))),1e-8)
        with self.assertRaises(ValueError):shell.envelope(self.cube*[1,0,1])
        with self.assertRaises(ValueError):shell.envelope(x,extra=[[0,0,0]])

    def test_crossing_has_clear_vertices(self):
        tri=np.array([[-4,-2,.85],[4,-2,.85],[0,4,.85]])
        self.assertTrue((shell.gap(tri,self.p)>0).all())
        value,w,plane=shell_witness.support(tri,self.p)
        self.assertLess(value,0)
        self.assertAlmostEqual(value,shell.gap(w@tri,self.p).item())
        self.assertTrue(np.allclose(plane,[0,0,1,-1]))
        value,w,plane=shell_witness.support(tri+[0,0,.5],self.p)
        self.assertAlmostEqual(value,.35)
        self.assertTrue(((self.cube@plane[:3]+plane[3])<=1.e-8).all())
        self.assertGreater(np.min(tri@plane[:3]+plane[3]+.5),0)

    def test_examples_and_permutation(self):
        a=np.eye(3)
        faces=[[0,1,2],[3,4,5]]
        x=np.stack([np.vstack([a,a+[0,0,d]])for d in [0,1]])
        events=[[0,0,1],[.5,0,1]]
        n,s=pose_witness.from_examples([x,x[::-1]],faces,events,min_gap=.2)
        self.assertEqual(s.tolist(),[1,0])
        r,_=pose_witness.from_examples([x,x[::-1]],faces[::-1],events,min_gap=.2)
        self.assertTrue(np.allclose(r,-n))
        n,s=pose_witness.from_examples([x],faces,events,min_gap=2)
        self.assertEqual(s.tolist(),[-1,-1])
        self.assertTrue((n==0).all())

    def test_release_and_absent_data(self):
        n=8
        mask=np.zeros((n,2,1),bool);mask[[1,2,4,7],1]=True
        valid=np.ones((n,2),bool);valid[5,1]=False
        ep=SimpleNamespace(n=n,scene=dict(human=dict(order=['L','R']),
             contacts=[dict(prefix='a',object_id='tool',active='a_on',regions=['index'])]),
             motion=dict(a_on=mask,valid=valid),objects=dict(tool={}),
             index=lambda f:f-1,track=lambda key:(None,np.ones(n,bool)))
        s=near_runs.inspect(ep,'a','R',expect_near=[(1,3)],expect_clear=[(4,8)])
        self.assertEqual(s['near'],[[2,3],[5,5],[8,8]])
        self.assertEqual(s['missed'],[[1,1]])
        self.assertEqual(s['unexpected'],[[5,5],[8,8]])
        self.assertEqual(s['unchecked'],[[6,6]])
        self.assertTrue(mask[7,1,0])
        with self.assertRaises(ValueError):near_runs.inspect(ep,'a','R',expect_near=[(1,3)],expect_clear=[(3,7)])

    @unittest.skipUnless(find_spec("cv2"), "optional OpenCV dependency")
    def test_grid_binding(self):
        a=np.full((17,19,3),99,np.uint8)
        b=view_grid.render([('Input',lambda i:a+i),('Other',lambda i:a-i)],1,size=(120,80))
        self.assertEqual(b.shape,(110,240,3))
        self.assertTrue(np.all(b[60,60]==100) and np.all(b[60,180]==98))
        with self.assertRaises(ValueError):view_grid.render([('No view',lambda i:None)],1,columns=1)
