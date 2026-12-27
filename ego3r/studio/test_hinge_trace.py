import unittest
from importlib.util import find_spec

if find_spec("cv2") is None:
    raise unittest.SkipTest("optional cv2 dependency, install the vision extra")

import numpy as np
import cv2
from ego3r.studio.hinge_trace import strip_scores,align
class TraceTest(unittest.TestCase):
    def test_rotating_strip_and_missing_view(self):
        im=np.zeros((180,240),'u1')
        # Camera faces +Z. Bright half plane pivots by 24 degrees.
        y,x=np.indices(im.shape)
        im[(y-90)*np.cos(np.radians(24))>(x-120)*np.sin(np.radians(24))]=220
        K=np.array([[200,0,120],[0,200,90],[0,0,1.]])
        line=np.column_stack([np.linspace(26,84,70),np.zeros((70,2))])
        a=np.arange(-40,41)
        args=(im,K,np.eye(4),[0,0,1],[0,0,200],np.radians(a),line,[0,1,0],[-3,-1,1,3])
        s,v=strip_scores(*args)
        self.assertLessEqual(abs(a[s.argmax()]-24),1)
        s,v=strip_scores(*args[:4],[0,0,-200],*args[5:])
        self.assertTrue((v==0).all() and (s==0).all())
    def test_temporal_fill(self):
        t=np.arange(180);true=70.-t*.3;seed=true+1.75;delta=np.linspace(-5.,5.,41)
        y=np.exp(-.65*(delta[None,:]+seed[:,None]-true[:,None])**2)
        conf=np.ones(len(t))*4;conf[55:73]=0
        p=align(seed,delta,y,conf,0.,90.,15.,.1)
        self.assertLess(np.max(np.abs(p-true)),.4)
        self.assertTrue((p>=0).all() and (p<=90).all())
if __name__=='__main__':unittest.main()
