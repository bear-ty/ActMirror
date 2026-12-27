"""Independent cache, time coverage and contradiction checks with synthetic data."""
import tempfile
from pathlib import Path
from unittest import TestCase,mock
import numpy as np
from .delivery import _dump,read
from .measurement import acquire,compare,COUNTS
from .gate import contradicted
from .wrist import compare_motion


class Checks(TestCase):
    def test_failure_inside_alternative(self):
        self.assertTrue(contradicted({'result':[{'verdict':'pass','met':False}]}))
        self.assertTrue(contradicted({'status':'failed'}))
        self.assertFalse(contradicted({'status':'pass','is_grasp':False}))

    def test_motion_gaps(self):
        A=np.tile(np.eye(4),(7,1,1))
        B=A.copy()
        B[2,:2,:2]=[[0,1],[-1,0]]
        B[3:,:2,:2]=[[0,1],[-1,0]]
        q=compare_motion(A,B,[1,1,1,0,1,1,1],np.arange(7)*100000000,horizon_s=.2)
        self.assertEqual(q['start_index'].tolist(),[-1,-1,0,-1,-1,-1,4])
        np.testing.assert_allclose(q['turn_delta_deg'][[2,-1]],[90,0])

    def test_reuse_or_refresh(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'scene.blend').write_bytes(b'blend')
            (root/'scene.json').write_bytes(b'{}')
            np.savez(root/'motion.npz',t_ns=np.arange(4,dtype=np.int64))
            def measure(folder,out,*,rate):
                _dump(out/f'hits{rate}.json',dict(roots=['Root'],object_ids=['box']))
                (out/'swept.npz').write_bytes(b'raw')
            def report(folder,out,*,rate):
                return dict(subframes=rate,frames=4,midpoints=3,events=[],coverage={'R':{},'L':{}},
                            unscanned=[],measured_objects=['box'],**dict.fromkeys(COUNTS,0))
            with mock.patch('ego3r.studio.measurement.scan.measure',side_effect=measure) as run, \
                 mock.patch('ego3r.studio.measurement.scan.report',side_effect=report):
                q,receipt,p=acquire(root,root,4)
                self.assertEqual(acquire(root,root,2)[2],p)
                self.assertEqual(run.call_count,1)
                compare(q,receipt,root)
                for edit in [dict(subframes=2),dict(samples=1),dict(measured_objects=[]),dict(whole_frame_hit_times=1)]:
                    with self.assertRaises(ValueError):compare(dict(q,**edit),receipt,root)
                (p/'swept.npz').write_bytes(b'different')
                self.assertNotEqual(acquire(root,root,4)[2],p)
                self.assertEqual(run.call_count,2)
                np.savez(root/'motion.npz',t_ns=np.arange(4,dtype=np.int64)*2)
                acquire(root,root,4)
                self.assertEqual(run.call_count,3)
                with self.assertRaises(ValueError):compare(q,receipt,root)
