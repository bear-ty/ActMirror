"""Checks without trained weights, photos or historical project files."""
from unittest import TestCase, skipUnless
from importlib.util import find_spec
import numpy as np
from .separation import boundary_plane


class BoundaryTests(TestCase):
    def test_table_and_part(self):
        table=np.array([[-1,-1,-.02],[1,-1,0],[1,1,0],[-1,1,0]])
        top=np.array([[0,0,0],[.1,0,.1],[.2,.01,0]])
        self.assertEqual(boundary_plane(top,table)[1],0.)
        self.assertLess(boundary_plane(top-[0,0,.001],table)[1],0.)
        self.assertGreater(boundary_plane(top+[0,0,.001],table)[1],0.)


@skipUnless(find_spec("cv2") and find_spec("scipy"),"optional vision dependencies")
class ObserverTest(TestCase):
    def test_empty_and_multiple(self):
        from .wilor_video import observe
        images=[np.zeros((80,90,3),"uint8") for k in range(3)]
        K=np.array([[111,0,45],[0,111,40],[0,0,1.]])
        def detector(x):
            k=int(x[0,0,0])
            return np.tile([25.,20.,65.,60.],(k,1)),[.9]*k,[True,False][:k]
        def predict(crops):
            n=len(crops)
            return dict(pred_vertices=np.ones((n,778,3)),pred_keypoints_3d=np.ones((n,21,3)),
                        global_orient=np.zeros((n,3)),hand_pose=np.zeros((n,45)),betas=np.zeros((n,10)),
                        pred_cam=np.tile([1.,0.,0.],(n,1)))
        x=observe(images,detector,predict,K)
        self.assertEqual(x["joints2d"].shape,(0,21,2))
        images[0][:]=2;images[2][:]=1
        x=observe(images,detector,predict,K,batch=1)
        np.testing.assert_array_equal(x["frame_ptr"],[0,2,2,3])
        np.testing.assert_array_equal(x["h"],[0,1,0])
        np.testing.assert_array_equal(x["t"],[0,0,2])
        self.assertAlmostEqual(x["joints2d"][0,0,0]+x["joints2d"][1,0,0],90.)


class RecorderTest(TestCase):
    def test_external_program_can_use_the_current_studio(self):
        import os
        from pathlib import Path
        import sys
        import tempfile
        from unittest.mock import patch
        from .__main__ import start, run, check
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            src=folder/"sample.mp4"
            src.write_bytes(b"clock fixture")
            job=folder/"job with spaces"
            start(job,src,"read the input","test")
            program=job/"tools"/"agent program.py"
            program.write_text("import os, ego3r, pathlib\n"
                "root=pathlib.Path(os.environ['EGO_STUDIO_ROOT'])\n"
                "assert pathlib.Path(ego3r.__file__).resolve().parents[1]==root\n"
                "assert pathlib.Path(os.environ['EGO_SOURCE']).read_bytes()==b'clock fixture'\n",
                encoding="utf8")
            with patch.dict(os.environ,{"PYTHONPATH":""}):
                self.assertEqual(run(job,[sys.executable,str(program)]),0)
            check(job)


class DefaultsTest(TestCase):
    def test_fah_default_without_inference(self):
        import argparse
        import sys
        from unittest.mock import patch
        from . import fah_video
        observed = []
        parse = argparse.ArgumentParser.parse_args

        def capture(parser):
            observed.append(parse(parser))
            raise StopIteration

        with patch.object(argparse.ArgumentParser, 'parse_args', capture):
            for flags in ([], ["--parameters"], ["--model", "fah-s"]):
                with patch.object(sys, "argv", ["fah_video", "source.mp4", "seed.npz", *flags]):
                    with self.assertRaises(StopIteration):
                        fah_video.main()
        self.assertEqual([(a.model, a.parameters) for a in observed],
                         [("fah", False), ("fah", True), ("fah-s", False)])
