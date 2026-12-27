"""Do not execute indexed code, certify a draft, or silently drop review frames."""
import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import brief,view_grid,test_delivery
from ._api import show
from .delivery import load,_dump,sha


class QuickAccess(unittest.TestCase):
    def test_kit_and_local_api(self):
        text=show(['delivery.Episode.track','wrist_fit.WristFit'])
        self.assertIn('relative_to=None',text)
        self.assertIn('WristFit.__call__',text)
        self.assertNotIn('import torch',text)
        with tempfile.TemporaryDirectory() as tmp:
            local=Path(tmp)/'trial.py'
            local.write_text("raise AssertionError('must never execute')\nclass Fit:\n    @staticmethod\n    def cost(x,*,limit=2):\n        return x*limit\n",encoding='utf8')
            self.assertIn('L3-5 Fit.cost(x, *, limit=2)',show([str(local)]))
            src=show([str(local)+':Fit.cost'],source=True)
            self.assertIn('@staticmethod',src)
            self.assertNotIn('AssertionError',src)
        with self.assertRaises(ValueError):show(['delivery'],source=True)
        with self.assertRaises(ValueError):show(['delivery.absent'])

    def test_partial_is_not_an_approval(self):
        case=test_delivery.EpisodeTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.write()
        p=case.dest
        w=case.root/'work'
        e=w/'evidence'
        e.mkdir(parents=True)
        _dump(w/'source.json',dict(files={'input':sha(case.source)}))
        bare=brief.describe(p)
        self.assertEqual(bare['attached_review'],'no_attached_review')
        m=brief.describe(p,w)
        self.assertIn('review.json',m['missing_documents'])
        self.assertTrue(m['missing'])
        self.assertNotIn('declared_visual_frames',m)
        self.assertNotIn('attached_review',m)
        fields=brief.snapshot(load(p))
        g=dict(**fields,zero_based=True,midpoints=3,subframes=2,
               events=[dict(kind='finger_turn',inspect=2)])
        _dump(e/'global.json',g)
        _dump(e/'views.json',dict(**fields,rendered=[1,2,3,4],decoded=[1,2,3,4]))
        q=brief.describe(p,w)
        self.assertEqual(q['revisit_frames'],[3])
        self.assertEqual(q['declared_visual_frames']['source_and_primary'],0)
        self.assertTrue(q['unseen_phases'])
        self.assertIn('finger_turn',q['risk_groups'])
        g['source']={}
        _dump(e/'global.json',g)
        with self.assertRaisesRegex(ValueError,'stale evidence'):brief.describe(p,w)
        _dump(w/'source.json',dict(files={'input':'different'}))
        with self.assertRaisesRegex(ValueError,'different input'):brief.describe(p,w)

    def test_explicit_backend_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'clip.mp4'
            im=np.zeros((48,64,3),np.uint8)
            with patch.object(view_grid,'_av_encode') as av:
                with self.assertRaises(FileNotFoundError):
                    view_grid.encode(dest,[im],10,ffmpeg=str(Path(tmp)/'absent'))
                av.assert_not_called()
            self.assertFalse(dest.exists())
            with self.assertRaises(ValueError):view_grid.encode(dest,[],10)

    def test_av_no_subprocess(self):
        try:import av
        except ImportError:self.skipTest('optional PyAV unavailable')
        if 'libx264' not in av.codecs_available:self.skipTest('libx264 unavailable')
        from fractions import Fraction
        with tempfile.TemporaryDirectory() as tmp,patch('shutil.which',return_value=None):
            dest=Path(tmp)/'clip.mp4'
            frames=[np.full((48,64,3),20+i*16,np.uint8) for i in range(7)]
            with self.assertRaisesRegex(ValueError,'frame 2'):
                view_grid.encode(dest,[frames[0],None],30)
            self.assertFalse(dest.exists())
            fps=Fraction(30000,1001)
            self.assertEqual(view_grid.encode(dest,iter(frames),fps),7)
            with av.open(str(dest)) as movie:
                self.assertEqual(movie.streams.video[0].average_rate,fps)
                decoded=list(movie.decode(video=0))
                self.assertEqual(len(decoded),7)
                for i,frame in enumerate(decoded):
                    self.assertAlmostEqual(frame.time,float(i/fps),places=5)
                    self.assertLess(abs(frame.to_ndarray(format='bgr24').mean()-frames[i].mean()),6)
            with self.assertRaises(FileExistsError):view_grid.encode(dest,frames,30)
